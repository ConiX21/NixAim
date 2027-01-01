#pragma once
// Enregistrement manuel du recul : mesure brute du mouvement de la vue, chargeur par chargeur.
// Aucune commande manette ici, uniquement de la mesure.

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <deque>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <opencv2/opencv.hpp>
#include "motion_tracker.hpp"
#include <string>
#include <vector>

class RecoilRecorder {
public:
    // Le tir est délimité par le compteur de munitions : il change à chaque balle, quel que soit le recul
    static constexpr double kShotGapSec = 0.60;   // compteur immobile depuis ce temps : le tir est fini
    static constexpr double kStartGapSec = 0.40;  // deux changements rapprochés : on tire (pas un rechargement)
    static constexpr int kCounterDiffPx = 200;    // pixels de chiffres différents pour compter un changement
    static constexpr double kMinTakeSec = 0.80;   // plus court : pas un chargeur
    static constexpr double kMinClimbPx = 25.0;   // montée plus faible : ignoré
    static constexpr double kMaxTakeSec = 40.0;
    static constexpr double kMinDriftPxS = 8.0;   // dérive plus faible : non compensée
    static constexpr double kSpread = 0.25;       // écart toléré entre chargeurs

    struct Result {
        int takes = 0;        // chargeurs enregistrés
        int used = 0;         // chargeurs concordants
        double speed = 0.0;   // vitesse de montée retenue (px/s), 0 si moins de 2 concordants
        double speedX = 0.0;  // dérive latérale (px/s, + = droite), 0 si elle change d'un chargeur à l'autre
    };

    struct Sample {
        double t;        // secondes, horloge de capture
        double dx;       // px, + = la vue part à droite
        double dy;       // px, + = la vue monte
        int points;      // points suivis
    };

    // Thread UI
    // Le compteur de munitions est juste au-dessus du nom de l'arme : il suit la zone de lecture réglée
    void setNameZone(int x, int y) {
        counterX_.store(std::max(0, x - 10));
        counterY_.store(std::max(0, y - 45));
    }

    void start(const std::string &weapon, const std::filesystem::path &dir) {
        std::lock_guard<std::mutex> lk(mutex_);
        weapon_ = sanitize(weapon);
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
        char stamp[32];
        const std::time_t now = std::time(nullptr);
        std::strftime(stamp, sizeof(stamp), "%Y%m%d_%H%M%S", std::localtime(&now));
        path_ = dir / (weapon_ + "_" + stamp + ".json");
        takes_.clear();
        resetMeasure();
        active_.store(true);
    }

    // Thread UI. Termine le chargeur en cours et calcule la vitesse de recul.
    Result stop() {
        std::lock_guard<std::mutex> lk(mutex_);
        if (firing_) finishTake();
        active_.store(false);
        if (!takes_.empty()) removeOlderRecordings();
        Result r;
        r.takes = static_cast<int>(takes_.size());
        std::vector<double> speeds;
        for (const auto &take : takes_) speeds.push_back(slope(take, &Sample::dy));
        if (speeds.empty()) return r;
        std::vector<double> sorted = speeds;
        std::sort(sorted.begin(), sorted.end());
        const double med = 0.5 * (sorted[(sorted.size() - 1) / 2] + sorted[sorted.size() / 2]);
        double sum = 0.0;
        std::vector<double> drifts; // dérive des chargeurs retenus
        for (size_t i = 0; i < speeds.size(); ++i) {
            if (med > 0.0 && std::abs(speeds[i] - med) <= kSpread * med) {
                sum += speeds[i];
                drifts.push_back(slope(takes_[i], &Sample::dx));
                ++r.used;
            }
        }
        if (r.used >= 2) {
            r.speed = sum / r.used;
            r.speedX = consistentDrift(drifts);
        }
        return r;
    }

    // % de stick donnant cette vitesse, par interpolation de la calibration {stick, px/s}. < 0 : hors calibration.
    static double stickFor(const std::vector<std::pair<double, double>> &calib, double speed) {
        for (size_t i = 1; i < calib.size(); ++i) {
            const auto &[p0, v0] = calib[i - 1];
            const auto &[p1, v1] = calib[i];
            if (speed >= v0 && speed <= v1 && v1 > v0) return p0 + (p1 - p0) * (speed - v0) / (v1 - v0);
        }
        return -1.0;
    }

    bool active() const { return active_.load(); }

    int count() {
        std::lock_guard<std::mutex> lk(mutex_);
        return static_cast<int>(takes_.size());
    }

    // Thread de traitement : plan gris natif (ou BGR) + heure de capture. Retourne un message à journaliser.
    std::string feed(const cv::Mat &frame, double tSec) {
        std::lock_guard<std::mutex> lk(mutex_);
        if (!active_.load()) return {};
        const MotionTracker::Motion m = tracker_.update(frame);
        const double dt = std::clamp(tSec - prevT_, 0.001, 0.25);
        prevT_ = tSec;
        frameW_ = frame.cols;
        frameH_ = frame.rows;

        // Le décor descend quand la vue monte, et part à gauche quand la vue va à droite
        const Sample s{tSec, -m.shift.x, m.shift.y, m.points};

        const bool shot = counterChanged(frame);

        if (!firing_) {
            pending_.push_back(s);
            while (!pending_.empty() && tSec - pending_.front().t > kStartGapSec + 0.05) pending_.pop_front();
            if (shot) {
                if (tSec - lastShotT_ <= kStartGapSec) {
                    // Début du tir = premier des deux changements
                    firing_ = true;
                    startT_ = lastShotT_;
                    current_.clear();
                    for (const Sample &p : pending_) {
                        if (p.t >= startT_) current_.push_back(p);
                    }
                    pending_.clear();
                }
                lastShotT_ = tSec;
            }
            return {};
        }

        current_.push_back(s);
        if (shot) lastShotT_ = tSec;
        if (tSec - lastShotT_ >= kShotGapSec || tSec - startT_ >= kMaxTakeSec) return finishTake();
        return {};
    }

private:
    // Chiffres du chargeur en cours (bas droite). Le décor est retiré avant le seuil : seuls les traits clairs restent.
    bool counterChanged(const cv::Mat &frame) {
        const cv::Rect roi = cv::Rect(frame.cols * counterX_.load() / 1920, frame.rows * counterY_.load() / 1080,
                                      frame.cols * 80 / 1920, frame.rows * 45 / 1080) &
                             cv::Rect(0, 0, frame.cols, frame.rows);
        if (roi.width < 8 || roi.height < 8) return false;
        cv::Mat gray = frame(roi), hat, mask, diff;
        if (gray.channels() != 1) cv::cvtColor(gray, gray, cv::COLOR_BGR2GRAY);
        if (gray.size() != cv::Size(80, 45)) cv::resize(gray, gray, cv::Size(80, 45), 0, 0, cv::INTER_AREA);
        cv::morphologyEx(gray, hat, cv::MORPH_TOPHAT, cv::getStructuringElement(cv::MORPH_RECT, {15, 15}));
        double strongest = 0.0;
        cv::minMaxLoc(hat, nullptr, &strongest);
        cv::threshold(hat, mask, std::clamp(strongest * 0.45, 16.0, 45.0), 255, cv::THRESH_BINARY);
        bool changed = false;
        if (!counter_.empty()) {
            cv::bitwise_xor(mask, counter_, diff);
            changed = cv::countNonZero(diff) > kCounterDiffPx;
        }
        counter_ = mask;
        return changed;
    }

    std::atomic<int> counterX_{1610}, counterY_{945}; // coin du compteur (repère 1920x1080)

    static std::string sanitize(const std::string &name) {
        std::string out;
        for (unsigned char c : name) out += (std::isalnum(c) || c == '-') ? char(c) : '_';
        return out.empty() ? std::string("arme") : out;
    }

    void resetMeasure() {
        tracker_.reset();
        counter_.release();
        lastShotT_ = -10.0;
        pending_.clear();
        current_.clear();
        firing_ = false;
    }

    // Dérive moyenne, seulement si elle est nette et de même sens à chaque chargeur
    static double consistentDrift(const std::vector<double> &v) {
        double mean = 0.0;
        for (double d : v) mean += d / v.size();
        if (std::abs(mean) < kMinDriftPxS) return 0.0;
        for (double d : v) {
            if (d * mean <= 0.0 || std::abs(d - mean) > 0.5 * std::abs(mean)) return 0.0;
        }
        return mean;
    }

    // Pente (px/s) du mouvement cumulé, par moindres carrés
    static double slope(const std::vector<Sample> &take, double Sample::*axis) {
        double n = 0, sx = 0, sy = 0, sxx = 0, sxy = 0, y = 0;
        for (const Sample &s : take) {
            y += s.*axis;
            const double x = s.t - take.front().t;
            n += 1; sx += x; sy += y; sxx += x * x; sxy += x * y;
        }
        const double den = n * sxx - sx * sx;
        return den > 1e-9 ? (n * sxy - sx * sy) / den : 0.0;
    }

    std::string finishTake() {
        firing_ = false;
        // Retire ce qui suit la dernière balle (retour de la vue)
        while (!current_.empty() && current_.back().t > lastShotT_) current_.pop_back();

        const double duration = lastShotT_ - startT_;
        double climb = 0.0, drift = 0.0;
        for (const Sample &s : current_) {
            drift += s.dx;
            climb += s.dy;
        }
        if (duration < kMinTakeSec || climb < kMinClimbPx) {
            current_.clear();
            return {};
        }
        const size_t count = current_.size();
        takes_.push_back(current_);
        current_.clear();

        char msg[220];
        if (!save()) {
            std::snprintf(msg, sizeof(msg), "[Recul] ERREUR : ecriture impossible du fichier JSON.");
        } else {
            std::snprintf(msg, sizeof(msg),
                          "[Recul] Chargeur %d : %.2f s, %d mesures, montee %.0f px, derive %.0f px",
                          int(takes_.size()), duration, int(count), climb, drift);
        }
        return msg;
    }

    // Un seul relevé brut par arme : les précédents sont supprimés pour ne pas encombrer le disque
    void removeOlderRecordings() const {
        const std::string name = path_.filename().string();
        const std::string prefix = weapon_ + "_";
        std::error_code ec;
        std::vector<std::filesystem::path> old;
        for (const auto &e : std::filesystem::directory_iterator(path_.parent_path(), ec)) {
            const std::string f = e.path().filename().string();
            // Même longueur et même début : seul l'horodatage diffère
            if (f != name && f.size() == name.size() && f.compare(0, prefix.size(), prefix) == 0 &&
                e.path().extension() == ".json") {
                old.push_back(e.path());
            }
        }
        for (const auto &p : old) std::filesystem::remove(p, ec);
    }

    bool save() const {
        std::ofstream f(path_, std::ios::trunc);
        if (!f) return false;
        f << "{\n  \"arme\": \"" << weapon_ << "\",\n"
          << "  \"image\": [" << frameW_ << ", " << frameH_ << "],\n"
          << "  \"colonnes\": [\"t_ms\", \"dx_px\", \"dy_px\", \"points\"],\n"
          << "  \"chargeurs\": [\n";
        for (size_t i = 0; i < takes_.size(); ++i) {
            f << "    [";
            const double t0 = takes_[i].empty() ? 0.0 : takes_[i].front().t;
            for (size_t j = 0; j < takes_[i].size(); ++j) {
                const Sample &s = takes_[i][j];
                char row[96];
                std::snprintf(row, sizeof(row), "[%.1f, %.3f, %.3f, %d]",
                              (s.t - t0) * 1000.0, s.dx, s.dy, s.points);
                f << (j ? ", " : "") << row;
            }
            f << "]" << (i + 1 < takes_.size() ? "," : "") << "\n";
        }
        f << "  ]\n}\n";
        return f.good();
    }

    std::mutex mutex_;
    std::atomic<bool> active_{false};
    std::string weapon_;
    std::filesystem::path path_;
    MotionTracker tracker_;
    double prevT_ = 0.0, startT_ = 0.0, lastShotT_ = -10.0;
    cv::Mat counter_;
    int frameW_ = 0, frameH_ = 0;
    bool firing_ = false;
    std::deque<Sample> pending_;
    std::vector<Sample> current_;
    std::vector<std::vector<Sample>> takes_;
};
