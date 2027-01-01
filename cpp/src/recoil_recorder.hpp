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
    static constexpr double kStartUpPxS = 45.0;   // montée moyenne (5 images) qui déclenche un chargeur
    static constexpr double kQuietSec = 0.40;     // sans nouveau sommet : le tir est fini
    static constexpr double kMinTakeSec = 0.80;   // plus court : pas un chargeur
    static constexpr double kMinClimbPx = 40.0;   // montée plus faible : ignoré (rechargement)
    static constexpr double kNewPeakPx = 3.0;     // gain minimal pour compter un nouveau sommet
    static constexpr double kMaxTakeSec = 12.0;
    static constexpr double kSpread = 0.25;       // écart toléré entre chargeurs
    static constexpr size_t kPreRoll = 5;         // images gardées avant le déclenchement

    struct Result {
        int takes = 0;        // chargeurs enregistrés
        int used = 0;         // chargeurs concordants
        double speed = 0.0;   // vitesse de montée retenue (px/s), 0 si moins de 2 concordants
    };

    struct Sample {
        double t;        // secondes, horloge de capture
        double dx;       // px, + = la vue part à droite
        double dy;       // px, + = la vue monte
        int points;      // points suivis
    };

    // Thread UI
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
        Result r;
        r.takes = static_cast<int>(takes_.size());
        std::vector<double> speeds;
        for (const auto &take : takes_) speeds.push_back(slope(take));
        if (speeds.empty()) return r;
        std::vector<double> sorted = speeds;
        std::sort(sorted.begin(), sorted.end());
        const double med = 0.5 * (sorted[(sorted.size() - 1) / 2] + sorted[sorted.size() / 2]);
        double sum = 0.0;
        for (double v : speeds) {
            if (med > 0.0 && std::abs(v - med) <= kSpread * med) {
                sum += v;
                ++r.used;
            }
        }
        if (r.used >= 2) r.speed = sum / r.used;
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

        if (!firing_) {
            pending_.push_back(s);
            if (pending_.size() > kPreRoll) pending_.pop_front();
            double up = 0.0;
            for (const Sample &p : pending_) up += p.dy;
            if (pending_.size() == kPreRoll && up / std::max(0.001, tSec - pending_.front().t) >= kStartUpPxS) {
                firing_ = true;
                current_.assign(pending_.begin(), pending_.end());
                pending_.clear();
                startT_ = tSec;
                peakT_ = tSec;
                climb_ = 0.0;
                peak_ = 0.0;
            }
            return {};
        }

        current_.push_back(s);
        // Fin sur le sommet de la montée : le retour de la vue et le rechargement sont exclus
        climb_ += s.dy;
        if (climb_ > peak_ + kNewPeakPx) {
            peak_ = climb_;
            peakT_ = tSec;
        }
        if (tSec - peakT_ >= kQuietSec || tSec - startT_ >= kMaxTakeSec) return finishTake();
        return {};
    }

private:
    static std::string sanitize(const std::string &name) {
        std::string out;
        for (unsigned char c : name) out += (std::isalnum(c) || c == '-') ? char(c) : '_';
        return out.empty() ? std::string("arme") : out;
    }

    void resetMeasure() {
        tracker_.reset();
        pending_.clear();
        current_.clear();
        firing_ = false;
    }

    // Pente (px/s) de la montée cumulée, par moindres carrés
    static double slope(const std::vector<Sample> &take) {
        double n = 0, sx = 0, sy = 0, sxx = 0, sxy = 0, y = 0;
        for (const Sample &s : take) {
            y += s.dy;
            const double x = s.t - take.front().t;
            n += 1; sx += x; sy += y; sxx += x * x; sxy += x * y;
        }
        const double den = n * sxx - sx * sx;
        return den > 1e-9 ? (n * sxy - sx * sy) / den : 0.0;
    }

    std::string finishTake() {
        firing_ = false;
        const double duration = peakT_ - startT_;
        if (duration < kMinTakeSec || peak_ < kMinClimbPx) {
            current_.clear();
            return {};
        }
        // Retire tout ce qui suit le sommet
        while (!current_.empty() && current_.back().t > peakT_) current_.pop_back();

        double climb = 0.0, drift = 0.0;
        for (const Sample &s : current_) {
            drift += s.dx;
            climb += s.dy;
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
    double prevT_ = 0.0, startT_ = 0.0, peakT_ = 0.0, climb_ = 0.0, peak_ = 0.0;
    int frameW_ = 0, frameH_ = 0;
    bool firing_ = false;
    std::deque<Sample> pending_;
    std::vector<Sample> current_;
    std::vector<std::vector<Sample>> takes_;
};
