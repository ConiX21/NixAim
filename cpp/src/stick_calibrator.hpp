#pragma once
// Calibration stick -> vitesse de la vue : paliers vers le bas puis vers le haut, mesure en px/s.

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <deque>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <opencv2/opencv.hpp>
#include "recoil_recorder.hpp"
#include <string>
#include <vector>

class StickCalibrator {
public:
    static constexpr double kCountdownSec = 5.0; // le temps de prendre la manette et de maintenir L2
    static constexpr double kStepSec = 0.90;     // durée d'un demi-palier
    static constexpr double kSettleSec = 0.30;   // latence + montée en vitesse, non mesurées
    static constexpr double kPauseSec = 0.30;    // stick au repos entre deux paliers
    static constexpr std::array<double, 8> kLevels{8, 11, 14, 17, 20, 25, 30, 40};

    struct Output {
        double ry = 0.0;     // % de stick à envoyer (+ = vers le bas)
        std::string message; // à journaliser si non vide
    };

    void start(const std::filesystem::path &dir) {
        std::lock_guard<std::mutex> lk(mutex_);
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
        path_ = dir / "calibration.json";
        startT_ = -1.0;
        succeeded_.store(false);
        tracker_.reset();
        for (auto &v : speeds_) v.clear();
        for (auto &img : shots_) img.release();
        raw_ = "t_s,stick_pct,dx_px,dy_px,points\n";
        active_.store(true);
    }

    void cancel() {
        std::lock_guard<std::mutex> lk(mutex_);
        active_.store(false);
    }

    bool active() const { return active_.load(); }

    // Vrai si la dernière calibration terminée a été enregistrée
    bool succeeded() const { return succeeded_.load(); }

    // Avancement pour l'affichage : secondes restantes, et si l'on est encore dans le compte à rebours
    struct Progress {
        bool countdown;
        int seconds;
    };
    Progress progress() {
        std::lock_guard<std::mutex> lk(mutex_);
        const double el = startT_ < 0.0 ? 0.0 : prevT_ - startT_;
        const double total = kCountdownSec + double(kLevels.size()) * (2.0 * kStepSec + kPauseSec);
        const bool countdown = el < kCountdownSec;
        return {countdown, static_cast<int>(std::ceil(std::max(0.0, (countdown ? kCountdownSec : total) - el)))};
    }

    // Thread de traitement : plan gris natif (ou BGR) + heure de capture.
    Output update(const cv::Mat &frame, double tSec) {
        std::lock_guard<std::mutex> lk(mutex_);
        Output out;
        if (!active_.load()) return out;

        const MotionTracker::Motion m = tracker_.update(frame);
        if (startT_ < 0.0) {
            startT_ = tSec;
            prevT_ = tSec;
            return out;
        }
        const double dt = tSec - prevT_;
        prevT_ = tSec;

        const double el = tSec - startT_ - kCountdownSec;
        // Diagnostic : mouvement brut de chaque image, avec la commande en cours
        char line[120];
        std::snprintf(line, sizeof(line), "%.4f,%.0f,%.3f,%.3f,%d\n", el, lastRy_, -m.shift.x, m.shift.y, m.points);
        raw_ += line;
        lastRy_ = 0.0;
        if (el < 0.0) return out;

        const double cycle = 2.0 * kStepSec + kPauseSec;
        const size_t level = static_cast<size_t>(el / cycle);
        if (level >= kLevels.size()) {
            writeDiagnostic();
            out.message = finish();
            active_.store(false);
            return out;
        }

        const double inCycle = el - double(level) * cycle;
        if (inCycle >= 2.0 * kStepSec) return out; // pause, stick au repos

        const bool down = inCycle < kStepSec;
        out.ry = down ? kLevels[level] : -kLevels[level];
        lastRy_ = out.ry;

        const double inStep = down ? inCycle : inCycle - kStepSec;
        if (down && inStep >= kSettleSec && shots_[level].empty()) shots_[level] = frame.clone();
        if (inStep >= kSettleSec && dt > 0.001 && m.valid()) {
            // shift.y > 0 : la vue monte. Vers le bas on attend donc shift.y < 0.
            speeds_[level].push_back((down ? -m.shift.y : m.shift.y) / dt);
        }
        return out;
    }

private:
    static double median(std::vector<double> v) {
        if (v.empty()) return 0.0;
        std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
        return v[v.size() / 2];
    }

    void writeDiagnostic() const {
        const auto dir = path_.parent_path();
        std::ofstream(dir / "calibration_brut.csv", std::ios::trunc) << raw_;
        for (size_t i = 0; i < shots_.size(); ++i) {
            if (shots_[i].empty()) continue;
            const std::string name = "calib_palier_" + std::to_string(int(kLevels[i])) + ".jpg";
            cv::imwrite((dir / name).string(), shots_[i]);
        }
    }

    std::string finish() {
        std::array<double, kLevels.size()> px{};
        double best = 0.0;
        for (size_t i = 0; i < kLevels.size(); ++i) {
            px[i] = median(speeds_[i]);
            best = std::max(best, px[i]);
        }
        if (best < 20.0) {
            return "[Calib] ECHEC : la vue n'a pas bouge. Maintenez L2 pendant toute la calibration "
                   "(et verifiez le script Titan Two). Rien n'a ete enregistre.";
        }

        // La vitesse doit croître avec le stick (10 % de tolérance au bruit)
        double highest = 0.0;
        for (double v : px) {
            if (v < highest * 0.90 - 10.0) {
                return "[Calib] ECHEC : mesures incoherentes (la vitesse ne croit pas avec le stick). "
                       "Non enregistre ; voir calibration_brut.csv.";
            }
            highest = std::max(highest, v);
        }

        std::string msg = "[Calib] stick % -> px/s :";
        std::ofstream f(path_, std::ios::trunc);
        f << "{\n  \"colonnes\": [\"stick_pct\", \"px_s\", \"mesures\"],\n  \"paliers\": [\n";
        for (size_t i = 0; i < kLevels.size(); ++i) {
            char row[96];
            std::snprintf(row, sizeof(row), "    [%.0f, %.1f, %d]%s\n", kLevels[i], px[i],
                          int(speeds_[i].size()), i + 1 < kLevels.size() ? "," : "");
            f << row;
            std::snprintf(row, sizeof(row), "  %.0f%%=%.0f", kLevels[i], px[i]);
            msg += row;
        }
        f << "  ]\n}\n";
        f.flush();
        succeeded_.store(f.good());
        if (!f.good()) return "[Calib] ERREUR : ecriture impossible de calibration.json.";
        return msg;
    }

    std::mutex mutex_;
    std::atomic<bool> active_{false};
    std::atomic<bool> succeeded_{false};
    std::filesystem::path path_;
    MotionTracker tracker_;
    double startT_ = -1.0, prevT_ = 0.0;
    std::array<std::vector<double>, kLevels.size()> speeds_;
    std::array<cv::Mat, kLevels.size()> shots_;
    std::string raw_;
    double lastRy_ = 0.0;
};
