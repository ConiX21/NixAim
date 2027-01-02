#pragma once
// Estime le mouvement de la vue déjà commandé mais pas encore visible à l'image (retard de la chaîne),
// à partir de la calibration du stick (recoil/calibration.json : [position %, vitesse px/s]).

#include <QFile>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QString>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <deque>
#include <utility>
#include <vector>

class MotionPredictor {
public:
    using Clock = std::chrono::steady_clock;

    void load(const QString &calibrationPath) {
        calib_.clear();
        QFile f(calibrationPath);
        if (!f.open(QIODevice::ReadOnly)) return;
        for (const auto &row : QJsonDocument::fromJson(f.readAll()).object().value("paliers").toArray()) {
            const QJsonArray a = row.toArray();
            calib_.emplace_back(a.at(0).toDouble(), a.at(1).toDouble());
        }
    }

    bool ready() const { return calib_.size() >= 2; }

    // Commande de visée envoyée à l'instant t (pourcentage de stick, hors compensation d'arme)
    void record(Clock::time_point t, double rx, double ry) {
        history_.push_back({t, rx, ry});
        while (history_.size() > 1 && t - history_[1].t > std::chrono::milliseconds(400)) history_.pop_front();
    }

    // Déplacement (px) du viseur provoqué par les commandes des `latencySec` dernières secondes
    std::pair<double, double> pending(Clock::time_point now, double latencySec) const {
        double x = 0.0, y = 0.0;
        if (!ready() || latencySec <= 0.0) return {x, y};
        for (size_t i = 0; i < history_.size(); ++i) {
            const Clock::time_point end = i + 1 < history_.size() ? history_[i + 1].t : now;
            // Part de cette commande comprise dans la fenêtre [now - latence, now]
            const double from = std::min(latencySec, std::chrono::duration<double>(now - history_[i].t).count());
            const double to = std::max(0.0, std::chrono::duration<double>(now - end).count());
            if (from <= to) continue;
            const double mag = std::hypot(history_[i].rx, history_[i].ry);
            if (mag <= 0.0) continue;
            const double moved = speed(mag) * (from - to);
            x += moved * history_[i].rx / mag;
            y += moved * history_[i].ry / mag;
        }
        return {x, y};
    }

    // Vitesse moyenne de la vue (px/s) visible à l'écran à l'instant `now` (issue des commandes d'il y a `latencySec`)
    std::pair<double, double> cameraVelocityAt(Clock::time_point now, double latencySec) const {
        if (!ready() || history_.empty()) return {0.0, 0.0};
        constexpr double kWinSec = 0.035;
        const double winOld = std::max(0.0, latencySec) + kWinSec;
        const double winNew = std::max(0.0, latencySec);
        double dx = 0.0, dy = 0.0;
        double covered = 0.0;
        for (size_t i = 0; i < history_.size(); ++i) {
            const Clock::time_point end = i + 1 < history_.size() ? history_[i + 1].t : now;
            const double ageStart = std::chrono::duration<double>(now - history_[i].t).count();
            const double ageEnd = std::chrono::duration<double>(now - end).count();
            const double segOld = std::min(winOld, ageStart);
            const double segNew = std::max(winNew, ageEnd);
            if (segOld <= segNew) continue;
            const double dt = segOld - segNew;
            covered += dt;
            const double mag = std::hypot(history_[i].rx, history_[i].ry);
            if (mag <= 0.0) continue;
            const double moved = speed(mag) * dt;
            dx += moved * history_[i].rx / mag;
            dy += moved * history_[i].ry / mag;
        }
        if (covered <= 1e-4) return {0.0, 0.0};
        return {dx / covered, dy / covered};
    }

private:
    struct Command {
        Clock::time_point t;
        double rx, ry;
    };

    // Vitesse de la vue (px/s) pour une position de stick ; prolongée au-delà des paliers mesurés
    double speed(double stick) const {
        constexpr double kDeadzone = 5.0; // en dessous, la manette ne bouge pas
        if (stick <= calib_.front().first) {
            const double span = std::max(1.0, calib_.front().first - kDeadzone);
            return calib_.front().second * std::max(0.0, stick - kDeadzone) / span;
        }
        for (size_t i = 1; i < calib_.size(); ++i) {
            if (stick <= calib_[i].first || i + 1 == calib_.size()) {
                const auto &[p0, v0] = calib_[i - 1];
                const auto &[p1, v1] = calib_[i];
                return v0 + (v1 - v0) * (stick - p0) / std::max(0.1, p1 - p0);
            }
        }
        return 0.0;
    }

    std::vector<std::pair<double, double>> calib_;
    std::deque<Command> history_;
};
