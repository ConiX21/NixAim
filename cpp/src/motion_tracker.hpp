#pragma once
// Mouvement du décor entre deux images par suivi de points (Lucas-Kanade), médiane des déplacements.
// Validé sur de vrais tirs : robuste aux rayures du mur, à la fumée et aux douilles.

#include <algorithm>
#include <opencv2/opencv.hpp>
#include <opencv2/video/tracking.hpp>
#include <vector>

class MotionTracker {
public:
    struct Motion {
        cv::Point2d shift{0.0, 0.0}; // pixels natifs, sens du DÉCOR (y > 0 : le décor descend = la vue monte)
        int points = 0;              // points suivis ; < kMinPoints : mesure absente
        bool valid() const { return points >= kMinPoints; }
    };
    static constexpr int kMinPoints = 8;

    void reset() { prev_.release(); }

    // Image native grise ou BGR. La première image après reset() ne donne pas de mesure.
    Motion update(const cv::Mat &frame) {
        Motion m;
        // Deux tiers hauts, demi-résolution
        cv::Mat cur;
        cv::resize(frame(cv::Rect(0, 0, frame.cols, frame.rows * 2 / 3)), cur, cv::Size(), 0.5, 0.5, cv::INTER_AREA);
        if (cur.channels() != 1) cv::cvtColor(cur, cur, cv::COLOR_BGR2GRAY);
        if (prev_.size() != cur.size()) {
            prev_ = cur;
            buildMask(cur.size());
            return m;
        }

        std::vector<cv::Point2f> from, to, back;
        cv::goodFeaturesToTrack(prev_, from, 300, 0.005, 7, mask_);
        if (!from.empty()) {
            std::vector<uchar> okTo, okBack;
            std::vector<float> err;
            cv::calcOpticalFlowPyrLK(prev_, cur, from, to, okTo, err, cv::Size(21, 21), 3);
            cv::calcOpticalFlowPyrLK(cur, prev_, to, back, okBack, err, cv::Size(21, 21), 3);
            std::vector<float> dx, dy;
            for (size_t i = 0; i < from.size(); ++i) {
                // Aller-retour : on ne garde que les points qui reviennent à leur place
                if (okTo[i] && okBack[i] && cv::norm(back[i] - from[i]) < 0.3) {
                    dx.push_back(to[i].x - from[i].x);
                    dy.push_back(to[i].y - from[i].y);
                }
            }
            m.points = static_cast<int>(dx.size());
            if (m.valid()) m.shift = {2.0 * median(dx), 2.0 * median(dy)};
        }
        prev_ = cur;
        return m;
    }

private:
    static double median(std::vector<float> &v) {
        std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
        return v[v.size() / 2];
    }

    // Exclut le texte du HUD (haut gauche) et la colonne de l'arme / fumée (centre)
    void buildMask(cv::Size s) {
        mask_ = cv::Mat::zeros(s, CV_8UC1);
        mask_(cv::Rect(10, 10, s.width - 20, s.height - 18)) = 255;
        mask_(cv::Rect(0, 0, s.width * 27 / 100, s.height / 2)) = 0;
        mask_(cv::Rect(s.width * 385 / 1000, 0, s.width / 4, s.height)) = 0;
    }

    cv::Mat prev_, mask_;
};
