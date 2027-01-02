#pragma once
// GPS mini-carte : trouve le chemin par les rues jusqu'à un ennemi (losange jaune) placé devant soi,
// et dessine le prochain virage. Affichage seul : rien n'est envoyé à la manette.

#include <QColor>
#include <QImage>
#include <QPainter>
#include <QPainterPath>
#include <QPolygonF>
#include <QTransform>
#include <opencv2/opencv.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <queue>
#include <thread>
#include <vector>

namespace gps {

// Mini-carte dans l'image 1920 x 1080
constexpr int kZoneX = 135, kZoneY = 86, kZoneTaille = 222;
// Taille de travail, position du joueur, et bande du bord ignorée (marques d'ennemis hors de portée)
constexpr int kN = 296, kCx = 152, kCy = 146, kBord = 22;

struct Resultat {
    bool valide = false;
    int cote = 0;      // -1 gauche, 0 devant, 1 droite
    int rues = 0;      // rues à laisser passer avant de tourner
    int biais = 0;     // « devant » : inclinaison vers l'ennemi, en degrés (- = gauche)
    bool operator==(const Resultat &o) const {
        return valide == o.valide && cote == o.cote && rues == o.rues && std::abs(biais - o.biais) < 8;
    }
};

inline cv::Mat noyau(int n) { return cv::getStructuringElement(cv::MORPH_ELLIPSE, {n, n}); }

// Zones praticables : ni contour de bâtiment, ni toit, ni extérieur de la carte
inline cv::Mat rues(const cv::Mat &bgr) {
    cv::Mat gris, hsv, murs, flou, toit, hors;
    cv::cvtColor(bgr, gris, cv::COLOR_BGR2GRAY);
    cv::cvtColor(bgr, hsv, cv::COLOR_BGR2HSV);
    cv::dilate(gris > 125, murs, cv::Mat::ones(3, 3, CV_8U));
    cv::medianBlur(gris, flou, 9);
    cv::morphologyEx(flou > 72, toit, cv::MORPH_OPEN, noyau(13));
    cv::Mat a, b;
    cv::inRange(hsv, cv::Scalar(0, 56, 26), cv::Scalar(18, 255, 255), a);
    cv::inRange(hsv, cv::Scalar(165, 56, 26), cv::Scalar(180, 255, 255), b);
    cv::morphologyEx(a | b, hors, cv::MORPH_CLOSE, noyau(11));
    cv::morphologyEx(hors, hors, cv::MORPH_OPEN, noyau(15));
    return ~(murs | toit | hors);
}

// Losanges jaunes placés devant le joueur, à l'intérieur de la mini-carte
inline std::vector<cv::Point> ennemis(const cv::Mat &bgr) {
    cv::Mat hsv, jaune, labels, stats, centres;
    cv::cvtColor(bgr, hsv, cv::COLOR_BGR2HSV);
    cv::inRange(hsv, cv::Scalar(20, 171, 191), cv::Scalar(35, 255, 255), jaune);
    const int n = cv::connectedComponentsWithStats(jaune, labels, stats, centres);
    std::vector<cv::Point> out;
    for (int k = 1; k < n; ++k) {
        const int aire = stats.at<int>(k, cv::CC_STAT_AREA);
        if (aire < 30 || aire > 250 || stats.at<int>(k, cv::CC_STAT_WIDTH) > 20 ||
            stats.at<int>(k, cv::CC_STAT_HEIGHT) > 20) continue;
        const cv::Point p(int(centres.at<double>(k, 0)), int(centres.at<double>(k, 1)));
        if (p.x > kBord && p.x < kN - kBord && p.y > kBord && p.y < kCy - 15) out.push_back(p);
    }
    return out;
}

// La mini-carte est affichée si la flèche rose du joueur est à sa place
inline bool carteVisible(const cv::Mat &bgr) {
    cv::Mat hsv, a, b;
    cv::cvtColor(bgr(cv::Rect(kCx - 14, kCy - 14, 28, 28)), hsv, cv::COLOR_BGR2HSV);
    cv::inRange(hsv, cv::Scalar(0, 61, 171), cv::Scalar(12, 255, 255), a);
    cv::inRange(hsv, cv::Scalar(170, 61, 171), cv::Scalar(180, 255, 255), b);
    return cv::countNonZero(a | b) >= 80;
}

// Chemin du joueur à l'ennemi le plus proche par les rues (il préfère le milieu des rues)
inline std::vector<cv::Point> chemin(const cv::Mat &libre, const std::vector<cv::Point> &buts) {
    cv::Mat dist;
    cv::distanceTransform(libre, dist, cv::DIST_L2, 3);
    std::vector<float> cout(kN * kN, 1e18f);
    std::vector<int> prec(kN * kN, -1);
    using Noeud = std::pair<float, int>;
    std::priority_queue<Noeud, std::vector<Noeud>, std::greater<Noeud>> file;
    cout[kCy * kN + kCx] = 0;
    file.push({0.f, kCy * kN + kCx});
    while (!file.empty()) {
        const auto [c, i] = file.top();
        file.pop();
        if (c > cout[i]) continue;
        const int x = i % kN, y = i / kN;
        for (const auto &b : buts) {
            if (std::abs(x - b.x) + std::abs(y - b.y) > 3) continue;
            std::vector<cv::Point> r;
            for (int j = i; j >= 0; j = prec[j]) r.emplace_back(j % kN, j / kN);
            std::reverse(r.begin(), r.end());
            return r;
        }
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                const int nx = x + dx, ny = y + dy;
                if ((!dx && !dy) || nx < 0 || ny < 0 || nx >= kN || ny >= kN || !libre.at<uchar>(ny, nx)) continue;
                const float pas = (dx && dy) ? 1.41f : 1.0f;
                const float nc = c + pas * (1.0f + 6.0f / (1.0f + dist.at<float>(ny, nx)));
                if (nc < cout[ny * kN + nx]) {
                    cout[ny * kN + nx] = nc;
                    prec[ny * kN + nx] = i;
                    file.push({nc, ny * kN + nx});
                }
            }
        }
    }
    return {};
}

inline bool ligneDirecte(const cv::Mat &libre, cv::Point but) {
    cv::LineIterator it(libre, {kCx, kCy}, but);
    for (int i = 0; i < it.count; ++i, ++it) {
        if (!**it) return false;
    }
    return true;
}

// Traduit le chemin en consigne : premier virage, et rues à passer avant
inline Resultat consigne(const std::vector<cv::Point> &r, const cv::Mat &libre) {
    Resultat res;
    if (r.empty()) return res;
    for (const auto &p : r) {
        if (p.y > kCy + 25) return res; // il faudrait d'abord reculer : pas de flèche
    }
    res.valide = true;
    const cv::Point but = r.back();
    const double angleBut = std::atan2(double(but.x - kCx), double(kCy - but.y)) * 180.0 / CV_PI;
    // Ennemi en vue directe : tout droit, incliné de son côté ; franchement sur le côté : on tourne
    if (ligneDirecte(libre, but)) {
        if (std::abs(angleBut) > 60) res.cote = angleBut > 0 ? 1 : -1;
        else res.biais = int(std::round(angleBut));
        return res;
    }
    std::vector<cv::Point> simple;
    cv::approxPolyDP(r, simple, 9, false);
    cv::Point coin;
    for (size_t i = 0; i + 1 < simple.size(); ++i) {
        const cv::Point d = simple[i + 1] - simple[i];
        const double angle = std::atan2(double(d.x), double(-d.y)) * 180.0 / CV_PI;
        if (std::hypot(d.x, d.y) >= 22 && std::abs(angle) >= 50) {
            coin = simple[i];
            res.cote = angle > 0 ? 1 : -1;
            break;
        }
    }
    if (res.cote == 0) {
        res.biais = int(std::round(std::clamp(angleBut, -35.0, 35.0)));
        return res;
    }
    size_t fin = 0;
    for (size_t i = 1; i < r.size(); ++i) {
        if (cv::norm(r[i] - coin) < cv::norm(r[fin] - coin)) fin = i;
    }
    // Rues passées : ouvertures profondes du côté du virage, avant le carrefour où l'on tourne
    int nb = 0, largeur = 0;
    for (size_t i = 0; i + 22 < fin; ++i) {
        int d = 1;
        while (d < 60) {
            const int x = r[i].x + res.cote * d;
            if (x < 0 || x >= kN || !libre.at<uchar>(r[i].y, x)) break;
            ++d;
        }
        if (d >= 55) {
            ++largeur;
        } else {
            nb += largeur >= 10;
            largeur = 0;
        }
    }
    nb += largeur >= 10;
    res.rues = std::min(nb, 3);
    return res;
}

// `bgr` : la mini-carte à la taille de travail
inline Resultat analyser(const cv::Mat &bgr, std::vector<cv::Point> *trace = nullptr) {
    if (!carteVisible(bgr)) return {};
    const auto buts = ennemis(bgr);
    if (buts.empty()) return {};
    cv::Mat libre = rues(bgr);
    cv::circle(libre, {kCx, kCy}, 13, 255, -1);
    for (const auto &b : buts) cv::circle(libre, b, 11, 255, -1);
    const auto r = chemin(libre, buts);
    if (trace) *trace = r;
    return consigne(r, libre);
}

// Flèche inclinée vers l'avant, avec épaisseur ; les rues à ne pas prendre sont grisées en fondu
inline QImage fleche(const Resultat &res, const QColor &vert = QColor(0, 255, 130),
                     const QColor &gris = QColor(170, 178, 190), double echelle = 1.0) {
    if (!res.valide) return {};
    constexpr int W = 300, H = 270;
    const int we = int(W * echelle), he = int(H * echelle);
    QImage plat(we, he, QImage::Format_ARGB32_Premultiplied);
    plat.fill(Qt::transparent);
    {
        QPainter p(&plat);
        p.setRenderHint(QPainter::Antialiasing);
        p.scale(echelle, echelle);
        const double x = res.cote == 0 ? 150 : (res.cote > 0 ? 110 : 190);
        const double haut = 60, bas = H - 10;
        for (int k = 0; k < res.rues && res.cote != 0; ++k) {
            const double y = haut + (k + 1) * (bas - haut) / (res.rues + 1);
            QLinearGradient g(x, y, x + res.cote * 80, y);
            QColor debut = gris, fin = gris;
            debut.setAlpha(235);
            fin.setAlpha(0);
            g.setColorAt(0, debut);
            g.setColorAt(1, fin);
            p.setPen(QPen(QBrush(g), 18, Qt::SolidLine, Qt::FlatCap));
            p.drawLine(QPointF(x, y), QPointF(x + res.cote * 80, y));
        }
        p.setPen(QPen(vert, 21, Qt::SolidLine, Qt::FlatCap, Qt::RoundJoin));
        const auto pointe = [&](QPointF c, double dx, double dy) {
            p.save();
            p.setPen(Qt::NoPen);
            p.setBrush(vert);
            p.drawPolygon(QPolygonF({c + QPointF(dx * 44, dy * 44), c + QPointF(-dy * 35, dx * 35),
                                     c + QPointF(dy * 35, -dx * 35)}));
            p.restore();
        };
        if (res.cote == 0) {
            const double a = res.biais * CV_PI / 180.0, longueur = bas - haut - 20;
            const QPointF depart(x, bas), bout(x + std::sin(a) * longueur, bas - std::cos(a) * longueur);
            p.drawLine(depart, bout);
            pointe(bout, std::sin(a), -std::cos(a));
        } else {
            QPainterPath route(QPointF(x, bas));
            route.lineTo(x, haut + 28);
            route.quadTo(x, haut, x + res.cote * 28, haut);
            route.lineTo(x + res.cote * 78, haut);
            p.drawPath(route);
            pointe(QPointF(x + res.cote * 76, haut), res.cote, 0);
        }
    }
    QImage ombre = plat;
    {
        QPainter p(&ombre);
        p.setCompositionMode(QPainter::CompositionMode_SourceAtop);
        p.fillRect(ombre.rect(), QColor(0, 0, 0, 140));
    }
    const auto quad = [echelle](std::initializer_list<QPointF> pts) {
        QPolygonF q;
        for (const QPointF &pt : pts) q << pt * echelle;
        return q;
    };
    QTransform tr;
    QTransform::quadToQuad(quad({{0, 0}, {W, 0}, {W, H}, {0, H}}),
                           quad({{70, 40}, {W - 70, 40}, {W + 14, H - 14}, {-14, H - 14}}), tr);
    QImage out(we, he, QImage::Format_ARGB32_Premultiplied);
    out.fill(Qt::transparent);
    QPainter p(&out);
    p.setRenderHint(QPainter::Antialiasing);
    p.setRenderHint(QPainter::SmoothPixmapTransform);
    for (int d = int(9 * echelle); d >= 0; --d) {
        p.save();
        p.translate(0, d);
        p.setTransform(tr, true);
        p.drawImage(0, 0, d ? ombre : plat);
        p.restore();
    }
    p.end();
    return out.convertToFormat(QImage::Format_ARGB32); // le rendu D3D attend des couleurs non prémultipliées
}

// Analyse dans un fil à part, cinq fois par seconde : la détection et la visée ne sont pas ralenties
class Navigateur {
public:
    Navigateur() : fil_([this] { boucle(); }) {}
    ~Navigateur() {
        {
            std::lock_guard<std::mutex> lk(mutex_);
            fin_ = true;
        }
        cv_.notify_one();
        fil_.join();
    }

    std::atomic<bool> actif{false};
    // Cadre analysé (repère 1920 x 1080), et ce qu'il faut dessiner sur la vidéo
    std::atomic<int> zoneX{kZoneX}, zoneY{kZoneY}, zoneTaille{kZoneTaille};
    std::atomic<bool> tracer{true}, montrerCadre{false};

    // Dernier chemin trouvé, en coordonnées de travail (0..kN) ; vide s'il date
    std::vector<cv::Point> lireTrace() {
        std::lock_guard<std::mutex> lk(mutex_);
        if (std::chrono::steady_clock::now() - traceVue_ > std::chrono::milliseconds(700)) return {};
        return trace_;
    }

    // Cadre dans une image de la taille donnée
    cv::Rect zone(int largeur, int hauteur) const {
        // Coordonnées paires : la couleur NV12 est partagée par blocs de 2 x 2
        return cv::Rect(largeur * zoneX.load() / 1920 & ~1, hauteur * zoneY.load() / 1080 & ~1,
                        largeur * zoneTaille.load() / 1920 & ~1, hauteur * zoneTaille.load() / 1080 & ~1);
    }

    // `image` : image complète, BGR ou NV12 (dans ce cas un seul canal, hauteur x 1,5)
    void offrir(const cv::Mat &image, int largeur, int hauteur, bool nv12) {
        if (!actif.load() || image.empty()) return;
        const auto now = std::chrono::steady_clock::now();
        if (now - dernier_ < std::chrono::milliseconds(200)) return;
        dernier_ = now;
        const cv::Rect z = this->zone(largeur, hauteur);
        if (z.width < 40 || z.x + z.width > largeur || z.y + z.height > hauteur) return;
        cv::Mat bgr;
        if (nv12) {
            const cv::Mat y = image(z);
            const cv::Mat uv(z.height / 2, z.width / 2, CV_8UC2,
                             const_cast<uchar *>(image.ptr(hauteur + z.y / 2)) + z.x, image.step);
            cv::cvtColorTwoPlane(y, uv, bgr, cv::COLOR_YUV2BGR_NV12);
        } else {
            bgr = image(z).clone();
        }
        {
            std::lock_guard<std::mutex> lk(mutex_);
            carte_ = std::move(bgr);
        }
        cv_.notify_one();
    }

    // Consigne à afficher ; non valide si rien de récent
    Resultat lire() {
        std::lock_guard<std::mutex> lk(mutex_);
        if (std::chrono::steady_clock::now() - vu_ > std::chrono::milliseconds(700)) return {};
        return affiche_;
    }

private:
    void boucle() {
        Resultat precedent;
        while (true) {
            cv::Mat carte;
            {
                std::unique_lock<std::mutex> lk(mutex_);
                cv_.wait(lk, [this] { return fin_ || !carte_.empty(); });
                if (fin_) return;
                carte = std::move(carte_);
                carte_.release();
            }
            cv::resize(carte, carte, {kN, kN}, 0, 0, cv::INTER_CUBIC);
            std::vector<cv::Point> trace;
            const Resultat res = analyser(carte, &trace);
            std::lock_guard<std::mutex> lk(mutex_);
            if (res.valide) {
                trace_ = std::move(trace);
                traceVue_ = std::chrono::steady_clock::now();
            }
            // Une consigne doit être confirmée deux fois avant de remplacer l'affichage
            if (res.valide && res == precedent) {
                affiche_ = res;
                vu_ = std::chrono::steady_clock::now();
            }
            precedent = res;
        }
    }

    std::mutex mutex_;
    std::condition_variable cv_;
    cv::Mat carte_;
    bool fin_ = false;
    Resultat affiche_;
    std::vector<cv::Point> trace_;
    std::chrono::steady_clock::time_point vu_{}, dernier_{}, traceVue_{};
    std::thread fil_; // en dernier : démarre quand tout le reste est prêt
};

} // namespace gps
