#pragma once
// Témoins discrets sur la vidéo : un pictogramme par fonction automatique activée, pâle au repos,
// éclairé quand VectorAim la déclenche. Dessinés à la main, sans dépendre d'une police.

#include <QColor>
#include <QImage>
#include <QPainter>
#include <QPainterPath>
#include <chrono>
#include <cstdint>

namespace temoins {

enum Fonction { TirAuto, Couteau, Recharge, Strafe, Changement, Posture, Ping, Verrou, Nombre };

inline const char *nom(int f) {
    static const char *noms[Nombre] = {"Tir auto", "Couteau", "Rechargement", "Strafe",
                                       "Changement d'arme", "Posture", "Ping", "Verrouillage"};
    return noms[f];
}

inline int64_t maintenantMs() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Pictogramme dans un carré de 24 x 24 ; `allonge` choisit la silhouette de la posture
inline void dessiner(QPainter &p, int f, const QColor &c, bool allonge) {
    const QPen trait(c, 2.0, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin);
    p.setPen(trait);
    p.setBrush(Qt::NoBrush);
    const auto plein = [&](const QPolygonF &forme) {
        p.setBrush(c);
        p.drawPolygon(forme);
        p.setBrush(Qt::NoBrush);
    };
    switch (f) {
    case TirAuto: // trois balles
        for (double x : {5.0, 12.0, 19.0}) {
            QPainterPath balle;
            balle.moveTo(x - 2, 19);
            balle.lineTo(x - 2, 9);
            balle.quadTo(x - 2, 5, x, 4);
            balle.quadTo(x + 2, 5, x + 2, 9);
            balle.lineTo(x + 2, 19);
            balle.closeSubpath();
            p.fillPath(balle, c);
        }
        break;
    case Couteau: // lame, garde et manche
        plein(QPolygonF({{20, 3}, {18, 10}, {11, 16}, {8, 13}, {14, 6}}));
        p.drawLine(QPointF(6, 12), QPointF(12, 18));
        p.drawLine(QPointF(8, 16), QPointF(4, 20));
        break;
    case Recharge: // flèche circulaire
        p.drawArc(QRectF(5, 5, 14, 14), 60 * 16, 290 * 16);
        plein(QPolygonF({{14, 2}, {21, 6}, {14, 10}}));
        break;
    case Strafe: // double flèche horizontale
        p.drawLine(QPointF(6, 12), QPointF(18, 12));
        plein(QPolygonF({{2, 12}, {8, 7}, {8, 17}}));
        plein(QPolygonF({{22, 12}, {16, 7}, {16, 17}}));
        break;
    case Changement: // deux flèches opposées
        p.drawLine(QPointF(4, 8), QPointF(16, 8));
        plein(QPolygonF({{21, 8}, {15, 4}, {15, 12}}));
        p.drawLine(QPointF(20, 16), QPointF(8, 16));
        plein(QPolygonF({{3, 16}, {9, 12}, {9, 20}}));
        break;
    case Posture:
        p.setBrush(c);
        if (allonge) { // silhouette couchée
            p.drawEllipse(QPointF(19, 13), 2.5, 2.5);
            p.drawLine(QPointF(4, 17), QPointF(15, 16));
            p.drawLine(QPointF(13, 16), QPointF(18, 19));
        } else { // silhouette accroupie
            p.drawEllipse(QPointF(13, 5), 2.5, 2.5);
            p.drawPolyline(QPolygonF({{13, 9}, {10, 14}, {16, 15}, {14, 20}}));
            p.drawPolyline(QPolygonF({{10, 14}, {7, 20}}));
        }
        p.drawLine(QPointF(3, 22), QPointF(21, 22));
        break;
    case Ping: { // épingle de carte
        QPainterPath pin;
        pin.moveTo(12, 22);
        pin.cubicTo(4, 13, 4, 3, 12, 3);
        pin.cubicTo(20, 3, 20, 13, 12, 22);
        p.drawPath(pin);
        p.setBrush(c);
        p.drawEllipse(QPointF(12, 10), 2.2, 2.2);
        break;
    }
    case Verrou: // cadenas
        p.drawArc(QRectF(8, 3, 8, 12), 0, 180 * 16);
        p.drawLine(QPointF(8, 9), QPointF(8, 11));
        p.drawLine(QPointF(16, 9), QPointF(16, 11));
        p.setBrush(c);
        p.drawRoundedRect(QRectF(5, 11, 14, 10), 2, 2);
        break;
    default:
        break;
    }
}

// Bande des fonctions activées (bits de `actives`), celles de `allumees` en couleur. Vide si aucune.
inline QImage bande(int actives, int allumees, bool allonge, const QColor &couleur) {
    constexpr int kCase = 30;
    int n = 0;
    for (int f = 0; f < Nombre; ++f) n += (actives >> f) & 1;
    if (n == 0) return {};

    QImage img(n * kCase + 6, kCase + 6, QImage::Format_ARGB32);
    img.fill(Qt::transparent);
    QPainter p(&img);
    p.setRenderHint(QPainter::Antialiasing, true);
    p.setPen(Qt::NoPen);
    p.setBrush(QColor(10, 14, 20, 110));
    p.drawRoundedRect(QRectF(img.rect()), 7, 7);

    int x = 3;
    for (int f = 0; f < Nombre; ++f) {
        if (!((actives >> f) & 1)) continue;
        const bool on = (allumees >> f) & 1;
        if (on) {
            QColor fond = couleur;
            fond.setAlpha(60);
            p.setPen(Qt::NoPen);
            p.setBrush(fond);
            p.drawRoundedRect(QRectF(x + 1, 4, kCase - 2, kCase - 2), 5, 5);
        }
        p.save();
        p.translate(x + (kCase - 24) / 2.0, 3 + (kCase - 24) / 2.0);
        dessiner(p, f, on ? couleur : QColor(255, 255, 255, 80), allonge);
        p.restore();
        x += kCase;
    }
    return img;
}

} // namespace temoins
