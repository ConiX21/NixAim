#include <QApplication>
#include <QProcess>
#include <QMessageBox>
#include <QCheckBox>
#include <QColorDialog>
#include <QComboBox>
#include <QElapsedTimer>
#include <QFont>
#include <QFontMetrics>
#include <QFrame>
#include <QGuiApplication>
#include <QHBoxLayout>
#include <QImage>
#include <QKeyEvent>
#include <QLabel>
#include <QMetaObject>
#include <QMouseEvent>
#include <QPainter>
#include <QPen>
#include <QPlainTextEdit>
#include <QPushButton>
#include <QResizeEvent>
#include <QScreen>
#include <QScrollArea>
#include <QSettings>
#include <QShowEvent>
#include <QSlider>
#include <QStackedWidget>
#include <QString>
#include <QStringList>
#include <QTime>
#include <QTimer>
#include <QVBoxLayout>
#include <QWidget>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <functional>
#include <iostream>
#include <memory>
#include <mutex>
#include <opencv2/opencv.hpp>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "cod_test_image.hpp"
#include "titan_hid.hpp"
#include "favorites.hpp"
#include "cursor_hide.hpp"
#include "temoins.hpp"
#include "etat_panel.hpp"
#include "gps_panel.hpp"
#include "splash.hpp"
#include "yolo.hpp"
#ifdef _WIN32
#include "d3d11_renderer.hpp"
#include "elgato_mf.hpp"
#include "recoil_recorder.hpp"
#include "stick_calibrator.hpp"
#include "recoil_panel.hpp"
#include "weapon_ocr.hpp"
#include "notice_panel.hpp"
#include <map>
#include "ui_kit.hpp"
#include "motion_predict.hpp"
#include <mmsystem.h>
#include <dwmapi.h>
#endif

#ifndef MODEL_BODY
#define MODEL_BODY "C:/projects/Robot IA Vision/yolo26n.onnx"
#endif

#ifndef MODEL_TAG
#define MODEL_TAG "C:/projects/Robot IA Vision/runs/detect/train-2/weights/best.onnx"
#endif

namespace {

struct Cible {
    double x;
    double y;
    bool isEnemyTag;
};

struct CrosshairConfig {
    bool enabled = true;
    int style = 1;       // 0=Croix, 1=Croix ouverte, 2=Point, 3=Cercle, 4=Croix+Cercle
    int sizePx = 12;     // 4..40 px
    int thicknessPx = 2; // 1..6 px
    QColor color = QColor(0, 255, 90, 240);
};

struct DisplayOverlayConfig {
    bool showFps = true;
    bool showCamFps = true;
    int fontSizePx = 16; // 10..32 px
    int position = 0;    // 0=Haut-Gauche, 1=Haut-Centre, 2=Haut-Droite, 3=Bas-Gauche, 4=Bas-Centre, 5=Bas-Droite
    QColor color = QColor(0, 255, 130, 255);
};

struct AimOverlayConfig {
    bool showEnemies = true;     // Overlay tags + corps + visée ennemis
    bool showAllies = true;      // Overlay tags + corps alliés
    bool showGenericBody = true; // Cadre gris générique des personnes
    int roiShape = 0;            // 0 = Carré, 1 = Rond (impacte aussi la détection/tracking)
    int roiRadiusPx = 320;       // Rayon du ROI en pixels (défaut = 320 px -> zone 640x640)
    int roiCornerRadiusPx = 0;   // Arrondi des coins du ROI carré (0..120 px)
    int boxRadiusPx = 0;         // Arrondi des coins des box de détection (0..30 px)
    QColor roiColor = QColor(0, 217, 72, 200);
};

enum class GameLogicMode {
    CodMw4Nametags = 0,
    FortnitePending = 1
};

struct GameProfile {
    QString id;
    QString displayName;
    QString description;
    std::string bodyVam;
    std::string bodyOnnx;
    std::string bodyRel;
    std::string tagVam;
    std::string tagOnnx;
    std::string tagRel;
    float confBody = 0.30f;
    float confTag = 0.25f;
    double defaultOffsetYPx = 40.0;
    GameLogicMode logic = GameLogicMode::CodMw4Nametags;
};

inline std::vector<GameProfile> getSupportedGames() {
    return {
        {
            "cod_mw4",
            "Call Of Duty - MW4",
            "Nametags ENEMY/ALLY + Corps (visee tete)",
            "body.vam",
            "yolo26n.onnx",
            "yolo26n.onnx",
            "tag.vam",
            "best.onnx",
            "runs/detect/train-2/weights/best.onnx",
            0.30f,
            0.25f,
            40.0,
            GameLogicMode::CodMw4Nametags
        },
        {
            "fortnite",
            "Fortnite",
            "Profil Fortnite (configuration et modeles dedies a venir)",
            "",
            "",
            "",
            "",
            "",
            "",
            0.35f,
            0.30f,
            25.0,
            GameLogicMode::FortnitePending
        }
    };
}

struct FrameSlot {
    cv::Mat data;     // NV12 (height*3/2 x width, CV_8UC1) ou BGR (height x width, CV_8UC3)
    int width = 0;
    int height = 0;
    bool isNv12 = false;
    uint64_t seq = 0;
    std::chrono::steady_clock::time_point stamp{}; // heure de capture
};

constexpr int kModelSize       = 640; // ROI centrale 640x640 (zéro resize)
constexpr int kConfigPanelWidth = 400; // panneau de réglages de droite
constexpr int kTitanIndex      = 0;

// Paramètres calibrés pour détection plein écran 1080p->640 (échelle exacte d'entraînement de best.onnx)
constexpr float kConfBody         = 0.30f;
constexpr float kConfNametag      = 0.30f; // Seuil strict anti faux-positifs (panneaux / textes XP)
constexpr float kConfTagMaintain  = 0.20f; // Seuil d'hystérésis pour maintenir un tag déjà accroché
constexpr float kConfAllyAcquire  = 0.30f;
constexpr float kConfAllyMaintain = 0.20f;
constexpr int kTagHoldMs          = 140; // Persistance visuelle anti-clignotement des tags/boîtes (ms)
constexpr int kTrackHoldMs        = 65;  // Persistance courte pour éviter de tirer vers le sol lors du zoom sniper
constexpr int kAssocMaxDx         = 200;
constexpr int kAssocMaxDy         = 300;
constexpr int kBodyHoldMs         = 600; // corps non revu depuis plus longtemps : retour au décalage fixe
constexpr int kBodyCompleteHoldMs = 180; // persistance courte de la box ennemie complète avant bascule tête (ms)
constexpr double kRatioViseeY     = 0.42;

// Calcul stick C++ -> Titan Two (vectoriel polaire + PD asymétrique : freinage anti-cercles + boost poursuite proche)
constexpr double kTrackRadiusPx     = 320.0; // Demi-largeur de la zone de tracking (carré 640x640)
constexpr double kGainScalePx       = 140.0; // Distance en pixels pour pleine vitesse nominale (réactivité sur strafe)
constexpr double kStopDeadzonePx    = 4.5;   // Arrêt net dès qu'on est à <= 4.5 px du point visé
constexpr double kStartDeadzonePx   = 7.5;   // Hystérésis : ne ré-engage qu'au-delà de 7.5 px (évite le pompage)
constexpr double kSoftRampPx        = 14.0;  // Rampe douce près du centre (accroche rapide sans dépassement)
constexpr double kStickDeadzoneComp = 11.0;  // Seuil manette (franchit la zone morte ~8-10% sans orbite)
constexpr double kNomMaxStick       = 72.0;  // Plafond nominal à gain = 1.0x
constexpr double kHardMaxStick      = 100.0; // Plafond max débloqué jusqu'à 100 % sur cible proche rapide
constexpr double kStickGamma        = 0.90;  // Réponse ferme sur petits/moyens écarts (évite le retard de traînée en strafe)
constexpr double kSmoothStick       = 0.08;  // Lissage minimal (évite d'ajouter du retard de phase dans la boucle)
constexpr double kBrakeSec          = 0.052; // Freinage dérivé PD au rapprochement (~52 ms, calé sur la latence réelle)
constexpr double kChaseLeadSec      = 0.035; // Boost de poursuite sur vitesse écran (secours si calibration absente)
constexpr double kWorldLeadSec      = 0.085; // Anticipation sur vitesse monde réelle de la cible (annule le retard en strafe)
constexpr double kChaseMaxLeadPx    = 55.0;  // Borne de sécurité sur l'avance de poursuite
constexpr float  kConfBodyFallback  = 0.50f; // Seuil sans tag calibré sur train_body_n_hardneg (feux tricolores = 0.00)
constexpr float  kConfBodyHold      = 0.40f; // Hystérésis maintien d'un soldat déjà confirmé sans tag
constexpr float  kConfBodyInstant   = 0.65f; // Acquisition immédiate (1 frame) sur soldat proche très net
constexpr double kTagAimOffsetXPx   = 0.0;   // Décalage horizontal par rapport au centre exact du losange jaune
constexpr double kTagAimOffsetPx    = 22.0;  // Décalage vertical sous la pointe basse du losange (+22 px = tête)
constexpr int    kDefaultRandRadPx   = 16;    // Rayon par défaut de la zone de tir aléatoire (px)
constexpr int    kDefaultRandRectWPx = 32;    // Largeur par défaut de la zone rectangulaire (px)
constexpr int    kDefaultRandRectHPx = 56;    // Hauteur par défaut de la zone rectangulaire (px)
constexpr double kTestTagOriginX     = 110.0; // Centre horizontal du losange jaune dans l'image de test (228x341)
constexpr double kTestTagOriginY     = 130.0; // Pointe basse exacte du losange jaune (identique à refineEnemyTagAnchor)

// Oscillateur fluide et borné dans une ellipse (rx, ry) ou un rectangle (halfW, halfH)
struct SmoothDiskOscillator {
    std::mt19937 rng{std::random_device{}()};
    double curX = 0.0;
    double curY = 0.0;
    double goalX = 0.0;
    double goalY = 0.0;
    double timeLeftSec = 0.0;
    double phase = 0.0;

    void reset() {
        curX = curY = goalX = goalY = 0.0;
        timeLeftSec = 0.0;
    }

    void pickNewGoal(double rxPx, double ryPx) {
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        std::uniform_real_distribution<double> uDur(0.18, 0.42);
        constexpr double kTwoPi = 6.283185307179586;
        const double ang = u01(rng) * kTwoPi;
        const double r = 0.25 + 0.75 * std::sqrt(u01(rng));
        goalX = std::cos(ang) * r * rxPx;
        goalY = std::sin(ang) * r * ryPx;
        timeLeftSec = uDur(rng);
    }

    void pickNewGoalRect(double halfW, double halfH) {
        std::uniform_real_distribution<double> uSigned(-1.0, 1.0);
        std::uniform_real_distribution<double> uDur(0.18, 0.42);
        goalX = uSigned(rng) * halfW;
        goalY = uSigned(rng) * halfH;
        timeLeftSec = uDur(rng);
    }

    void stepEllipse(double dtSec, double rxPx, double ryPx) {
        if (rxPx <= 0.5 || ryPx <= 0.5) {
            reset();
            return;
        }
        dtSec = std::clamp(dtSec, 0.001, 0.1);
        timeLeftSec -= dtSec;
        const double maxR = std::max(rxPx, ryPx);
        const double distToGoal = std::hypot(goalX - curX, goalY - curY);
        if (timeLeftSec <= 0.0 || distToGoal < std::max(1.5, maxR * 0.12)) {
            pickNewGoal(rxPx, ryPx);
        }
        const double alpha = 1.0 - std::exp(-dtSec * 6.5);
        curX += (goalX - curX) * alpha;
        curY += (goalY - curY) * alpha;

        phase += dtSec * 7.5;
        const double microX = std::min(1.6, rxPx * 0.08);
        const double microY = std::min(1.6, ryPx * 0.08);
        curX += std::cos(phase) * microX * dtSec * 4.0;
        curY += std::sin(phase * 1.37) * microY * dtSec * 4.0;

        const double norm = std::hypot(curX / rxPx, curY / ryPx);
        if (norm > 1.0) {
            curX /= norm;
            curY /= norm;
        }
    }

    void stepRect(double dtSec, double halfW, double halfH) {
        if (halfW <= 0.5 || halfH <= 0.5) {
            reset();
            return;
        }
        dtSec = std::clamp(dtSec, 0.001, 0.1);
        timeLeftSec -= dtSec;
        const double maxHalf = std::max(halfW, halfH);
        const double distToGoal = std::hypot(goalX - curX, goalY - curY);
        if (timeLeftSec <= 0.0 || distToGoal < std::max(1.5, maxHalf * 0.12)) {
            pickNewGoalRect(halfW, halfH);
        }
        const double alpha = 1.0 - std::exp(-dtSec * 6.5);
        curX += (goalX - curX) * alpha;
        curY += (goalY - curY) * alpha;

        phase += dtSec * 7.5;
        const double microX = std::min(1.6, halfW * 0.08);
        const double microY = std::min(1.6, halfH * 0.08);
        curX += std::cos(phase) * microX * dtSec * 4.0;
        curY += std::sin(phase * 1.37) * microY * dtSec * 4.0;

        curX = std::clamp(curX, -halfW, halfW);
        curY = std::clamp(curY, -halfH, halfH);
    }

    void stepZone(int mode, double dtSec, double rxPx, double ryPx) {
        if (mode == 3) {
            stepRect(dtSec, rxPx, ryPx);
        } else {
            stepEllipse(dtSec, rxPx, ryPx);
        }
    }

    void step(double dtSec, double radiusPx) {
        stepEllipse(dtSec, radiusPx, radiusPx);
    }
};

// Calcule la géométrie commune de la zone aléatoire selon le mode choisi :
// 0 = Rond centré sur le point d'accroche
// 1 = Ovale vertical (s'étend vers le bas : tête -> cou/torse, ne dépasse pas au-dessus du casque)
// 2 = Zone libre (position X/Y indépendante du point d'accroche initial)
// 3 = Zone rectangulaire (largeur, hauteur et position X/Y configurables)
inline void computeRandomZoneGeom(int mode,
                                  double radiusPx,
                                  double rectWidthPx,
                                  double rectHeightPx,
                                  double anchorOffX,
                                  double anchorOffY,
                                  double freeOffX,
                                  double freeOffY,
                                  double &outCenterDeltaX,
                                  double &outCenterDeltaY,
                                  double &outRx,
                                  double &outRy) {
    const double r = std::clamp(radiusPx, 4.0, 60.0);
    if (mode == 1) {
        outCenterDeltaX = 0.0;
        outCenterDeltaY = r * 0.72;
        outRx = std::max(4.0, r * 0.45);
        outRy = r;
    } else if (mode == 2) {
        outCenterDeltaX = freeOffX - anchorOffX;
        outCenterDeltaY = freeOffY - anchorOffY;
        outRx = r;
        outRy = r;
    } else if (mode == 3) {
        outCenterDeltaX = freeOffX - anchorOffX;
        outCenterDeltaY = freeOffY - anchorOffY;
        outRx = std::clamp(rectWidthPx, 8.0, 160.0) * 0.5;
        outRy = std::clamp(rectHeightPx, 8.0, 200.0) * 0.5;
    } else {
        outCenterDeltaX = 0.0;
        outCenterDeltaY = 0.0;
        outRx = r;
        outRy = r;
    }
}
constexpr double kVelLissage     = 0.30; // Faible retard sur la vitesse de rapprochement (pour freinage PD réactif)
constexpr double kVelMaxPxS      = 1400.0;
constexpr double kVelDeadzone    = 25.0;
constexpr double kTargetJumpPx   = 120.0; // Tolère une glissade proche rapide, reset sur changement de cible

// Test HID manuel (touche T) : rotation à droite pendant 2 s (compatible script GPC input_test)
constexpr double kTestRotateStick      = 50.0;
constexpr int    kTestRotateDurationMs = 2000;

#ifdef _WIN32
inline std::filesystem::path getExecutableDir() {
#ifdef _WIN32
    wchar_t buf[MAX_PATH]{};
    const DWORD len = GetModuleFileNameW(nullptr, buf, MAX_PATH);
    if (len > 0 && len < MAX_PATH) {
        return std::filesystem::path(buf).parent_path();
    }
#endif
    return std::filesystem::current_path();
}

inline std::string resolveModelPath(const char *vamFile,
                                    const char *localOnnx,
                                    const char *relFromRoot,
                                    const char *compiledFallback) {
    const std::filesystem::path exeDir = getExecutableDir();
    const std::array<std::filesystem::path, 6> candidates = {
        exeDir / "models" / vamFile,
        exeDir / vamFile,
        exeDir / "models" / localOnnx,
        exeDir / localOnnx,
        exeDir / ".." / ".." / relFromRoot,
        std::filesystem::u8path(compiledFallback)
    };
    std::error_code ec;
    for (const auto &p : candidates) {
        if (std::filesystem::exists(p, ec)) {
            const auto canon = std::filesystem::weakly_canonical(p, ec);
            return (ec ? p : canon).u8string();
        }
    }
    return compiledFallback;
}

inline void addRectLines(std::vector<D3DLineVertex> &out,
                         const cv::Rect &rc,
                         int imgW,
                         int imgH,
                         float r,
                         float g,
                         float b,
                         float a,
                         double radiusPx = 0.0) {
    if (imgW <= 0 || imgH <= 0 || rc.width <= 0 || rc.height <= 0) return;
    const double rad = std::clamp(radiusPx, 0.0, std::min(double(rc.width), double(rc.height)) * 0.5);
    if (rad <= 0.5) {
        const float x1 = (2.0f * float(rc.x) / float(imgW)) - 1.0f;
        const float x2 = (2.0f * float(rc.x + rc.width) / float(imgW)) - 1.0f;
        const float y1 = 1.0f - (2.0f * float(rc.y) / float(imgH));
        const float y2 = 1.0f - (2.0f * float(rc.y + rc.height) / float(imgH));
        out.push_back({x1, y1, r, g, b, a}); out.push_back({x2, y1, r, g, b, a});
        out.push_back({x2, y1, r, g, b, a}); out.push_back({x2, y2, r, g, b, a});
        out.push_back({x2, y2, r, g, b, a}); out.push_back({x1, y2, r, g, b, a});
        out.push_back({x1, y2, r, g, b, a}); out.push_back({x1, y1, r, g, b, a});
        return;
    }

    auto emitSeg = [&](double ax, double ay, double bx, double by) {
        const float x0 = (2.0f * float(ax) / float(imgW)) - 1.0f;
        const float y0 = 1.0f - (2.0f * float(ay) / float(imgH));
        const float x1 = (2.0f * float(bx) / float(imgW)) - 1.0f;
        const float y1 = 1.0f - (2.0f * float(by) / float(imgH));
        out.push_back({x0, y0, r, g, b, a});
        out.push_back({x1, y1, r, g, b, a});
    };

    const double xL = double(rc.x);
    const double xR = double(rc.x + rc.width);
    const double yT = double(rc.y);
    const double yB = double(rc.y + rc.height);

    // 4 côtés droits
    if (xR - xL > 2.0 * rad + 0.1) {
        emitSeg(xL + rad, yT, xR - rad, yT);
        emitSeg(xR - rad, yB, xL + rad, yB);
    }
    if (yB - yT > 2.0 * rad + 0.1) {
        emitSeg(xR, yT + rad, xR, yB - rad);
        emitSeg(xL, yB - rad, xL, yT + rad);
    }

    // 4 quarts de cercle aux coins
    constexpr double kHalfPi = 1.5707963267948966;
    const int segs = std::clamp(int(rad / 4.0) + 4, 4, 12);
    auto emitArc = [&](double cx, double cy, double aStart) {
        for (int i = 0; i < segs; ++i) {
            const double a0 = aStart + kHalfPi * i / segs;
            const double a1 = aStart + kHalfPi * (i + 1) / segs;
            emitSeg(cx + std::cos(a0) * rad, cy + std::sin(a0) * rad,
                    cx + std::cos(a1) * rad, cy + std::sin(a1) * rad);
        }
    };
    emitArc(xR - rad, yT + rad, -kHalfPi);      // Haut-droite
    emitArc(xR - rad, yB - rad, 0.0);           // Bas-droite
    emitArc(xL + rad, yB - rad, kHalfPi);       // Bas-gauche
    emitArc(xL + rad, yT + rad, 2.0 * kHalfPi); // Haut-gauche
}

inline void addThickRectLines(std::vector<D3DLineVertex> &out,
                              const cv::Rect &rc,
                              int imgW,
                              int imgH,
                              float r,
                              float g,
                              float b,
                              float a,
                              double radiusPx = 0.0) {
    addRectLines(out, rc, imgW, imgH, r, g, b, a, radiusPx);
    if (rc.width > 4 && rc.height > 4) {
        const double outerRad = (radiusPx > 0.5) ? (radiusPx + 1.0) : 0.0;
        addRectLines(out, cv::Rect(rc.x - 1, rc.y - 1, rc.width + 2, rc.height + 2), imgW, imgH, r, g, b, a * 0.9f, outerRad);
    }
}

inline QImage makeBadgeImage(const QString &text, const QColor &bgColor) {
    QFont font("Consolas");
    font.setPixelSize(13);
    font.setBold(true);
    const QFontMetrics fm(font);
    const int padX = 7;
    const int w = std::max(44, fm.horizontalAdvance(text) + padX * 2);
    const int h = 20;

    QImage img(w, h, QImage::Format_ARGB32);
    img.fill(Qt::transparent);
    QPainter p(&img);
    p.setRenderHint(QPainter::Antialiasing, true);
    p.setRenderHint(QPainter::TextAntialiasing, true);
    p.setPen(QPen(QColor(255, 255, 255, 190), 1.0));
    p.setBrush(bgColor);
    p.drawRoundedRect(QRectF(0.5, 0.5, w - 1.0, h - 1.0), 4.0, 4.0);
    p.setFont(font);
    p.setPen(Qt::white);
    p.drawText(QRect(0, 0, w, h), Qt::AlignCenter, text);
    p.end();
    return img;
}

inline void addEllipseLines(std::vector<D3DLineVertex> &out,
                            double cx,
                            double cy,
                            double rxPx,
                            double ryPx,
                            int imgW,
                            int imgH,
                            float r,
                            float g,
                            float b,
                            float a,
                            int segs = 32) {
    if (imgW <= 0 || imgH <= 0) return;
    const int kSegs = std::max(12, segs);
    constexpr double kTwoPi = 6.283185307179586;
    for (int i = 0; i < kSegs; ++i) {
        const double a0 = kTwoPi * i / kSegs;
        const double a1 = kTwoPi * (i + 1) / kSegs;
        const float px0 = float(cx + std::cos(a0) * rxPx);
        const float py0 = float(cy + std::sin(a0) * ryPx);
        const float px1 = float(cx + std::cos(a1) * rxPx);
        const float py1 = float(cy + std::sin(a1) * ryPx);
        const float x0 = (2.0f * px0 / float(imgW)) - 1.0f;
        const float y0 = 1.0f - (2.0f * py0 / float(imgH));
        const float x1 = (2.0f * px1 / float(imgW)) - 1.0f;
        const float y1 = 1.0f - (2.0f * py1 / float(imgH));
        out.push_back({x0, y0, r, g, b, a});
        out.push_back({x1, y1, r, g, b, a});
    }
}

inline void addCircleLines(std::vector<D3DLineVertex> &out,
                           double cx,
                           double cy,
                           double radiusPx,
                           int imgW,
                           int imgH,
                           float r,
                           float g,
                           float b,
                           float a,
                           int segs = 28) {
    addEllipseLines(out, cx, cy, radiusPx, radiusPx, imgW, imgH, r, g, b, a, segs);
}

inline void addPxLine(std::vector<D3DLineVertex> &out,
                      double x0Px, double y0Px,
                      double x1Px, double y1Px,
                      int imgW, int imgH,
                      float r, float g, float b, float a) {
    const float x0 = (2.0f * float(x0Px) / float(imgW)) - 1.0f;
    const float y0 = 1.0f - (2.0f * float(y0Px) / float(imgH));
    const float x1 = (2.0f * float(x1Px) / float(imgW)) - 1.0f;
    const float y1 = 1.0f - (2.0f * float(y1Px) / float(imgH));
    out.push_back({x0, y0, r, g, b, a});
    out.push_back({x1, y1, r, g, b, a});
}

inline void addThickHLine(std::vector<D3DLineVertex> &out,
                          double x0, double x1, double cy, int thickness,
                          int imgW, int imgH,
                          float r, float g, float b, float a) {
    const int half = thickness / 2;
    for (int dy = -half; dy < thickness - half; ++dy) {
        addPxLine(out, x0, cy + dy, x1, cy + dy, imgW, imgH, r, g, b, a);
    }
}

inline void addThickVLine(std::vector<D3DLineVertex> &out,
                          double cx, double y0, double y1, int thickness,
                          int imgW, int imgH,
                          float r, float g, float b, float a) {
    const int half = thickness / 2;
    for (int dx = -half; dx < thickness - half; ++dx) {
        addPxLine(out, cx + dx, y0, cx + dx, y1, imgW, imgH, r, g, b, a);
    }
}

inline void addFilledDot(std::vector<D3DLineVertex> &out,
                         double cx, double cy, double radius,
                         int imgW, int imgH,
                         float r, float g, float b, float a) {
    const int ir = std::max(1, int(std::round(radius)));
    for (int dy = -ir; dy <= ir; ++dy) {
        const double span = std::sqrt(std::max(0.0, double(ir * ir - dy * dy)));
        addPxLine(out, cx - span, cy + dy, cx + span, cy + dy, imgW, imgH, r, g, b, a);
    }
}

inline void addCustomCrosshair(std::vector<D3DLineVertex> &out,
                               const CrosshairConfig &cfg,
                               int imgW,
                               int imgH) {
    if (!cfg.enabled || imgW <= 0 || imgH <= 0) return;
    const double cx = imgW * 0.5;
    const double cy = imgH * 0.5;
    const double sz = std::clamp(cfg.sizePx, 4, 60);
    const int th = std::clamp(cfg.thicknessPx, 1, 8);
    const float r = cfg.color.redF();
    const float g = cfg.color.greenF();
    const float b = cfg.color.blueF();
    const float a = std::max(0.2f, float(cfg.color.alphaF()));

    switch (cfg.style) {
    case 0: // Croix pleine (+)
        addThickHLine(out, cx - sz, cx + sz, cy, th, imgW, imgH, r, g, b, a);
        addThickVLine(out, cx, cy - sz, cy + sz, th, imgW, imgH, r, g, b, a);
        break;
    case 1: { // Croix ouverte
        const double gap = std::max(3.0, sz * 0.35);
        addThickHLine(out, cx - sz, cx - gap, cy, th, imgW, imgH, r, g, b, a);
        addThickHLine(out, cx + gap, cx + sz, cy, th, imgW, imgH, r, g, b, a);
        addThickVLine(out, cx, cy - sz, cy - gap, th, imgW, imgH, r, g, b, a);
        addThickVLine(out, cx, cy + gap, cy + sz, th, imgW, imgH, r, g, b, a);
        break;
    }
    case 2: // Point (•)
        addFilledDot(out, cx, cy, std::max(1.5, sz * 0.22 + th * 0.4), imgW, imgH, r, g, b, a);
        break;
    case 3: // Cercle + point central
        for (int k = 0; k < th; ++k) {
            const double rad = std::max(2.0, sz + (k - th * 0.5));
            addCircleLines(out, cx, cy, rad, imgW, imgH, r, g, b, a);
        }
        addFilledDot(out, cx, cy, std::max(1.0, th * 0.6), imgW, imgH, r, g, b, a);
        break;
    case 4: { // Croix + Cercle
        for (int k = 0; k < th; ++k) {
            const double rad = std::max(2.0, sz + (k - th * 0.5));
            addCircleLines(out, cx, cy, rad, imgW, imgH, r, g, b, a);
        }
        const double armIn = std::max(3.0, sz * 0.45);
        const double armOut = sz + std::max(4.0, sz * 0.35);
        addThickHLine(out, cx - armOut, cx - armIn, cy, th, imgW, imgH, r, g, b, a);
        addThickHLine(out, cx + armIn, cx + armOut, cy, th, imgW, imgH, r, g, b, a);
        addThickVLine(out, cx, cy - armOut, cy - armIn, th, imgW, imgH, r, g, b, a);
        addThickVLine(out, cx, cy + armIn, cy + armOut, th, imgW, imgH, r, g, b, a);
        break;
    }
    default:
        addThickHLine(out, cx - sz, cx + sz, cy, th, imgW, imgH, r, g, b, a);
        addThickVLine(out, cx, cy - sz, cy + sz, th, imgW, imgH, r, g, b, a);
        break;
    }
}
#endif

} // namespace

// Section repliable réutilisable pour structurer le panneau de configuration
// Zone vidéo dédiée au rendu natif Direct3D 11 (120 FPS sans bloquer les widgets Qt6)
class VideoViewport : public QWidget {
public:
    std::function<void(void *, int, int)> onReady;
    std::function<void(int, int)> onResized;
    std::function<void()> onPaint;

    explicit VideoViewport(QWidget *parent = nullptr) : QWidget(parent) {
        setMinimumSize(640, 360);
        setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Expanding);
        setFocusPolicy(Qt::ClickFocus);
#ifdef _WIN32
        setAttribute(Qt::WA_PaintOnScreen, true);
        setAttribute(Qt::WA_NativeWindow, true);
        setAttribute(Qt::WA_NoSystemBackground, true);
        setAttribute(Qt::WA_OpaquePaintEvent, true);
#endif
    }

#ifdef _WIN32
    QPaintEngine *paintEngine() const override { return nullptr; }
#endif

protected:
    void showEvent(QShowEvent *e) override {
        QWidget::showEvent(e);
        if (!started_) {
            started_ = true;
            const qreal dpr = devicePixelRatioF();
            const int w = std::max(1, int(std::round(width() * dpr)));
            const int h = std::max(1, int(std::round(height() * dpr)));
#ifdef _WIN32
            if (onReady) onReady(reinterpret_cast<void *>(winId()), w, h);
#else
            if (onReady) onReady(nullptr, w, h);
#endif
        }
    }

    void resizeEvent(QResizeEvent *e) override {
        QWidget::resizeEvent(e);
        const qreal dpr = devicePixelRatioF();
        const int w = std::max(1, int(std::round(width() * dpr)));
        const int h = std::max(1, int(std::round(height() * dpr)));
        if (onResized) onResized(w, h);
    }

    void paintEvent(QPaintEvent *) override {
        if (onPaint) onPaint();
    }

private:
    bool started_ = false;
};

// Widget de prévisualisation pour régler visuellement le point d'accroche (X, Y) sur une image de test
class AimTestPreviewWidget : public QWidget {
public:
    std::function<void(int, int)> onOffsetPicked;
    std::function<void(int, int)> onOffsetCommitted;
    std::function<void(int, int)> onRandomPosPicked;
    std::function<void(int, int)> onRandomPosCommitted;
    std::function<void(int, int)> onRandomRectResized;
    std::function<void(int, int)> onRandomRectCommitted;

    explicit AimTestPreviewWidget(QWidget *parent = nullptr) : QWidget(parent) {
        setMinimumSize(640, 360);
        setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Expanding);
        setMouseTracking(true);
        setCursor(Qt::CrossCursor);
        loadEmbeddedImage();

        animTimer_ = new QTimer(this);
        animTimer_->setInterval(33); // ~30 FPS pour visualiser l'oscillation fluide en temps réel
        QObject::connect(animTimer_, &QTimer::timeout, this, [this]() {
            if (!isVisible() || !randomEnabled_) return;
            double cdx = 0.0, cdy = 0.0, rx = 0.0, ry = 0.0;
            computeRandomZoneGeom(randomMode_,
                                  double(randomRadiusPx_),
                                  double(randomRectWidthPx_),
                                  double(randomRectHeightPx_),
                                  double(offsetX_), double(offsetY_),
                                  double(randOffsetX_), double(randOffsetY_),
                                  cdx, cdy, rx, ry);
            osc_.stepZone(randomMode_, 0.033, rx, ry);
            update();
        });
    }

    void setRandomFocus(bool focus) {
        if (randomFocus_ == focus) return;
        randomFocus_ = focus;
        update();
    }

    void setOffset(int xPx, int yPx) {
        if (offsetX_ == xPx && offsetY_ == yPx) return;
        offsetX_ = xPx;
        offsetY_ = yPx;
        update();
    }

    void setRandomZone(bool enabled, int mode, int radiusPx, int rectWidthPx, int rectHeightPx, int freeX, int freeY) {
        randomEnabled_ = enabled;
        randomMode_ = std::clamp(mode, 0, 3);
        randomRadiusPx_ = std::clamp(radiusPx, 4, 60);
        randomRectWidthPx_ = std::clamp(rectWidthPx, 8, 160);
        randomRectHeightPx_ = std::clamp(rectHeightPx, 8, 200);
        randOffsetX_ = std::clamp(freeX, -100, 100);
        randOffsetY_ = std::clamp(freeY, -50, 150);
        if (!randomEnabled_) {
            osc_.reset();
            if (animTimer_) animTimer_->stop();
        } else if (isVisible() && animTimer_ && !animTimer_->isActive()) {
            animTimer_->start();
        }
        update();
    }

protected:
    void showEvent(QShowEvent *e) override {
        QWidget::showEvent(e);
        if (randomEnabled_ && animTimer_ && !animTimer_->isActive()) {
            animTimer_->start();
        }
    }

    void hideEvent(QHideEvent *e) override {
        QWidget::hideEvent(e);
        if (animTimer_ && animTimer_->isActive()) {
            animTimer_->stop();
        }
    }

    void paintEvent(QPaintEvent *) override {
        QPainter p(this);
        p.setRenderHint(QPainter::Antialiasing, true);
        p.setRenderHint(QPainter::SmoothPixmapTransform, true);
        p.fillRect(rect(), QColor(11, 14, 20));

        // Bandeau d'information en haut
        const QRect topBar(0, 0, width(), 38);
        p.fillRect(topBar, QColor(20, 25, 35, 240));
        p.setPen(QColor(42, 49, 64));
        p.drawLine(0, topBar.bottom(), width(), topBar.bottom());

        QFont hdrFont("Segoe UI");
        hdrFont.setPixelSize(13);
        hdrFont.setBold(true);
        p.setFont(hdrFont);
        p.setPen(QColor(240, 246, 252));
        const QString xStr = QString("%1%2 px").arg(offsetX_ >= 0 ? "+" : "").arg(offsetX_);
        const QString yStr = QString("%1%2 px").arg(offsetY_ >= 0 ? "+" : "").arg(offsetY_);
        const QString randStr = !randomEnabled_
                                    ? QString("    |    Tir aleatoire : OFF")
                                    : (randomMode_ == 3
                                           ? QString("    |    Tir aleatoire : Rectangle (%1x%2 px)")
                                                 .arg(randomRectWidthPx_)
                                                 .arg(randomRectHeightPx_)
                                           : QString("    |    Tir aleatoire : %1 (R=%2 px)")
                                                 .arg(randomMode_ == 1 ? "Ovale" : (randomMode_ == 2 ? "Libre" : "Rond"))
                                                 .arg(randomRadiusPx_));
        const QString modeHdr = (randomFocus_ && randomEnabled_ && (randomMode_ == 2 || randomMode_ == 3))
                                    ? "MODE POSITIONNEMENT ZONE — Call Of Duty - MW4"
                                    : "MODE TEST ACCROCHE — Call Of Duty - MW4";
        p.drawText(topBar.adjusted(14, 0, -14, 0),
                   Qt::AlignVCenter | Qt::AlignLeft,
                   QString("%1    |    X : %2    Y : %3%4").arg(modeHdr, xStr, yStr, randStr));

        if (img_.isNull()) {
            p.setPen(QColor(248, 113, 113));
            p.drawText(rect(), Qt::AlignCenter, "Image de test indisponible");
            return;
        }

        const QRectF imgRect = computeImageRect();
        lastImgRect_ = imgRect;

        // Cadre autour de l'image de test
        p.setPen(QPen(QColor(56, 66, 86), 2.0));
        p.drawRect(imgRect.adjusted(-1.0, -1.0, 1.0, 1.0));
        p.drawImage(imgRect, img_);

        const ZoneScreenGeom g = computeZoneScreenGeom(imgRect);
        const double scale = g.scale;

        // Repère du tag + losange jaune (le bas y=132 correspond exactement au bas de la boîte ENEMY en jeu)
        const QRectF tagBox(
            imgRect.left() + 72.0 * scale,
            imgRect.top() + 94.0 * scale,
            67.0 * scale,
            38.0 * scale);
        QPen tagPen(QColor(250, 204, 21, 180), 1.5, Qt::DashLine);
        p.setPen(tagPen);
        p.setBrush(Qt::NoBrush);
        p.drawRect(tagBox);

        const QPointF originPt(
            imgRect.left() + kTestTagOriginX * scale,
            imgRect.top() + kTestTagOriginY * scale);
        const QPointF anchorPt = g.anchorPt;

        // Ligne pointillée reliant l'origine du tag au point d'accroche
        QPen linkPen(QColor(255, 255, 255, 160), 1.4, Qt::DashLine);
        p.setPen(linkPen);
        p.drawLine(originPt, anchorPt);

        // Petit point jaune discret sur l'origine (0, 0)
        p.setPen(Qt::NoPen);
        p.setBrush(QColor(250, 204, 21, 220));
        p.drawEllipse(originPt, 3.0, 3.0);

        // Si le mode tir aléatoire est activé : affiche la zone (rond / ovale / libre / rectangle) + point oscillant
        if (randomEnabled_) {
            const QPointF zoneCenter = g.zoneCenter;
            const double zoneRx = g.zoneRx;
            const double zoneRy = g.zoneRy;

            if (randomMode_ == 2 || randomMode_ == 3) {
                QPen zoneLinkPen(QColor(249, 115, 22, 190), 1.4, Qt::DotLine);
                p.setPen(zoneLinkPen);
                p.drawLine(anchorPt, zoneCenter);
            }

            p.setPen(QPen(QColor(239, 68, 68, 225), 2.0));
            p.setBrush(QColor(239, 68, 68, 55));
            if (randomMode_ == 3) {
                p.drawRect(g.zoneRect);
                // Poignées discrètes aux 4 coins pour indiquer le redimensionnement direct
                p.setPen(QPen(QColor(239, 68, 68, 240), 1.2));
                p.setBrush(QColor(255, 255, 255, 235));
                const double hs = 3.5;
                const QPointF corners[4] = {
                    g.zoneRect.topLeft(), g.zoneRect.topRight(),
                    g.zoneRect.bottomLeft(), g.zoneRect.bottomRight()
                };
                for (const QPointF &c : corners) {
                    p.drawRect(QRectF(c.x() - hs, c.y() - hs, hs * 2.0, hs * 2.0));
                }
            } else {
                p.drawEllipse(zoneCenter, zoneRx, zoneRy);
            }

            // Point d'accroche initial (vert/blanc) pour bien le distinguer de la zone aléatoire
            p.setPen(QPen(QColor(255, 255, 255, 220), 1.5));
            p.setBrush(QColor(34, 197, 94, 230));
            p.drawEllipse(anchorPt, 4.5, 4.5);

            // Rond plein rouge en mouvement fluide dans la zone aléatoire
            const QPointF oscPt(
                zoneCenter.x() + osc_.curX * scale,
                zoneCenter.y() + osc_.curY * scale);
            const double dotRadius = std::clamp(scale * 4.5, 5.5, 11.0);
            p.setPen(QPen(QColor(255, 255, 255, 235), 1.8));
            p.setBrush(QColor(239, 30, 30, 245));
            p.drawEllipse(oscPt, dotRadius, dotRadius);
        } else {
            // Rond plein rouge fixe indiquant la position d'accroche du tracking
            const double dotRadius = std::clamp(scale * 5.5, 7.0, 14.0);
            p.setPen(QPen(QColor(255, 255, 255, 235), 2.0));
            p.setBrush(QColor(239, 30, 30, 245));
            p.drawEllipse(anchorPt, dotRadius, dotRadius);
        }

        // Indication en bas
        QFont hintFont("Segoe UI");
        hintFont.setPixelSize(11);
        p.setFont(hintFont);
        p.setPen(QColor(154, 164, 178));
        QString hint = "Ajustez X / Y et le tir aleatoire a droite ou cliquez / glissez directement sur l'image";
        if (randomEnabled_ && randomMode_ == 3) {
            hint = randomFocus_
                       ? "Clic gauche : poser ou glisser le rectangle   |   Coins/bords : redimensionner   |   Point vert : accroche"
                       : "Glisser le rectangle (ou clic droit) : deplacer   |   Coins/bords : redimensionner   |   Clic gauche hors zone : accroche";
        } else if (randomEnabled_ && randomMode_ == 2) {
            hint = randomFocus_
                       ? "Clic gauche : poser ou glisser la zone rouge   |   Point vert : deplacer l'accroche"
                       : "Glisser la zone rouge (ou clic droit) : deplacer   |   Clic gauche hors zone : accroche (vert)";
        }
        p.drawText(QRect(12, height() - 30, width() - 24, 24), Qt::AlignCenter, hint);
    }

    void mousePressEvent(QMouseEvent *e) override {
        if (img_.isNull() || lastImgRect_.width() <= 1.0) {
            QWidget::mousePressEvent(e);
            return;
        }
        const QPointF pos = e->position();
        const bool freeOrRect = randomEnabled_ && (randomMode_ == 2 || randomMode_ == 3);
        if (e->button() == Qt::RightButton && freeOrRect) {
            dragKind_ = DragKind::RandomMove;
            grabDeltaX_ = 0.0;
            grabDeltaY_ = 0.0;
            applyDrag(pos);
        } else if (e->button() == Qt::LeftButton) {
            const DragKind hit = hitTest(pos);
            if (hit != DragKind::None) {
                dragKind_ = hit;
                if (hit == DragKind::RandomMove) {
                    const QPointF rel = toTagRel(pos);
                    grabDeltaX_ = randOffsetX_ - rel.x();
                    grabDeltaY_ = randOffsetY_ - rel.y();
                } else if (isResizeDrag(hit)) {
                    resizeInitLeft_   = randOffsetX_ - randomRectWidthPx_ * 0.5;
                    resizeInitRight_  = randOffsetX_ + randomRectWidthPx_ * 0.5;
                    resizeInitTop_    = randOffsetY_ - randomRectHeightPx_ * 0.5;
                    resizeInitBottom_ = randOffsetY_ + randomRectHeightPx_ * 0.5;
                }
                applyDrag(pos);
            } else if (freeOrRect && randomFocus_) {
                // Ouvert depuis "Tir aléatoire" : un clic gauche ailleurs pose directement la zone à cet endroit
                dragKind_ = DragKind::RandomMove;
                grabDeltaX_ = 0.0;
                grabDeltaY_ = 0.0;
                applyDrag(pos);
            } else {
                dragKind_ = DragKind::Anchor;
                applyDrag(pos);
            }
        }
        QWidget::mousePressEvent(e);
    }

    void mouseMoveEvent(QMouseEvent *e) override {
        if (dragKind_ != DragKind::None) {
            applyDrag(e->position());
        } else {
            updateHoverCursor(e->position());
        }
        QWidget::mouseMoveEvent(e);
    }

    void mouseReleaseEvent(QMouseEvent *e) override {
        if (dragKind_ != DragKind::None && (e->button() == Qt::LeftButton || e->button() == Qt::RightButton)) {
            const DragKind finished = dragKind_;
            dragKind_ = DragKind::None;
            if (finished == DragKind::Anchor) {
                if (onOffsetCommitted) onOffsetCommitted(offsetX_, offsetY_);
            } else if (finished == DragKind::RandomMove) {
                if (onRandomPosCommitted) onRandomPosCommitted(randOffsetX_, randOffsetY_);
            } else if (isResizeDrag(finished)) {
                if (onRandomPosCommitted) onRandomPosCommitted(randOffsetX_, randOffsetY_);
                if (onRandomRectCommitted) onRandomRectCommitted(randomRectWidthPx_, randomRectHeightPx_);
            }
            updateHoverCursor(e->position());
        }
        QWidget::mouseReleaseEvent(e);
    }

private:
    enum class DragKind {
        None,
        Anchor,
        RandomMove,
        RectResizeLeft,
        RectResizeRight,
        RectResizeTop,
        RectResizeBottom,
        RectResizeTopLeft,
        RectResizeTopRight,
        RectResizeBottomLeft,
        RectResizeBottomRight
    };

    struct ZoneScreenGeom {
        double scale = 1.0;
        QPointF anchorPt;
        QPointF zoneCenter;
        double zoneRx = 0.0;
        double zoneRy = 0.0;
        QRectF zoneRect;
    };

    static bool isResizeDrag(DragKind k) {
        return k == DragKind::RectResizeLeft || k == DragKind::RectResizeRight ||
               k == DragKind::RectResizeTop || k == DragKind::RectResizeBottom ||
               k == DragKind::RectResizeTopLeft || k == DragKind::RectResizeTopRight ||
               k == DragKind::RectResizeBottomLeft || k == DragKind::RectResizeBottomRight;
    }

    ZoneScreenGeom computeZoneScreenGeom(const QRectF &imgRect) const {
        ZoneScreenGeom g;
        if (img_.isNull() || imgRect.width() <= 1.0) return g;
        g.scale = imgRect.width() / double(img_.width());
        g.anchorPt = QPointF(
            imgRect.left() + (kTestTagOriginX + offsetX_) * g.scale,
            imgRect.top() + (kTestTagOriginY + offsetY_) * g.scale);
        double cdx = 0.0, cdy = 0.0, rx = 0.0, ry = 0.0;
        computeRandomZoneGeom(randomMode_,
                              double(randomRadiusPx_),
                              double(randomRectWidthPx_),
                              double(randomRectHeightPx_),
                              double(offsetX_), double(offsetY_),
                              double(randOffsetX_), double(randOffsetY_),
                              cdx, cdy, rx, ry);
        g.zoneCenter = QPointF(g.anchorPt.x() + cdx * g.scale, g.anchorPt.y() + cdy * g.scale);
        g.zoneRx = std::max(5.0, rx * g.scale);
        g.zoneRy = std::max(5.0, ry * g.scale);
        g.zoneRect = QRectF(g.zoneCenter.x() - g.zoneRx, g.zoneCenter.y() - g.zoneRy,
                            g.zoneRx * 2.0, g.zoneRy * 2.0);
        return g;
    }

    QPointF toTagRel(const QPointF &pos) const {
        const double scale = lastImgRect_.width() / double(img_.width());
        const double imgX = (pos.x() - lastImgRect_.left()) / scale;
        const double imgY = (pos.y() - lastImgRect_.top()) / scale;
        return QPointF(imgX - kTestTagOriginX, imgY - kTestTagOriginY);
    }

    DragKind hitTest(const QPointF &pos) const {
        if (img_.isNull() || lastImgRect_.width() <= 1.0 || !randomEnabled_) return DragKind::None;
        const ZoneScreenGeom g = computeZoneScreenGeom(lastImgRect_);

        // 1) Bords / coins du rectangle (prioritaires pour pouvoir redimensionner même un petit rectangle)
        if (randomMode_ == 3) {
            constexpr double kEdge = 8.0;
            if (g.zoneRect.adjusted(-kEdge, -kEdge, kEdge, kEdge).contains(pos)) {
                const bool nearL = std::abs(pos.x() - g.zoneRect.left()) <= kEdge;
                const bool nearR = std::abs(pos.x() - g.zoneRect.right()) <= kEdge;
                const bool nearT = std::abs(pos.y() - g.zoneRect.top()) <= kEdge;
                const bool nearB = std::abs(pos.y() - g.zoneRect.bottom()) <= kEdge;
                if (nearL && nearT) return DragKind::RectResizeTopLeft;
                if (nearR && nearT) return DragKind::RectResizeTopRight;
                if (nearL && nearB) return DragKind::RectResizeBottomLeft;
                if (nearR && nearB) return DragKind::RectResizeBottomRight;
                if (nearL) return DragKind::RectResizeLeft;
                if (nearR) return DragKind::RectResizeRight;
                if (nearT) return DragKind::RectResizeTop;
                if (nearB) return DragKind::RectResizeBottom;
                if (g.zoneRect.contains(pos)) return DragKind::RandomMove;
            }
        } else if (randomMode_ == 2) {
            const double dx = (pos.x() - g.zoneCenter.x()) / std::max(1.0, g.zoneRx);
            const double dy = (pos.y() - g.zoneCenter.y()) / std::max(1.0, g.zoneRy);
            if (dx * dx + dy * dy <= 1.0) return DragKind::RandomMove;
        }

        // 2) Point d'accroche vert (si cliqué directement dessus)
        if (std::hypot(pos.x() - g.anchorPt.x(), pos.y() - g.anchorPt.y()) <= 10.0) {
            return DragKind::Anchor;
        }
        return DragKind::None;
    }

    void updateHoverCursor(const QPointF &pos) {
        const DragKind h = hitTest(pos);
        switch (h) {
        case DragKind::RandomMove:
            setCursor(Qt::SizeAllCursor);
            break;
        case DragKind::RectResizeLeft:
        case DragKind::RectResizeRight:
            setCursor(Qt::SizeHorCursor);
            break;
        case DragKind::RectResizeTop:
        case DragKind::RectResizeBottom:
            setCursor(Qt::SizeVerCursor);
            break;
        case DragKind::RectResizeTopLeft:
        case DragKind::RectResizeBottomRight:
            setCursor(Qt::SizeFDiagCursor);
            break;
        case DragKind::RectResizeTopRight:
        case DragKind::RectResizeBottomLeft:
            setCursor(Qt::SizeBDiagCursor);
            break;
        case DragKind::Anchor:
            setCursor(Qt::PointingHandCursor);
            break;
        default:
            setCursor(Qt::CrossCursor);
            break;
        }
    }

    void applyDrag(const QPointF &pos) {
        if (img_.isNull() || lastImgRect_.width() <= 1.0) return;
        const QPointF rel = toTagRel(pos);

        if (dragKind_ == DragKind::Anchor) {
            const int newX = std::clamp(int(std::round(rel.x())), -100, 100);
            const int newY = std::clamp(int(std::round(rel.y())), -50, 150);
            offsetX_ = newX;
            offsetY_ = newY;
            update();
            if (onOffsetPicked) onOffsetPicked(newX, newY);
            return;
        }

        if (dragKind_ == DragKind::RandomMove) {
            const int newX = std::clamp(int(std::round(rel.x() + grabDeltaX_)), -100, 100);
            const int newY = std::clamp(int(std::round(rel.y() + grabDeltaY_)), -50, 150);
            randOffsetX_ = newX;
            randOffsetY_ = newY;
            update();
            if (onRandomPosPicked) onRandomPosPicked(newX, newY);
            return;
        }

        if (isResizeDrag(dragKind_)) {
            double left = resizeInitLeft_;
            double right = resizeInitRight_;
            double top = resizeInitTop_;
            double bottom = resizeInitBottom_;

            if (dragKind_ == DragKind::RectResizeLeft ||
                dragKind_ == DragKind::RectResizeTopLeft ||
                dragKind_ == DragKind::RectResizeBottomLeft) {
                left = std::clamp(rel.x(), right - 160.0, right - 8.0);
            }
            if (dragKind_ == DragKind::RectResizeRight ||
                dragKind_ == DragKind::RectResizeTopRight ||
                dragKind_ == DragKind::RectResizeBottomRight) {
                right = std::clamp(rel.x(), left + 8.0, left + 160.0);
            }
            if (dragKind_ == DragKind::RectResizeTop ||
                dragKind_ == DragKind::RectResizeTopLeft ||
                dragKind_ == DragKind::RectResizeTopRight) {
                top = std::clamp(rel.y(), bottom - 200.0, bottom - 8.0);
            }
            if (dragKind_ == DragKind::RectResizeBottom ||
                dragKind_ == DragKind::RectResizeBottomLeft ||
                dragKind_ == DragKind::RectResizeBottomRight) {
                bottom = std::clamp(rel.y(), top + 8.0, top + 200.0);
            }

            const int newW = std::clamp(int(std::round(right - left)), 8, 160);
            const int newH = std::clamp(int(std::round(bottom - top)), 8, 200);
            const int newCX = std::clamp(int(std::round((left + right) * 0.5)), -100, 100);
            const int newCY = std::clamp(int(std::round((top + bottom) * 0.5)), -50, 150);
            randOffsetX_ = newCX;
            randOffsetY_ = newCY;
            randomRectWidthPx_ = newW;
            randomRectHeightPx_ = newH;
            update();
            if (onRandomPosPicked) onRandomPosPicked(newCX, newCY);
            if (onRandomRectResized) onRandomRectResized(newW, newH);
        }
    }

    void loadEmbeddedImage() {
        cv::Mat raw(1, static_cast<int>(assets::kCodMw4TestJpgSize), CV_8UC1,
                    const_cast<uint8_t *>(assets::kCodMw4TestJpg));
        cv::Mat bgr = cv::imdecode(raw, cv::IMREAD_COLOR);
        if (bgr.empty()) return;
        cv::Mat rgb;
        cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
        img_ = QImage(rgb.data, rgb.cols, rgb.rows, static_cast<int>(rgb.step), QImage::Format_RGB888).copy();
    }

    QRectF computeImageRect() const {
        const double topPad = 52.0;
        const double botPad = 38.0;
        const double sidePad = 24.0;
        const double availW = std::max(100.0, double(width()) - sidePad * 2.0);
        const double availH = std::max(100.0, double(height()) - topPad - botPad);
        const double scale = std::min(availW / double(img_.width()), availH / double(img_.height()));
        const double drawW = img_.width() * scale;
        const double drawH = img_.height() * scale;
        const double x = (width() - drawW) * 0.5;
        const double y = topPad + (availH - drawH) * 0.5;
        return QRectF(x, y, drawW, drawH);
    }

    QImage img_;
    QRectF lastImgRect_;
    int offsetX_ = 0;
    int offsetY_ = 22;
    bool randomEnabled_ = false;
    bool randomFocus_ = false;
    int randomMode_ = 0;
    int randomRadiusPx_ = kDefaultRandRadPx;
    int randomRectWidthPx_ = kDefaultRandRectWPx;
    int randomRectHeightPx_ = kDefaultRandRectHPx;
    int randOffsetX_ = 0;
    int randOffsetY_ = 42;
    SmoothDiskOscillator osc_;
    QTimer *animTimer_ = nullptr;
    DragKind dragKind_ = DragKind::None;
    double grabDeltaX_ = 0.0;
    double grabDeltaY_ = 0.0;
    double resizeInitLeft_ = 0.0;
    double resizeInitRight_ = 0.0;
    double resizeInitTop_ = 0.0;
    double resizeInitBottom_ = 0.0;
};

#ifdef _WIN32
// Barre de titre Windows aux couleurs de l'application (Windows 11 ; sans effet sur les versions antérieures)
static void applyDarkTitleBar(QWidget *window) {
    const HWND hwnd = reinterpret_cast<HWND>(window->winId());
    const BOOL dark = TRUE;                           // boutons clairs sur fond sombre
    const COLORREF background = RGB(0x0f, 0x12, 0x18); // fond de l'application (#0f1218)
    const COLORREF text = RGB(0xe6, 0xed, 0xf3);
    DwmSetWindowAttribute(hwnd, 20 /* USE_IMMERSIVE_DARK_MODE */, &dark, sizeof(dark));
    DwmSetWindowAttribute(hwnd, 35 /* CAPTION_COLOR */, &background, sizeof(background));
    DwmSetWindowAttribute(hwnd, 36 /* TEXT_COLOR */, &text, sizeof(text));
    DwmSetWindowAttribute(hwnd, 34 /* BORDER_COLOR */, &background, sizeof(background));
}
#endif

class Fenetre : public QWidget {
public:
    enum class Demarrage { EnCours, Pret, Echec };

    // Suivi du chargement initial des modèles, lu par le splash screen
    Demarrage demarrage() const { return demarrage_.load(); }
    QString etatDemarrage() {
        std::lock_guard<std::mutex> verrou(mutex_);
        return statusRecu_;
    }

    Fenetre(int camIndex, int titanIndex, int gpuIndex)
        : camIndex_(camIndex), titanIndex_(titanIndex), gpuIndex_(gpuIndex) {
        setWindowTitle("VectorAim");
        resize(1480, 860);
        setObjectName("root");
        setAttribute(Qt::WA_StyledBackground, true);

        // 1) Zone gauche : Pile entre Viewport Elgato (direct D3D11) et Image de test d'accroche
        viewport_ = new VideoViewport(this);
        viewport_->onReady = [this](void *nativeHwnd, int w, int h) {
#ifdef _WIN32
            if (!renderStarted_) {
                renderStarted_ = true;
                hwnd_ = reinterpret_cast<HWND>(nativeHwnd);
                pendingW_ = w;
                pendingH_ = h;
                refreshHudTexture();
                renderThread_ = std::thread([this] { renderLoop(); });
            }
#else
            (void)nativeHwnd; (void)w; (void)h;
#endif
        };
        viewport_->onResized = [this](int w, int h) {
            pendingW_ = w;
            pendingH_ = h;
            resizeDirty_ = true;
            dispCv_.notify_one();
        };
        viewport_->onPaint = [this]() {
            dispCv_.notify_one();
        };

        // 2) Panel de configuration (droite, largeur fixe non redimensionnable, scroll vertical uniquement)
        games_ = getSupportedGames();
        loadSettings();
        defaultAim_ = liveAim(); // réglages généraux, utilisés sans arme ou pour une arme jamais réglée

        aimPreview_ = new AimTestPreviewWidget(this);
        aimPreview_->setOffset(int(std::round(tagOffsetXPx_.load())), int(std::round(tagOffsetYPx_.load())));
        aimPreview_->setRandomZone(randomAimEnabled_.load(),
                                   randomAimMode_.load(),
                                   randomAimRadiusPx_.load(),
                                   randomRectWidthPx_.load(),
                                   randomRectHeightPx_.load(),
                                   int(std::round(randomOffsetXPx_.load())),
                                   int(std::round(randomOffsetYPx_.load())));
        aimPreview_->onOffsetPicked = [this](int xPx, int yPx) {
            setTagOffsets(xPx, yPx, false);
        };
        aimPreview_->onOffsetCommitted = [this](int xPx, int yPx) {
            setTagOffsets(xPx, yPx, true);
        };
        aimPreview_->onRandomPosPicked = [this](int xPx, int yPx) {
            setRandomZoneOffsets(xPx, yPx, false);
        };
        aimPreview_->onRandomPosCommitted = [this](int xPx, int yPx) {
            setRandomZoneOffsets(xPx, yPx, true);
        };
        aimPreview_->onRandomRectResized = [this](int wPx, int hPx) {
            setRandomRectSize(wPx, hPx, false);
        };
        aimPreview_->onRandomRectCommitted = [this](int wPx, int hPx) {
            setRandomRectSize(wPx, hPx, true);
        };

        leftStack_ = new QStackedWidget(this);
        leftStack_->setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Expanding);
        leftStack_->addWidget(viewport_);   // index 0 : flux jeu Elgato D3D11
        leftStack_->addWidget(aimPreview_); // index 1 : image de test d'accroche
        leftStack_->setCurrentIndex(0);

        configPanel_ = new QFrame(this);
        configPanel_->setObjectName("configPanel");
        configPanel_->setFixedWidth(kConfigPanelWidth);
        auto *cfgRootLayout = new QVBoxLayout(configPanel_);
        cfgRootLayout->setContentsMargins(12, 12, 12, 10);
        cfgRootLayout->setSpacing(10);

        auto *titleLbl = new QLabel("VectorAim", configPanel_);
        titleLbl->setObjectName("appTitle");
        cfgRootLayout->addWidget(titleLbl);

        // Bloc fixe en haut : Statut matériel + Sélection Carte d'acquisition + Sélection Jeu
        // Voyants d'état sur une ligne, à côté du titre
        auto *statusRow = new QHBoxLayout();
        t2StatusLbl_ = new QLabel("● Titan Two", configPanel_);
        t2StatusLbl_->setObjectName("statusDot");
        capStatusLbl_ = new QLabel("● Capture", configPanel_);
        capStatusLbl_->setObjectName("statusDot");
        statusRow->addWidget(t2StatusLbl_);
        statusRow->addSpacing(10);
        statusRow->addWidget(capStatusLbl_);
        statusRow->addStretch(1);
        cfgRootLayout->addLayout(statusRow);
        auto *favRow = new QHBoxLayout();
        favRow->setSpacing(6);
        saveFavBtn_ = new QPushButton("★ Sauver", configPanel_);
        saveFavBtn_->setFocusPolicy(Qt::NoFocus);
        saveFavBtn_->setCursor(Qt::PointingHandCursor);
        saveFavBtn_->setToolTip("Les réglages sont super ? Gardez-les (Ctrl+S).");
        QObject::connect(saveFavBtn_, &QPushButton::clicked, this, [this]() { saveFavorite(); });
        favRow->addWidget(saveFavBtn_, 1);
        loadFavBtn_ = new QPushButton("↺ Charger", configPanel_);
        loadFavBtn_->setFocusPolicy(Qt::NoFocus);
        loadFavBtn_->setCursor(Qt::PointingHandCursor);
        QObject::connect(loadFavBtn_, &QPushButton::clicked, this, [this]() { loadFavorite(); });
        favRow->addWidget(loadFavBtn_, 1);
        cfgRootLayout->addLayout(favRow);

        // Réglages généraux, affichés dans l'onglet Système (ou sur la page du jeu sans onglets)
        auto *systemBox = new QWidget(configPanel_);
        auto *systemLay = new QVBoxLayout(systemBox);
        systemLay->setContentsMargins(0, 0, 0, 0);
        systemLay->setSpacing(10);
        auto *topCardLay = ui::card("Source", systemLay);
        QWidget *topCard = topCardLay->parentWidget();

        // Juste en dessous du statut capture : liste directe des cartes d'acquisition compatibles (Elgato)
        auto *acqHdr = new QHBoxLayout();
        acqHdr->setContentsMargins(0, 4, 0, 0);
        auto *acqLbl = new QLabel("Carte d'acquisition", topCard);
        acqLbl->setObjectName("muted");
        auto *refreshAcqBtn = new QPushButton("Rafraichir", topCard);
        refreshAcqBtn->setObjectName("clearBtn");
        refreshAcqBtn->setFocusPolicy(Qt::NoFocus);
        acqHdr->addWidget(acqLbl);
        acqHdr->addStretch(1);
        acqHdr->addWidget(refreshAcqBtn);
        topCardLay->addLayout(acqHdr);

        captureCombo_ = new QComboBox(topCard);
        captureCombo_->setFocusPolicy(Qt::NoFocus);
        topCardLay->addWidget(captureCombo_);

        QObject::connect(refreshAcqBtn, &QPushButton::clicked, this, [this]() {
            refreshCompatibleCaptureDevices(true);
        });
        QObject::connect(captureCombo_, qOverload<int>(&QComboBox::currentIndexChanged), this, [this](int idx) {
            if (!captureCombo_ || idx < 0) return;
            const int mfIdx = captureCombo_->itemData(idx).toInt();
            if (mfIdx < 0) return;
            if (mfIdx != camIndex_.load()) {
                camIndex_.store(mfIdx);
                camRestartRequested_.store(true);
                logMessage(QString("[Acquisition] Bascule sur : %1").arg(captureCombo_->itemText(idx)));
            }
        });

        // Juste en dessous de la carte d'acquisition : liste directe des jeux
        auto *gameLbl = new QLabel("Jeu", topCard);
        gameLbl->setObjectName("muted");
        topCardLay->addWidget(gameLbl);

        gameCombo_ = new QComboBox(topCard);
        gameCombo_->setFocusPolicy(Qt::NoFocus);
        for (const auto &g : games_) {
            gameCombo_->addItem(g.displayName, g.id);
        }
        const int initGameIdx = std::clamp(activeGameIdx_.load(), 0, std::max(0, static_cast<int>(games_.size()) - 1));
        gameCombo_->setCurrentIndex(initGameIdx);
        topCardLay->addWidget(gameCombo_);

        // Couleur de thème propre à chaque jeu
        auto *themeCardLay = ui::card("Thème", systemLay);
        auto *themeLbl = new QLabel("Couleur du thème (pour ce jeu)", topCard);
        themeLbl->setObjectName("muted");
        themeCardLay->addWidget(themeLbl);
        auto *themeRow = new QHBoxLayout();
        themeRow->setSpacing(6);
        for (const char *hex : {"#38bdf8", "#a855f7", "#22c55e", "#f59e0b", "#ef4444", "#ec4899"}) {
            auto *sw = new QPushButton(topCard);
            sw->setFixedSize(22, 22);
            sw->setFocusPolicy(Qt::NoFocus);
            sw->setCursor(Qt::PointingHandCursor);
            sw->setStyleSheet(QString("QPushButton { background-color: %1; border: 2px solid #1a2130; border-radius: 11px; padding: 0; }"
                                      "QPushButton:hover { border: 2px solid #ffffff; }").arg(hex));
            QObject::connect(sw, &QPushButton::clicked, this, [this, hex]() { setThemeColor(QColor(hex)); });
            themeRow->addWidget(sw);
        }
        themeRow->addStretch(1);
        auto *themePick = new QPushButton("...", topCard);
        themePick->setFocusPolicy(Qt::NoFocus);
        themePick->setToolTip("Choisir une autre couleur");
        QObject::connect(themePick, &QPushButton::clicked, this, [this]() {
            const QColor c = QColorDialog::getColor(ui::accent(), this, "Couleur du thème");
            if (c.isValid()) setThemeColor(c);
        });
        themeRow->addWidget(themePick);
        themeCardLay->addLayout(themeRow);
        applyTheme();

        auto *keysLay = ui::card("Raccourcis clavier", systemLay);
        auto *keysLbl = new QLabel(
            "Ctrl+S : sauver mes meilleurs réglages\n1 à 4 : profils de vue (4 = plein écran)\nH : afficher / masquer le HUD\nR : cadres de détection\n"
            "G : aide à la visée\nV : VSync\nZ : zone 640 / image entière\nHaut / Bas (+ / -) : vitesse\n"
            "Gauche / Droite : point visé plus haut / plus bas\n"
            "T : test de rotation (2 s)\nQ ou Échap : quitter",
            keysLay->parentWidget());
        keysLbl->setObjectName("muted");
        keysLbl->setWordWrap(true);
        keysLay->addWidget(keysLbl);

        gameConfigStack_ = new QStackedWidget(configPanel_);

        // ══════ PAGE 0 : Call Of Duty - MW4 ══════
        auto *codTabs = new ui::Tabs(gameConfigStack_);
        QVBoxLayout *aimTab = codTabs->add("Visée");
        QVBoxLayout *weaponTab = codTabs->add("Armes");
        QVBoxLayout *screenTab = codTabs->add("Affichage");
        QVBoxLayout *systemTab = codTabs->add("Système");
        QVBoxLayout *etatTab = codTabs->add("État");
        systemTab->addWidget(systemBox);
        systemTab->addStretch(1);
        QWidget *aimSec = aimTab->parentWidget();

        // ─── Onglet Visée ───
        aimCheckBox_ = new ToggleSwitch("", aimSec);
        aimCheckBox_->setAccessibleName("Activer l'aide à la visée");
        auto *assistLay = ui::card("Assistance", aimTab, aimCheckBox_);
        auto *anchorLay = ui::card("Cible", aimTab);
        auto *roiLay = ui::card("Zone de détection", aimTab);
        auto *videoTitle = new QLabel("SUR LA VIDÉO", screenTab->parentWidget());
        videoTitle->setObjectName("sectionTitle");
        screenTab->addWidget(videoTitle);
        auto *roiLookLay = ui::card("Apparence de la zone", screenTab);
        auto *randAimCheck = new ToggleSwitch("", aimSec);
        randAimCheck->setAccessibleName("Variation du point visé");
        auto *randLay = ui::card("Variation du point visé", aimTab, randAimCheck);
        aimTab->addStretch(1);

        aimCheckBox_->setChecked(trackingActif_.load());
        aimCheckBox_->setFocusPolicy(Qt::NoFocus);
        QObject::connect(aimCheckBox_, &QCheckBox::toggled, this, [this](bool checked) {
            trackingActif_.store(checked);
            saveSettings();
            logMessage(QString("[Aim] Aim Assist : %1").arg(checked ? "ACTIVE" : "DESACTIVE"));
        });
        // Position d'accroche du tracking (X / Y) + bouton image de test

        const int initOffX = int(std::round(tagOffsetXPx_.load()));
        const int initOffY = int(std::round(tagOffsetYPx_.load()));

        const QString kBodyToggleTip = "Vise le même endroit du corps à toute distance. Sans corps détecté, le réglage en pixels sert.";
        const QString kBodyToggleDisabledTip = "Désactivé automatiquement tant que la variation du point visé est active.";

        auto *bodyToggle = new ToggleSwitch("Suivre la taille du corps", aimSec);
        bodyToggle->setChecked(proportionalAim_.load());
        bodyToggle->setEnabled(!randomAimEnabled_.load());
        bodyToggle->setToolTip(randomAimEnabled_.load() ? kBodyToggleDisabledTip : kBodyToggleTip);
        anchorLay->addWidget(bodyToggle);

        auto *bodyBox = new QWidget(aimSec);
        auto *bodyLay = new QVBoxLayout(bodyBox);
        bodyLay->setContentsMargins(0, 0, 0, 0);
        bodyLay->setSpacing(8);
        const auto setBodyPct = [this](int pct) {
            aimBodyPct_.store(std::clamp(pct, 0, 100));
            saveSettings();
            logMessage(QString("[Aim] Point visé : %1 % de la hauteur du corps").arg(aimBodyPct_.load()));
        };
        ui::segmented(bodyLay, {"Tête", "Torse", "Pieds"},
                      [setBodyPct](int i) { setBodyPct(i == 0 ? 8 : (i == 1 ? 32 : 95)); },
                      [this]() {
                          const int p = aimBodyPct_.load();
                          return p == 8 ? 0 : (p == 32 ? 1 : (p == 95 ? 2 : -1));
                      }, uiSync_);
        auto *pctRow = new QHBoxLayout();
        auto *pctLbl = new QLabel("Hauteur dans le corps", bodyBox);
        pctLbl->setObjectName("muted");
        auto *pctVal = new QLabel(bodyBox);
        pctVal->setObjectName("value");
        pctRow->addWidget(pctLbl);
        pctRow->addStretch(1);
        pctRow->addWidget(pctVal);
        bodyLay->addLayout(pctRow);
        auto *pctSlider = new QSlider(Qt::Horizontal, bodyBox);
        pctSlider->setRange(0, 100);
        pctSlider->setFocusPolicy(Qt::NoFocus);
        bodyLay->addWidget(pctSlider);
        QObject::connect(pctSlider, &QSlider::valueChanged, this, [this](int v) { aimBodyPct_.store(v); });
        QObject::connect(pctSlider, &QSlider::sliderReleased, this, [this]() { saveSettings(); });
        uiSync_.push_back([this, pctSlider, pctVal]() {
            const int p = aimBodyPct_.load();
            if (!pctSlider->isSliderDown() && pctSlider->value() != p) {
                const QSignalBlocker block(pctSlider);
                pctSlider->setValue(p);
            }
            pctVal->setText(QString("%1 %").arg(p));
        });
        anchorLay->addWidget(bodyBox);
        bodyBox->setVisible(proportionalAim_.load());

        auto *pixelBox = new QWidget(aimSec);
        auto *pixelLay = new QVBoxLayout(pixelBox);
        pixelLay->setContentsMargins(0, 0, 0, 0);
        pixelLay->setSpacing(8);
        anchorLay->addWidget(pixelBox);
        pixelBox->setVisible(!proportionalAim_.load());
        QObject::connect(bodyToggle, &QCheckBox::toggled, this, [this, bodyBox, pixelBox](bool on) {
            proportionalAim_.store(on);
            bodyBox->setVisible(on);
            pixelBox->setVisible(!on);
            saveSettings();
            logMessage(QString("[Aim] Suivre la taille du corps : %1").arg(on ? "ON" : "OFF"));
        });

        ui::segmented(pixelLay, {"Tête", "Torse", "Perso"},
                      [this](int i) { if (i < 2) setTagOffsets(0, i == 0 ? 22 : 55, true); },
                      [this]() {
                          const int x = int(std::round(tagOffsetXPx_.load())), y = int(std::round(tagOffsetYPx_.load()));
                          return x != 0 ? 2 : (y == 22 ? 0 : (y == 55 ? 1 : 2));
                      }, uiSync_);
        auto *fineLay = ui::fold("Réglage fin", pixelLay);

        // Décalage X
        auto *offXHdr = new QHBoxLayout();
        auto *offXLbl = new QLabel("Position X", aimSec);
        offXLbl->setObjectName("muted");
        offsetXValLbl_ = new QLabel(QString("%1%2 px").arg(initOffX >= 0 ? "+" : "").arg(initOffX), aimSec);
        offsetXValLbl_->setObjectName("value");
        offXHdr->addWidget(offXLbl);
        offXHdr->addStretch(1);
        offXHdr->addWidget(offsetXValLbl_);
        fineLay->addLayout(offXHdr);

        offsetXSlider_ = new QSlider(Qt::Horizontal, aimSec);
        offsetXSlider_->setRange(-100, 100);
        offsetXSlider_->setValue(initOffX);
        offsetXSlider_->setFocusPolicy(Qt::NoFocus);
        fineLay->addWidget(offsetXSlider_);

        // Décalage Y
        auto *offYHdr = new QHBoxLayout();
        auto *offYLbl = new QLabel("Position Y", aimSec);
        offYLbl->setObjectName("muted");
        offsetYValLbl_ = new QLabel(QString("%1%2 px").arg(initOffY >= 0 ? "+" : "").arg(initOffY), aimSec);
        offsetYValLbl_->setObjectName("value");
        offYHdr->addWidget(offYLbl);
        offYHdr->addStretch(1);
        offYHdr->addWidget(offsetYValLbl_);
        fineLay->addLayout(offYHdr);

        offsetYSlider_ = new QSlider(Qt::Horizontal, aimSec);
        offsetYSlider_->setRange(-50, 150);
        offsetYSlider_->setValue(initOffY);
        offsetYSlider_->setFocusPolicy(Qt::NoFocus);
        fineLay->addWidget(offsetYSlider_);

        QObject::connect(offsetXSlider_, &QSlider::valueChanged, this, [this](int val) {
            setTagOffsets(val, int(std::round(tagOffsetYPx_.load())), false);
        });
        QObject::connect(offsetXSlider_, &QSlider::sliderReleased, this, [this]() {
            saveSettings();
            logMessage(QString("[Aim] Accroche : X=%1 px, Y=%2 px")
                           .arg(int(std::round(tagOffsetXPx_.load())))
                           .arg(int(std::round(tagOffsetYPx_.load()))));
        });
        QObject::connect(offsetYSlider_, &QSlider::valueChanged, this, [this](int val) {
            setTagOffsets(int(std::round(tagOffsetXPx_.load())), val, false);
        });
        QObject::connect(offsetYSlider_, &QSlider::sliderReleased, this, [this]() {
            saveSettings();
            logMessage(QString("[Aim] Accroche : X=%1 px, Y=%2 px")
                           .arg(int(std::round(tagOffsetXPx_.load())))
                           .arg(int(std::round(tagOffsetYPx_.load()))));
        });

        const QString previewBtnStyle = R"(
            QPushButton {
                background-color: #1e293b;
                color: #f0f6fc;
                border: 1px solid #45526b;
                border-radius: 5px;
                padding: 6px 10px;
                font-size: 12px;
                font-weight: 600;
            }
            QPushButton:hover {
                background-color: #26354d;
            }
            QPushButton:checked {
                background-color: #7f1d1d;
                border-color: #ef4444;
                color: #ffffff;
            }
            QPushButton:disabled {
                background-color: #161d2b;
                color: #5b6678;
                border-color: #2c3547;
            }
        )";
        // Bouton image de test d'accroche (remplace la fenêtre de jeu par l'image + rond plein rouge)
        testPreviewBtn_ = new QPushButton("Image de test d'accroche", aimSec);
        testPreviewBtn_->setCheckable(true);
        testPreviewBtn_->setFocusPolicy(Qt::NoFocus);
        testPreviewBtn_->setCursor(Qt::PointingHandCursor);
        testPreviewBtn_->setStyleSheet(previewBtnStyle);
        QObject::connect(testPreviewBtn_, &QPushButton::toggled, this, [this](bool checked) {
            setTestPreviewMode(checked, false);
        });
        anchorLay->addWidget(testPreviewBtn_);

        // Mode tir aléatoire (oscillation fluide dans une zone autour du point d'accroche ou position libre)

        randAimCheck->setChecked(randomAimEnabled_.load());
        randAimCheck->setFocusPolicy(Qt::NoFocus);
        auto *randModeLbl = new QLabel("Forme de la zone", aimSec);
        randModeLbl->setObjectName("muted");
        randLay->addWidget(randModeLbl);

        auto *randModeCombo = new QComboBox(aimSec);
        randModeCombo->setFocusPolicy(Qt::NoFocus);
        randModeCombo->addItems({
            "Rond centré (accroche)",
            "Ovale vertical (tête → torse)",
            "Zone libre (X / Y indépendants)",
            "Zone rectangulaire (L × H)"
        });
        randModeCombo->setCurrentIndex(std::clamp(randomAimMode_.load(), 0, 3));
        randModeCombo->setEnabled(randomAimEnabled_.load());
        randLay->addWidget(randModeCombo);

        auto *randRadiusBox = new QWidget(aimSec);
        randRadiusBox->setStyleSheet("background: transparent;");
        auto *randRadiusLay = new QVBoxLayout(randRadiusBox);
        randRadiusLay->setContentsMargins(0, 0, 0, 0);
        randRadiusLay->setSpacing(5);

        auto *randRadHdr = new QHBoxLayout();
        auto *randRadLbl = new QLabel("Rayon", randRadiusBox);
        randRadLbl->setObjectName("muted");
        auto *randRadValLbl = new QLabel(QString("%1 px").arg(randomAimRadiusPx_.load()), randRadiusBox);
        randRadValLbl->setObjectName("value");
        randRadHdr->addWidget(randRadLbl);
        randRadHdr->addStretch(1);
        randRadHdr->addWidget(randRadValLbl);
        randRadiusLay->addLayout(randRadHdr);

        auto *randRadSlider = new QSlider(Qt::Horizontal, randRadiusBox);
        randRadSlider->setRange(4, 60);
        randRadSlider->setValue(randomAimRadiusPx_.load());
        randRadSlider->setFocusPolicy(Qt::NoFocus);
        randRadSlider->setEnabled(randomAimEnabled_.load());
        randRadiusLay->addWidget(randRadSlider);

        randRadiusBox->setVisible(randomAimMode_.load() != 3);
        randLay->addWidget(randRadiusBox);

        // Dimensions de la zone rectangulaire (affichées uniquement en mode "Zone rectangulaire")
        auto *randRectBox = new QWidget(aimSec);
        randRectBox->setStyleSheet("background: transparent;");
        auto *randRectLay = new QVBoxLayout(randRectBox);
        randRectLay->setContentsMargins(0, 0, 0, 0);
        randRectLay->setSpacing(5);

        auto *randRectWHdr = new QHBoxLayout();
        auto *randRectWLbl = new QLabel("Largeur", randRectBox);
        randRectWLbl->setObjectName("muted");
        randRectWValLbl_ = new QLabel(QString("%1 px").arg(randomRectWidthPx_.load()), randRectBox);
        randRectWValLbl_->setObjectName("value");
        randRectWHdr->addWidget(randRectWLbl);
        randRectWHdr->addStretch(1);
        randRectWHdr->addWidget(randRectWValLbl_);
        randRectLay->addLayout(randRectWHdr);

        randRectWSlider_ = new QSlider(Qt::Horizontal, randRectBox);
        randRectWSlider_->setRange(8, 160);
        randRectWSlider_->setValue(randomRectWidthPx_.load());
        randRectWSlider_->setFocusPolicy(Qt::NoFocus);
        randRectWSlider_->setEnabled(randomAimEnabled_.load());
        randRectLay->addWidget(randRectWSlider_);

        auto *randRectHHdr = new QHBoxLayout();
        auto *randRectHLbl = new QLabel("Hauteur", randRectBox);
        randRectHLbl->setObjectName("muted");
        randRectHValLbl_ = new QLabel(QString("%1 px").arg(randomRectHeightPx_.load()), randRectBox);
        randRectHValLbl_->setObjectName("value");
        randRectHHdr->addWidget(randRectHLbl);
        randRectHHdr->addStretch(1);
        randRectHHdr->addWidget(randRectHValLbl_);
        randRectLay->addLayout(randRectHHdr);

        randRectHSlider_ = new QSlider(Qt::Horizontal, randRectBox);
        randRectHSlider_->setRange(8, 200);
        randRectHSlider_->setValue(randomRectHeightPx_.load());
        randRectHSlider_->setFocusPolicy(Qt::NoFocus);
        randRectHSlider_->setEnabled(randomAimEnabled_.load());
        randRectLay->addWidget(randRectHSlider_);

        randRectBox->setVisible(randomAimMode_.load() == 3);
        randLay->addWidget(randRectBox);

        // Position indépendante X / Y (affichée en mode "Zone libre" et "Zone rectangulaire")
        auto *randFreeBox = new QWidget(aimSec);
        randFreeBox->setStyleSheet("background: transparent;");
        auto *randFreeLay = new QVBoxLayout(randFreeBox);
        randFreeLay->setContentsMargins(0, 2, 0, 0);
        randFreeLay->setSpacing(5);

        const int initRandX = int(std::round(randomOffsetXPx_.load()));
        const int initRandY = int(std::round(randomOffsetYPx_.load()));

        auto *randXHdr = new QHBoxLayout();
        auto *randXLbl = new QLabel("Position X", randFreeBox);
        randXLbl->setObjectName("muted");
        randOffXValLbl_ = new QLabel(QString("%1%2 px").arg(initRandX >= 0 ? "+" : "").arg(initRandX), randFreeBox);
        randOffXValLbl_->setObjectName("value");
        randXHdr->addWidget(randXLbl);
        randXHdr->addStretch(1);
        randXHdr->addWidget(randOffXValLbl_);
        randFreeLay->addLayout(randXHdr);

        randOffXSlider_ = new QSlider(Qt::Horizontal, randFreeBox);
        randOffXSlider_->setRange(-100, 100);
        randOffXSlider_->setValue(initRandX);
        randOffXSlider_->setFocusPolicy(Qt::NoFocus);
        randFreeLay->addWidget(randOffXSlider_);

        auto *randYHdr = new QHBoxLayout();
        auto *randYLbl = new QLabel("Position Y", randFreeBox);
        randYLbl->setObjectName("muted");
        randOffYValLbl_ = new QLabel(QString("%1%2 px").arg(initRandY >= 0 ? "+" : "").arg(initRandY), randFreeBox);
        randOffYValLbl_->setObjectName("value");
        randYHdr->addWidget(randYLbl);
        randYHdr->addStretch(1);
        randYHdr->addWidget(randOffYValLbl_);
        randFreeLay->addLayout(randYHdr);

        randOffYSlider_ = new QSlider(Qt::Horizontal, randFreeBox);
        randOffYSlider_->setRange(-50, 150);
        randOffYSlider_->setValue(initRandY);
        randOffYSlider_->setFocusPolicy(Qt::NoFocus);
        randFreeLay->addWidget(randOffYSlider_);

        auto *randCenterBtn = new QPushButton("Centrer sur le point d'accroche", randFreeBox);
        randCenterBtn->setFocusPolicy(Qt::NoFocus);
        randCenterBtn->setCursor(Qt::PointingHandCursor);
        QObject::connect(randCenterBtn, &QPushButton::clicked, this, [this]() {
            setRandomZoneOffsets(int(std::round(tagOffsetXPx_.load())),
                                 int(std::round(tagOffsetYPx_.load())),
                                 true);
        });
        randFreeLay->addWidget(randCenterBtn);

        auto *randFreeHint = new QLabel("Astuce : activez l'image ci-dessous pour poser, déplacer ou redimensionner la zone", randFreeBox);
        randFreeHint->setWordWrap(true);
        randFreeHint->setStyleSheet("color: #6e7681; font-size: 10px; background: transparent;");
        randFreeLay->addWidget(randFreeHint);

        randFreeBox->setVisible(randomAimEnabled_.load() && (randomAimMode_.load() == 2 || randomAimMode_.load() == 3));
        randLay->addWidget(randFreeBox);

        // Bouton image de positionnement directement dans la carte Tir aléatoire
        randPreviewBtn_ = new QPushButton("Image de positionnement", aimSec);
        randPreviewBtn_->setCheckable(true);
        randPreviewBtn_->setFocusPolicy(Qt::NoFocus);
        randPreviewBtn_->setCursor(Qt::PointingHandCursor);
        randPreviewBtn_->setStyleSheet(previewBtnStyle);
        randPreviewBtn_->setEnabled(randomAimEnabled_.load());
        randPreviewBtn_->setToolTip("Affiche l'image de test pour poser, déplacer et redimensionner la zone de variation");
        QObject::connect(randPreviewBtn_, &QPushButton::toggled, this, [this](bool checked) {
            setTestPreviewMode(checked, true);
        });
        randLay->addWidget(randPreviewBtn_);

        auto *randBodyNote = new QLabel("Actif si la box ennemie complète est visible (sinon visée tête).", aimSec);
        randBodyNote->setWordWrap(true);
        randBodyNote->setStyleSheet("color: #6e7681; font-size: 10px; background: transparent;");
        randLay->addWidget(randBodyNote);

        auto syncRandomPreview = [this]() {
            if (aimPreview_) {
                aimPreview_->setRandomZone(randomAimEnabled_.load(),
                                           randomAimMode_.load(),
                                           randomAimRadiusPx_.load(),
                                           randomRectWidthPx_.load(),
                                           randomRectHeightPx_.load(),
                                           int(std::round(randomOffsetXPx_.load())),
                                           int(std::round(randomOffsetYPx_.load())));
            }
        };

        QObject::connect(randAimCheck, &QCheckBox::toggled, this,
                         [this, bodyToggle, kBodyToggleTip, kBodyToggleDisabledTip, randModeCombo, randRadSlider,
                          randFreeBox, syncRandomPreview](bool checked) {
            randomAimEnabled_.store(checked);
            if (checked) {
                proportionalBeforeRandom_ = proportionalAim_.load();
                if (proportionalAim_.load()) {
                    bodyToggle->setChecked(false);
                }
                bodyToggle->setEnabled(false);
                bodyToggle->setToolTip(kBodyToggleDisabledTip);
            } else {
                bodyToggle->setEnabled(true);
                bodyToggle->setToolTip(kBodyToggleTip);
                if (proportionalBeforeRandom_) {
                    proportionalBeforeRandom_ = false;
                    bodyToggle->setChecked(true);
                }
            }
            const int m = randomAimMode_.load();
            randModeCombo->setEnabled(checked);
            randRadSlider->setEnabled(checked);
            if (randRectWSlider_) randRectWSlider_->setEnabled(checked);
            if (randRectHSlider_) randRectHSlider_->setEnabled(checked);
            if (randPreviewBtn_) randPreviewBtn_->setEnabled(checked || testPreviewActive_.load());
            randFreeBox->setVisible(checked && (m == 2 || m == 3));
            syncRandomPreview();
            overlayDirty_ = true;
            dispCv_.notify_one();
            saveSettings();
            if (m == 3) {
                logMessage(QString("[Aim] Tir aleatoire (humain) : %1 (mode=%2, %3x%4 px)")
                               .arg(checked ? "ACTIVE" : "DESACTIVE")
                               .arg(randModeCombo->currentText())
                               .arg(randomRectWidthPx_.load())
                               .arg(randomRectHeightPx_.load()));
            } else {
                logMessage(QString("[Aim] Tir aleatoire (humain) : %1 (mode=%2, rayon %3 px)")
                               .arg(checked ? "ACTIVE" : "DESACTIVE")
                               .arg(randModeCombo->currentText())
                               .arg(randomAimRadiusPx_.load()));
            }
        });
        QObject::connect(randModeCombo, qOverload<int>(&QComboBox::currentIndexChanged), this,
                         [this, randModeCombo, randRadiusBox, randRectBox, randFreeBox, syncRandomPreview](int idx) {
            const int m = std::clamp(idx, 0, 3);
            randomAimMode_.store(m);
            randRadiusBox->setVisible(m != 3);
            randRectBox->setVisible(m == 3);
            randFreeBox->setVisible(randomAimEnabled_.load() && (m == 2 || m == 3));
            syncRandomPreview();
            overlayDirty_ = true;
            dispCv_.notify_one();
            saveSettings();
            logMessage(QString("[Aim] Mode tir aleatoire : %1").arg(randModeCombo->itemText(m)));
        });
        QObject::connect(randRadSlider, &QSlider::valueChanged, this, [this, randRadValLbl, syncRandomPreview](int val) {
            const int r = std::clamp(val, 4, 60);
            randomAimRadiusPx_.store(r);
            randRadValLbl->setText(QString("%1 px").arg(r));
            syncRandomPreview();
            overlayDirty_ = true;
            dispCv_.notify_one();
        });
        QObject::connect(randRadSlider, &QSlider::sliderReleased, this, [this]() {
            saveSettings();
            logMessage(QString("[Aim] Rayon tir aleatoire : %1 px").arg(randomAimRadiusPx_.load()));
        });
        QObject::connect(randRectWSlider_, &QSlider::valueChanged, this, [this](int val) {
            setRandomRectSize(val, randomRectHeightPx_.load(), false);
        });
        QObject::connect(randRectWSlider_, &QSlider::sliderReleased, this, [this]() {
            setRandomRectSize(randomRectWidthPx_.load(), randomRectHeightPx_.load(), true);
        });
        QObject::connect(randRectHSlider_, &QSlider::valueChanged, this, [this](int val) {
            setRandomRectSize(randomRectWidthPx_.load(), val, false);
        });
        QObject::connect(randRectHSlider_, &QSlider::sliderReleased, this, [this]() {
            setRandomRectSize(randomRectWidthPx_.load(), randomRectHeightPx_.load(), true);
        });
        QObject::connect(randOffXSlider_, &QSlider::valueChanged, this, [this](int val) {
            setRandomZoneOffsets(val, int(std::round(randomOffsetYPx_.load())), false);
        });
        QObject::connect(randOffXSlider_, &QSlider::sliderReleased, this, [this]() {
            saveSettings();
            logMessage(QString("[Aim] Zone aleatoire : X=%1 px, Y=%2 px")
                           .arg(int(std::round(randomOffsetXPx_.load())))
                           .arg(int(std::round(randomOffsetYPx_.load()))));
        });
        QObject::connect(randOffYSlider_, &QSlider::valueChanged, this, [this](int val) {
            setRandomZoneOffsets(int(std::round(randomOffsetXPx_.load())), val, false);
        });
        QObject::connect(randOffYSlider_, &QSlider::sliderReleased, this, [this]() {
            saveSettings();
            logMessage(QString("[Aim] Zone aleatoire : X=%1 px, Y=%2 px")
                           .arg(int(std::round(randomOffsetXPx_.load())))
                           .arg(int(std::round(randomOffsetYPx_.load()))));
        });

        // Vitesse / Douceur du tracking (presets Sniper / Normal / Rapide)

        auto *gainHdr = new QHBoxLayout();
        auto *gainLbl = new QLabel("Vitesse du tracking", aimSec);
        gainLbl->setObjectName("muted");
        gainValLbl_ = new QLabel(QString("%1x").arg(trackingGain_.load(), 0, 'f', 2), aimSec);
        gainValLbl_->setObjectName("value");
        gainHdr->addWidget(gainLbl);
        gainHdr->addStretch(1);
        gainHdr->addWidget(gainValLbl_);
        assistLay->addLayout(gainHdr);
        aimScopeLbl_ = new QLabel("Vitesse : réglages généraux", aimSec);
        aimScopeLbl_->setObjectName("muted");
        aimScopeLbl_->setWordWrap(true);
        assistLay->addWidget(aimScopeLbl_);

        gainSlider_ = new QSlider(Qt::Horizontal, aimSec);
        gainSlider_->setRange(25, 200);
        gainSlider_->setValue(std::clamp(int(std::round(trackingGain_.load() * 100.0)), 25, 200));
        gainSlider_->setFocusPolicy(Qt::NoFocus);
        assistLay->addWidget(gainSlider_);

        QObject::connect(gainSlider_, &QSlider::valueChanged, this, [this](int val) {
            setTrackingGain(val / 100.0, false);
            if (!gainSlider_->isSliderDown()) aimEdited(); // clic ou molette, sans glisser
        });
        QObject::connect(gainSlider_, &QSlider::sliderReleased, this, [this]() {
            aimEdited();
            logMessage(QString("[Aim] Vitesse tracking : %1x").arg(trackingGain_.load(), 0, 'f', 2));
        });

        ui::segmented(assistLay, {"Sniper", "Normal", "Rapide"},
                      [this](int i) { setTrackingGain(i == 0 ? 0.55 : (i == 1 ? 1.00 : 1.45), true); },
                      [this]() {
                          const int g = int(std::round(trackingGain_.load() * 100.0));
                          return g == 55 ? 0 : (g == 100 ? 1 : (g == 145 ? 2 : -1));
                      }, uiSync_);

        // Case à cocher : Boost de poursuite (cibles proches rapides / strafe / glissade)
        auto *chaseBoostCheck = new ToggleSwitch("Boost poursuite (cible proche)", aimSec);
        chaseBoostCheck->setChecked(chaseBoostEnabled_.load());
        chaseBoostCheck->setFocusPolicy(Qt::NoFocus);
        QObject::connect(chaseBoostCheck, &QCheckBox::toggled, this, [this](bool checked) {
            chaseBoostEnabled_.store(checked);
            saveSettings();
            logMessage(QString("[Aim] Boost poursuite : %1").arg(checked ? "ACTIVE" : "DESACTIVE"));
        });
        assistLay->addWidget(chaseBoostCheck);

        auto *lagRow = new QHBoxLayout();
        auto *lagLbl = new QLabel("Anticipation du retard", aimSec);
        lagLbl->setObjectName("muted");
        auto *lagVal = new QLabel(QString("%1 ms").arg(latencyMs_.load()), aimSec);
        lagVal->setObjectName("value");
        lagRow->addWidget(lagLbl);
        lagRow->addStretch(1);
        lagRow->addWidget(lagVal);
        assistLay->addLayout(lagRow);
        auto *lagSlider = new QSlider(Qt::Horizontal, aimSec);
        lagSlider->setRange(0, 150);
        lagSlider->setValue(latencyMs_.load());
        lagSlider->setFocusPolicy(Qt::NoFocus);
        lagSlider->setToolTip("Le viseur dépasse ou tourne autour : augmentez. Il s'arrête avant la cible ou traîne : diminuez.");
        assistLay->addWidget(lagSlider);
        QObject::connect(lagSlider, &QSlider::valueChanged, this, [this, lagVal](int v) {
            latencyMs_.store(v);
            lagVal->setText(QString("%1 ms").arg(v));
        });
        QObject::connect(lagSlider, &QSlider::sliderReleased, this, [this]() {
            saveSettings();
            logMessage(QString("[Aim] Anticipation du retard : %1 ms").arg(latencyMs_.load()));
        });

        auto *autoFireHint = new QLabel("Tir automatique : réglable par arme dans l'onglet Armes.", aimSec);
        autoFireHint->setObjectName("muted");
        autoFireHint->setWordWrap(true);
        assistLay->addWidget(autoFireHint);


        // Forme du ROI (Carré / Rond — impacte le rendu ET la détection/tracking)
        auto *roiShapeCombo = new QComboBox(aimSec);
        roiShapeCombo->setFocusPolicy(Qt::NoFocus);
        roiShapeCombo->addItems({"Carre", "Rond"});
        roiShapeCombo->setCurrentIndex(aimOverlayCfg_.roiShape);
        QObject::connect(roiShapeCombo, qOverload<int>(&QComboBox::currentIndexChanged), this, [this, roiShapeCombo](int idx) {
            {
                std::lock_guard<std::mutex> lk(aimOverlayMutex_);
                aimOverlayCfg_.roiShape = idx;
            }
            roiShapeAtomic_.store(idx);
            overlayDirty_ = true;
            dispCv_.notify_one();
            logMessage(QString("[Aim] Forme ROI : %1").arg(roiShapeCombo->itemText(idx)));
        });
        roiShapeCombo->hide(); // porte l'état ; affiché sous forme de boutons
        ui::segmented(roiLay, {"Carré", "Rond"}, [roiShapeCombo](int i) { roiShapeCombo->setCurrentIndex(i); },
                      [roiShapeCombo]() { return roiShapeCombo->currentIndex(); }, uiSync_);

        // Couleur du ROI
        auto *roiColHdr = new QHBoxLayout();
        auto *roiColLbl = new QLabel("Couleur", aimSec);
        roiColLbl->setObjectName("muted");
        auto *roiColPreview = new QLabel(aimSec);
        roiColPreview->setFixedSize(22, 14);
        auto updateRoiColorPreview = [roiColPreview](const QColor &c) {
            roiColPreview->setStyleSheet(
                QString("background-color: %1; border: 1px solid #cbd5e1; border-radius: 3px;").arg(c.name()));
        };
        updateRoiColorPreview(aimOverlayCfg_.roiColor);
        roiColHdr->addWidget(roiColLbl);
        roiColHdr->addStretch(1);
        roiColHdr->addWidget(roiColPreview);
        roiLookLay->addLayout(roiColHdr);

        auto *roiSwatchRow = new QHBoxLayout();
        roiSwatchRow->setSpacing(6);
        const std::array<QColor, 6> roiPresets = {
            QColor(0, 217, 72),   // Vert
            QColor(0, 220, 255),  // Cyan
            QColor(255, 42, 42),  // Rouge
            QColor(255, 230, 0),  // Jaune
            QColor(255, 255, 255),// Blanc
            QColor(168, 85, 247)  // Violet
        };
        auto applyRoiColor = [this, updateRoiColorPreview](const QColor &c) {
            if (!c.isValid()) return;
            {
                std::lock_guard<std::mutex> lk(aimOverlayMutex_);
                aimOverlayCfg_.roiColor = c;
            }
            updateRoiColorPreview(c);
            overlayDirty_ = true;
            dispCv_.notify_one();
            logMessage(QString("[Aim] Couleur ROI : %1").arg(c.name().toUpper()));
        };
        for (const QColor &pc : roiPresets) {
            auto *sw = new QPushButton(aimSec);
            sw->setFixedSize(22, 22);
            sw->setFocusPolicy(Qt::NoFocus);
            sw->setCursor(Qt::PointingHandCursor);
            sw->setStyleSheet(QString(
                "QPushButton { background-color: %1; border: 2px solid #1a2130; border-radius: 11px; padding: 0; }"
                "QPushButton:hover { border: 2px solid #ffffff; }").arg(pc.name()));
            QObject::connect(sw, &QPushButton::clicked, this, [applyRoiColor, pc]() {
                applyRoiColor(pc);
            });
            roiSwatchRow->addWidget(sw);
        }
        auto *roiPickBtn = new QPushButton("...", aimSec);
        roiPickBtn->setObjectName("clearBtn");
        roiPickBtn->setFixedHeight(22);
        roiPickBtn->setFocusPolicy(Qt::NoFocus);
        roiPickBtn->setToolTip("Choisir une couleur personnalisee pour le ROI");
        QObject::connect(roiPickBtn, &QPushButton::clicked, this, [this, applyRoiColor]() {
            QColor cur;
            {
                std::lock_guard<std::mutex> lk(aimOverlayMutex_);
                cur = aimOverlayCfg_.roiColor;
            }
            const QColor chosen = QColorDialog::getColor(cur, this, "Couleur du ROI");
            if (chosen.isValid()) applyRoiColor(chosen);
        });
        roiSwatchRow->addStretch(1);
        roiSwatchRow->addWidget(roiPickBtn);
        roiLookLay->addLayout(roiSwatchRow);

        // Taille du ROI (rayon 80..500 px, défaut = 320 px -> zone 640x640)
        auto *roiSizeHdr = new QHBoxLayout();
        auto *roiSizeLbl = new QLabel("Rayon", aimSec);
        roiSizeLbl->setObjectName("muted");
        auto *roiSizeValLbl = new QLabel(QString("%1 px (%2x%2)")
                                             .arg(aimOverlayCfg_.roiRadiusPx)
                                             .arg(aimOverlayCfg_.roiRadiusPx * 2),
                                         aimSec);
        roiSizeValLbl->setObjectName("value");
        roiSizeHdr->addWidget(roiSizeLbl);
        roiSizeHdr->addStretch(1);
        roiSizeHdr->addWidget(roiSizeValLbl);
        roiLay->addLayout(roiSizeHdr);

        auto *roiSizeSlider = new QSlider(Qt::Horizontal, aimSec);
        roiSizeSlider->setRange(80, 500);
        roiSizeSlider->setValue(aimOverlayCfg_.roiRadiusPx);
        roiSizeSlider->setFocusPolicy(Qt::NoFocus);
        roiLay->addWidget(roiSizeSlider);

        auto *roiPresetRow = new QHBoxLayout();
        roiPresetRow->setSpacing(6);
        auto applyRoiRadius = [this, roiSizeSlider, roiSizeValLbl](int val, bool logIt) {
            const int clamped = std::clamp(val, 80, 500);
            {
                std::lock_guard<std::mutex> lk(aimOverlayMutex_);
                aimOverlayCfg_.roiRadiusPx = clamped;
            }
            roiRadiusAtomic_.store(clamped);
            if (roiSizeSlider->value() != clamped) {
                roiSizeSlider->blockSignals(true);
                roiSizeSlider->setValue(clamped);
                roiSizeSlider->blockSignals(false);
            }
            roiSizeValLbl->setText(QString("%1 px (%2x%2)").arg(clamped).arg(clamped * 2));
            overlayDirty_ = true;
            dispCv_.notify_one();
            if (logIt) {
                logMessage(QString("[Aim] Taille ROI : rayon %1 px (zone %2x%2)").arg(clamped).arg(clamped * 2));
            }
        };
        QObject::connect(roiSizeSlider, &QSlider::valueChanged, this, [applyRoiRadius](int val) {
            applyRoiRadius(val, false);
        });
        QObject::connect(roiSizeSlider, &QSlider::sliderReleased, this, [this, roiSizeSlider]() {
            const int v = roiSizeSlider->value();
            logMessage(QString("[Aim] Taille ROI : rayon %1 px (zone %2x%2)").arg(v).arg(v * 2));
        });

        const std::array<std::pair<const char *, int>, 3> roiSizePresets = {{
            {"160", 160},
            {"Défaut 320", 320},
            {"440", 440}
        }};
        for (const auto &pr : roiSizePresets) {
            auto *btn = new QPushButton(pr.first, aimSec);
            btn->setObjectName("clearBtn");
            btn->setFocusPolicy(Qt::NoFocus);
            btn->setCursor(Qt::PointingHandCursor);
            const int targetR = pr.second;
            QObject::connect(btn, &QPushButton::clicked, this, [applyRoiRadius, targetR]() {
                applyRoiRadius(targetR, true);
            });
            roiPresetRow->addWidget(btn);
        }
        roiLay->addLayout(roiPresetRow);

        // Arrondi des coins du ROI carré (0..120 px)
        auto *roiCornerHdr = new QHBoxLayout();
        auto *roiCornerLbl = new QLabel("Arrondi des coins", aimSec);
        roiCornerLbl->setObjectName("muted");
        auto *roiCornerValLbl = new QLabel(QString("%1 px").arg(aimOverlayCfg_.roiCornerRadiusPx), aimSec);
        roiCornerValLbl->setObjectName("value");
        roiCornerHdr->addWidget(roiCornerLbl);
        roiCornerHdr->addStretch(1);
        roiCornerHdr->addWidget(roiCornerValLbl);
        roiLookLay->addLayout(roiCornerHdr);

        auto *roiCornerSlider = new QSlider(Qt::Horizontal, aimSec);
        roiCornerSlider->setRange(0, 120);
        roiCornerSlider->setValue(aimOverlayCfg_.roiCornerRadiusPx);
        roiCornerSlider->setFocusPolicy(Qt::NoFocus);
        roiCornerSlider->setEnabled(aimOverlayCfg_.roiShape == 0);
        roiLookLay->addWidget(roiCornerSlider);

        QObject::connect(roiCornerSlider, &QSlider::valueChanged, this, [this, roiCornerValLbl](int val) {
            const int r = std::clamp(val, 0, 120);
            {
                std::lock_guard<std::mutex> lk(aimOverlayMutex_);
                aimOverlayCfg_.roiCornerRadiusPx = r;
            }
            roiCornerValLbl->setText(QString("%1 px").arg(r));
            overlayDirty_ = true;
            dispCv_.notify_one();
        });
        QObject::connect(roiCornerSlider, &QSlider::sliderReleased, this, [this, roiCornerSlider]() {
            saveSettings();
            logMessage(QString("[Aim] Arrondi ROI : %1 px").arg(roiCornerSlider->value()));
        });
        QObject::connect(roiShapeCombo, qOverload<int>(&QComboBox::currentIndexChanged), this, [roiCornerSlider](int idx) {
            roiCornerSlider->setEnabled(idx == 0);
        });

        auto *bodyFallbackCheck = new ToggleSwitch("Accroche soldats sans tag (hors alliés)", aimSec);
        bodyFallbackCheck->setChecked(bodyFallbackAim_.load());
        bodyFallbackCheck->setFocusPolicy(Qt::NoFocus);
        bodyFallbackCheck->setToolTip("Si aucun tag ENEMY n'est encore affiché, accroche le soldat détecté le plus proche dans tout le ROI (en excluant les alliés ayant un tag ALLY).");
        QObject::connect(bodyFallbackCheck, &QCheckBox::toggled, this, [this](bool checked) {
            bodyFallbackAim_.store(checked);
            overlayDirty_ = true;
            dispCv_.notify_one();
            saveSettings();
            logMessage(QString("[Aim] Accroche soldats ROI (hors allies) : %1").arg(checked ? "ACTIVE" : "DESACTIVE"));
        });
        anchorLay->addWidget(bodyFallbackCheck);

        // Carte dédiée : Coup de couteau automatique (R3) quand un ennemi est très proche
        auto *meleeCheck = new ToggleSwitch("", aimSec);
        meleeCheck->setAccessibleName("Coup de couteau auto (R3)");
        meleeCheck->setChecked(autoMeleeEnabled_.load());
        meleeCheck->setFocusPolicy(Qt::NoFocus);
        meleeCheck->setToolTip("Déclenche un appui court sur R3 (BUTTON_6 Titan Two) lorsqu'un ennemi confirmé est très proche devant le viseur.");
        auto *meleeLay = ui::card("Coup de couteau auto (R3)", aimTab, meleeCheck);

        auto *meleeDistHdr = new QHBoxLayout();
        auto *meleeDistLbl = new QLabel("Proximité déclenchement (hauteur ennemi)", aimSec);
        meleeDistLbl->setObjectName("muted");
        auto *meleeDistValLbl = new QLabel(QString("%1 %").arg(autoMeleeHeightPct_.load()), aimSec);
        meleeDistValLbl->setObjectName("value");
        meleeDistHdr->addWidget(meleeDistLbl);
        meleeDistHdr->addStretch(1);
        meleeDistHdr->addWidget(meleeDistValLbl);
        meleeLay->addLayout(meleeDistHdr);

        auto *meleeDistSlider = new QSlider(Qt::Horizontal, aimSec);
        meleeDistSlider->setRange(25, 75);
        meleeDistSlider->setValue(autoMeleeHeightPct_.load());
        meleeDistSlider->setFocusPolicy(Qt::NoFocus);
        meleeDistSlider->setToolTip("Pourcentage minimal de la hauteur d'écran occupé par l'ennemi pour déclencher le coup de couteau (plus élevé = plus proche).");
        meleeLay->addWidget(meleeDistSlider);

        auto *meleePresetRow = new QHBoxLayout();
        meleePresetRow->setSpacing(6);
        const std::pair<QString, int> meleePresets[] = {
            {"Large (32%)", 32},
            {"Normal (42%)", 42},
            {"Très proche (55%)", 55},
        };
        auto applyMeleePct = [this, meleeDistSlider, meleeDistValLbl](int pct, bool saveIt) {
            const int v = std::clamp(pct, 25, 75);
            autoMeleeHeightPct_.store(v);
            meleeDistSlider->blockSignals(true);
            meleeDistSlider->setValue(v);
            meleeDistSlider->blockSignals(false);
            meleeDistValLbl->setText(QString("%1 %").arg(v));
            if (saveIt) {
                saveSettings();
                logMessage(QString("[Aim] Couteau auto (R3) : seuil proximite = %1% hauteur ecran").arg(v));
            }
        };
        QList<QPushButton *> meleePresetBtns;
        for (const auto &pr : meleePresets) {
            auto *btn = new QPushButton(pr.first, aimSec);
            btn->setObjectName("clearBtn");
            btn->setFocusPolicy(Qt::NoFocus);
            btn->setCursor(Qt::PointingHandCursor);
            const int targetP = pr.second;
            QObject::connect(btn, &QPushButton::clicked, this, [applyMeleePct, targetP]() {
                applyMeleePct(targetP, true);
            });
            meleePresetRow->addWidget(btn);
            meleePresetBtns.append(btn);
        }
        meleeLay->addLayout(meleePresetRow);

        auto *meleeAdsCheck = new ToggleSwitch("Uniquement en visée (L2)", aimSec);
        meleeAdsCheck->setChecked(autoMeleeRequireAds_.load());
        meleeAdsCheck->setFocusPolicy(Qt::NoFocus);
        meleeAdsCheck->setToolTip("Désactivé : fonctionne aussi au jugé (pratique au coin d'un mur). Activé : ne déclenche R3 que lorsque L2 est maintenu.");
        meleeLay->addWidget(meleeAdsCheck);

        auto syncMeleeUi = [meleeDistSlider, meleeAdsCheck, meleePresetBtns](bool on) {
            meleeDistSlider->setEnabled(on);
            meleeAdsCheck->setEnabled(on);
            for (auto *b : meleePresetBtns) b->setEnabled(on);
        };
        syncMeleeUi(autoMeleeEnabled_.load());

        QObject::connect(meleeCheck, &QCheckBox::toggled, this, [this, syncMeleeUi](bool checked) {
            autoMeleeEnabled_.store(checked);
            syncMeleeUi(checked);
            saveSettings();
            logMessage(QString("[Aim] Coup de couteau auto (R3) : %1").arg(checked ? "ACTIVE" : "DESACTIVE"));
        });
        QObject::connect(meleeDistSlider, &QSlider::valueChanged, this, [applyMeleePct](int val) {
            applyMeleePct(val, false);
        });
        QObject::connect(meleeDistSlider, &QSlider::sliderReleased, this, [this]() {
            saveSettings();
            logMessage(QString("[Aim] Couteau auto (R3) : seuil proximite = %1%").arg(autoMeleeHeightPct_.load()));
        });
        QObject::connect(meleeAdsCheck, &QCheckBox::toggled, this, [this](bool checked) {
            autoMeleeRequireAds_.store(checked);
            saveSettings();
            logMessage(QString("[Aim] Couteau auto (R3) uniquement en visee L2 : %1").arg(checked ? "OUI" : "NON"));
        });

        // Carte : Auto-strafe en duel (stick gauche de gauche à droite pendant le tir)
        auto *strafeCheck = new ToggleSwitch("", aimSec);
        strafeCheck->setAccessibleName("Auto-strafe en duel");
        strafeCheck->setChecked(autoStrafe_.load());
        strafeCheck->setFocusPolicy(Qt::NoFocus);
        strafeCheck->setToolTip("Pendant le tir (R2), tant qu'un ennemi est vu : le personnage se déplace de gauche à droite.\nTon stick gauche reste prioritaire dès que tu le pousses sur le côté.");
        auto *strafeLay = ui::card("Auto-strafe en duel", aimTab, strafeCheck);

        const auto addStrafeSlider = [this, strafeLay, aimSec](const QString &titre, const QString &unite,
                                                               int mini, int maxi, int pas, std::atomic<int> &valeur) {
            auto *hdr = new QHBoxLayout();
            auto *lbl = new QLabel(titre, aimSec);
            lbl->setObjectName("muted");
            auto *val = new QLabel(QString("%1 %2").arg(valeur.load()).arg(unite), aimSec);
            val->setObjectName("value");
            hdr->addWidget(lbl);
            hdr->addStretch(1);
            hdr->addWidget(val);
            strafeLay->addLayout(hdr);
            auto *slider = new QSlider(Qt::Horizontal, aimSec);
            slider->setRange(mini / pas, maxi / pas);
            slider->setValue(valeur.load() / pas);
            slider->setFocusPolicy(Qt::NoFocus);
            strafeLay->addWidget(slider);
            QObject::connect(slider, &QSlider::valueChanged, this, [this, slider, val, unite, pas, &valeur](int v) {
                valeur.store(v * pas);
                val->setText(QString("%1 %2").arg(v * pas).arg(unite));
                if (!slider->isSliderDown()) saveSettings();
            });
            QObject::connect(slider, &QSlider::sliderReleased, this, [this]() { saveSettings(); });
            return slider;
        };
        auto *strafeForceSlider = addStrafeSlider("Amplitude du stick", "%", 30, 100, 5, strafeForce_);
        auto *strafeMsSlider = addStrafeSlider("Durée de chaque côté", "ms", 150, 800, 50, strafeMs_);

        auto syncStrafeUi = [strafeForceSlider, strafeMsSlider](bool on) {
            strafeForceSlider->setEnabled(on);
            strafeMsSlider->setEnabled(on);
        };
        syncStrafeUi(autoStrafe_.load());
        QObject::connect(strafeCheck, &QCheckBox::toggled, this, [this, syncStrafeUi](bool checked) {
            autoStrafe_.store(checked);
            syncStrafeUi(checked);
            saveSettings();
            logMessage(QString("[Aim] Auto-strafe en duel : %1").arg(checked ? "ACTIVE" : "DESACTIVE"));
        });

        // Carte : posture en duel (accroupi ou dropshot pendant le tir)
        auto *poseLay = ui::card("Posture en duel", aimTab);
        auto *poseCombo = new QComboBox(aimSec);
        poseCombo->setFocusPolicy(Qt::NoFocus);
        poseCombo->addItems({"Désactivé", "S'accroupir (crouch-shot)", "S'allonger (dropshot)"});
        poseCombo->setCurrentIndex(duelPose_.load());
        poseCombo->setToolTip("Quand tu tires sur un ennemi vu : appui court ou long sur Rond / B, puis Croix / A pour te relever à la fin du duel.\nSi tu appuies toi-même sur Rond ou Croix, tu reprends la main.");
        poseLay->addWidget(poseCombo);
        // Distance du dropshot, mesurée par la taille de l'ennemi à l'écran : ni trop loin, ni trop près
        const auto addDropSlider = [this, poseLay, aimSec](std::atomic<int> &valeur, int mini, int maxi,
                                                           std::function<QString(int)> texte) {
            auto *lbl = new QLabel(texte(valeur.load()), aimSec);
            lbl->setObjectName("muted");
            lbl->setWordWrap(true);
            poseLay->addWidget(lbl);
            auto *slider = new QSlider(Qt::Horizontal, aimSec);
            slider->setRange(mini / 5, maxi / 5); // pas de 5 %
            slider->setValue(valeur.load() / 5);
            slider->setFocusPolicy(Qt::NoFocus);
            slider->setEnabled(duelPose_.load() == 2);
            poseLay->addWidget(slider);
            QObject::connect(slider, &QSlider::valueChanged, this, [this, slider, lbl, texte, &valeur](int v) {
                valeur.store(v * 5);
                lbl->setText(texte(v * 5));
                if (!slider->isSliderDown()) saveSettings();
            });
            QObject::connect(slider, &QSlider::sliderReleased, this, [this]() { saveSettings(); });
            return slider;
        };
        auto *dropFar = addDropSlider(dropMinPct_, 0, 70, [](int pct) {
            return pct == 0 ? QString("Trop loin : aucune limite")
                            : QString("Trop loin : ennemi de moins de %1 % de l'écran").arg(pct);
        });
        auto *dropNear = addDropSlider(dropMaxPct_, 20, 100, [](int pct) {
            return pct >= 100 ? QString("Trop près : aucune limite")
                              : QString("Trop près : ennemi de plus de %1 % de l'écran").arg(pct);
        });
        // La limite « trop près » reste au-dessus de la limite « trop loin »
        QObject::connect(dropFar, &QSlider::valueChanged, this, [dropNear](int v) {
            if (dropNear->value() < v + 2) dropNear->setValue(v + 2);
        });
        QObject::connect(dropNear, &QSlider::valueChanged, this, [dropFar](int v) {
            if (dropFar->value() > v - 2) dropFar->setValue(v - 2);
        });
        QObject::connect(poseCombo, qOverload<int>(&QComboBox::currentIndexChanged), this, [this, poseCombo, dropFar, dropNear](int v) {
            duelPose_.store(v);
            dropFar->setEnabled(v == 2);
            dropNear->setEnabled(v == 2);
            saveSettings();
            logMessage(QString("[Aim] Posture en duel : %1").arg(poseCombo->currentText()));
        });

        // Carte : ping automatique de l'ennemi sous le viseur
        auto *pingCheck = new ToggleSwitch("", aimSec);
        pingCheck->setAccessibleName("Ping ennemi auto");
        pingCheck->setChecked(autoPing_.load());
        pingCheck->setFocusPolicy(Qt::NoFocus);
        pingCheck->setToolTip("Ennemi vu et viseur dessus : un appui sur la flèche Haut (ping).\nLe jeu pose la marque à l'endroit visé.");
        auto *pingLay = ui::card("Ping ennemi auto", aimTab, pingCheck);
        auto *pingLbl = new QLabel(QString("Délai entre deux pings : %1 s").arg(pingDelai_.load()), aimSec);
        pingLbl->setObjectName("muted");
        pingLay->addWidget(pingLbl);
        auto *pingSlider = new QSlider(Qt::Horizontal, aimSec);
        pingSlider->setRange(2, 10);
        pingSlider->setValue(pingDelai_.load());
        pingSlider->setFocusPolicy(Qt::NoFocus);
        pingSlider->setEnabled(autoPing_.load());
        pingLay->addWidget(pingSlider);
        QObject::connect(pingSlider, &QSlider::valueChanged, this, [this, pingSlider, pingLbl](int v) {
            pingDelai_.store(v);
            pingLbl->setText(QString("Délai entre deux pings : %1 s").arg(v));
            if (!pingSlider->isSliderDown()) saveSettings();
        });
        QObject::connect(pingSlider, &QSlider::sliderReleased, this, [this]() { saveSettings(); });
        QObject::connect(pingCheck, &QCheckBox::toggled, this, [this, pingSlider](bool checked) {
            autoPing_.store(checked);
            pingSlider->setEnabled(checked);
            saveSettings();
            logMessage(QString("[Aim] Ping ennemi auto : %1").arg(checked ? "ACTIVE" : "DESACTIVE"));
        });

        // Carte : verrouillage collant, la cible accrochée garde la priorité sur les autres
        auto *stickyCheck = new ToggleSwitch("", aimSec);
        stickyCheck->setAccessibleName("Verrouillage collant");
        stickyCheck->setChecked(stickyLock_.load());
        stickyCheck->setFocusPolicy(Qt::NoFocus);
        stickyCheck->setToolTip("La cible accrochée reste prioritaire tant qu'elle est visible : le viseur ne saute pas quand deux ennemis se croisent.");
        auto *stickyLay = ui::card("Verrouillage collant", aimTab, stickyCheck);
        auto *stickyLbl = new QLabel(QString("Force : %1 %").arg(stickyForce_.load()), aimSec);
        stickyLbl->setObjectName("muted");
        stickyLay->addWidget(stickyLbl);
        auto *stickySlider = new QSlider(Qt::Horizontal, aimSec);
        stickySlider->setRange(20, 90);
        stickySlider->setValue(stickyForce_.load());
        stickySlider->setFocusPolicy(Qt::NoFocus);
        stickySlider->setToolTip("Plus c'est fort, plus un autre ennemi doit être près du viseur pour prendre la place.");
        stickySlider->setEnabled(stickyLock_.load());
        stickyLay->addWidget(stickySlider);
        QObject::connect(stickySlider, &QSlider::valueChanged, this, [this, stickySlider, stickyLbl](int v) {
            stickyForce_.store(v);
            stickyLbl->setText(QString("Force : %1 %").arg(v));
            if (!stickySlider->isSliderDown()) saveSettings();
        });
        QObject::connect(stickySlider, &QSlider::sliderReleased, this, [this]() { saveSettings(); });
        QObject::connect(stickyCheck, &QCheckBox::toggled, this, [this, stickySlider](bool checked) {
            stickyLock_.store(checked);
            stickySlider->setEnabled(checked);
            saveSettings();
            logMessage(QString("[Aim] Verrouillage collant : %1").arg(checked ? "ACTIVE" : "DESACTIVE"));
        });

        // ─── Onglet Armes ───
        auto *weaponLay = ui::card("Arme en main", weaponTab);
        QWidget *weaponSec = weaponTab->parentWidget();

        // Anti-recul et tir automatique par arme (interface dans recoil_panel.hpp)
        recoilPanel_ = new RecoilPanel(recoilRecorder_, stickCalibrator_, recoilPct_, recoilXPct_, rapidFire_,
                                       autoFire_, autoFireRadiusPx_, autoFireBurstMs_,
                                       getExecutableDir() / "recoil",
                                       settingsFilePath(), [this](const QString &m) { logMessage(m); },
                                       [this]() { return readWeaponName(); }, weaponSec);
        recoilPanel_->setNotify([this](const QString &name, bool applied) {
            showNotice(applied ? QString("La courbe de \"%1\" est appliquée").arg(name)
                               : QString("Aucune courbe pour \"%1\"").arg(name));
        });
        recoilPanel_->setGuide([this](const QString &text, int ms) { showGuide(text, ms); });
        weaponLay->addWidget(recoilPanel_);
        recoilPanel_->setAimHandler(
            [this](const QString &name, const WeaponStore::Aim *aim) {
                const double gain = (aim && aim->gain > 0.0) ? aim->gain : defaultAim_.gain;
                setTrackingGain(gain, false);
                if (aimScopeLbl_) {
                    aimScopeLbl_->setText(name.isEmpty() ? QString("Vitesse : réglages généraux")
                                                         : "Vitesse propre à : " + name);
                }
            },
            [this]() { return liveAim(); });

        // ─── Onglet Écran ───
        QWidget *screenSec = screenTab->parentWidget();

        overlayCheckBox_ = new ToggleSwitch("", screenSec);
        overlayCheckBox_->setAccessibleName("Activer l'overlay");
        overlayCheckBox_->setChecked(showOverlays_.load());
        overlayCheckBox_->setFocusPolicy(Qt::NoFocus);
        QObject::connect(overlayCheckBox_, &QCheckBox::toggled, this, [this](bool checked) {
            showOverlays_.store(checked);
            overlayDirty_ = true;
            dispCv_.notify_one();
            saveSettings();
            logMessage(QString("[Aim] Overlay : %1").arg(checked ? "ON" : "OFF"));
        });
        auto *overlayLay = ui::card("Cadres de détection", screenTab, overlayCheckBox_);

        auto *enemyOverlayCheck = new ToggleSwitch("Ennemis", screenSec);
        enemyOverlayCheck->setChecked(aimOverlayCfg_.showEnemies);
        enemyOverlayCheck->setFocusPolicy(Qt::NoFocus);
        QObject::connect(enemyOverlayCheck, &QCheckBox::toggled, this, [this](bool checked) {
            {
                std::lock_guard<std::mutex> lk(aimOverlayMutex_);
                aimOverlayCfg_.showEnemies = checked;
            }
            overlayDirty_ = true;
            dispCv_.notify_one();
            saveSettings();
            logMessage(QString("[Aim] Overlay ennemis : %1").arg(checked ? "ON" : "OFF"));
        });
        overlayLay->addWidget(enemyOverlayCheck);

        auto *allyOverlayCheck = new ToggleSwitch("Alliés", screenSec);
        allyOverlayCheck->setChecked(aimOverlayCfg_.showAllies);
        allyOverlayCheck->setFocusPolicy(Qt::NoFocus);
        QObject::connect(allyOverlayCheck, &QCheckBox::toggled, this, [this](bool checked) {
            {
                std::lock_guard<std::mutex> lk(aimOverlayMutex_);
                aimOverlayCfg_.showAllies = checked;
            }
            overlayDirty_ = true;
            dispCv_.notify_one();
            saveSettings();
            logMessage(QString("[Aim] Overlay allies : %1").arg(checked ? "ON" : "OFF"));
        });
        overlayLay->addWidget(allyOverlayCheck);

        auto *genericBodyCheck = new ToggleSwitch("Cadre des personnes", screenSec);
        genericBodyCheck->setChecked(aimOverlayCfg_.showGenericBody);
        genericBodyCheck->setFocusPolicy(Qt::NoFocus);
        QObject::connect(genericBodyCheck, &QCheckBox::toggled, this, [this](bool checked) {
            {
                std::lock_guard<std::mutex> lk(aimOverlayMutex_);
                aimOverlayCfg_.showGenericBody = checked;
            }
            overlayDirty_ = true;
            dispCv_.notify_one();
            saveSettings();
            logMessage(QString("[Aim] Cadre generique personne : %1").arg(checked ? "ON" : "OFF"));
        });
        overlayLay->addWidget(genericBodyCheck);

        // Arrondi des coins des box de détection (0..30 px)
        auto *boxRadHdr = new QHBoxLayout();
        auto *boxRadLbl = new QLabel("Arrondi des cadres", screenSec);
        boxRadLbl->setObjectName("muted");
        auto *boxRadValLbl = new QLabel(QString("%1 px").arg(aimOverlayCfg_.boxRadiusPx), screenSec);
        boxRadValLbl->setObjectName("value");
        boxRadHdr->addWidget(boxRadLbl);
        boxRadHdr->addStretch(1);
        boxRadHdr->addWidget(boxRadValLbl);
        overlayLay->addLayout(boxRadHdr);

        auto *boxRadSlider = new QSlider(Qt::Horizontal, screenSec);
        boxRadSlider->setRange(0, 30);
        boxRadSlider->setValue(aimOverlayCfg_.boxRadiusPx);
        boxRadSlider->setFocusPolicy(Qt::NoFocus);
        overlayLay->addWidget(boxRadSlider);

        QObject::connect(boxRadSlider, &QSlider::valueChanged, this, [this, boxRadValLbl](int val) {
            const int r = std::clamp(val, 0, 30);
            {
                std::lock_guard<std::mutex> lk(aimOverlayMutex_);
                aimOverlayCfg_.boxRadiusPx = r;
            }
            boxRadValLbl->setText(QString("%1 px").arg(r));
            overlayDirty_ = true;
            dispCv_.notify_one();
        });
        QObject::connect(boxRadSlider, &QSlider::sliderReleased, this, [this, boxRadSlider]() {
            saveSettings();
            logMessage(QString("[Aim] Arrondi des box : %1 px").arg(boxRadSlider->value()));
        });

        // ── Section 2 (CoD MW4) : CROSSHAIR CONFIGURATION ──
        auto *crossCheck = new ToggleSwitch("", screenSec);
        crossCheck->setAccessibleName("Activer le crosshair");
        crossCheck->setChecked(crosshairCfg_.enabled);
        crossCheck->setFocusPolicy(Qt::NoFocus);
        auto *crossLay = ui::card("Viseur", screenTab, crossCheck);

        // Style de crosshair
        auto *styleLbl = new QLabel("Style", screenSec);
        styleLbl->setObjectName("muted");
        crossLay->addWidget(styleLbl);

        auto *styleCombo = new QComboBox(screenSec);
        styleCombo->setFocusPolicy(Qt::NoFocus);
        styleCombo->addItems({"Croix (+)", "Croix ouverte", "Point", "Cercle", "Croix + Cercle"});
        styleCombo->setCurrentIndex(crosshairCfg_.style);
        crossLay->addWidget(styleCombo);

        // Couleur du crosshair (palette rapide + sélecteur libre)
        auto *colorHdr = new QHBoxLayout();
        auto *colorLbl = new QLabel("Couleur", screenSec);
        colorLbl->setObjectName("muted");
        auto *colorPreview = new QLabel(screenSec);
        colorPreview->setFixedSize(22, 14);
        auto updateColorPreview = [colorPreview](const QColor &c) {
            colorPreview->setStyleSheet(
                QString("background-color: %1; border: 1px solid #cbd5e1; border-radius: 3px;").arg(c.name()));
        };
        updateColorPreview(crosshairCfg_.color);
        colorHdr->addWidget(colorLbl);
        colorHdr->addStretch(1);
        colorHdr->addWidget(colorPreview);
        crossLay->addLayout(colorHdr);

        auto *swatchRow = new QHBoxLayout();
        swatchRow->setSpacing(6);
        const std::array<QColor, 6> presets = {
            QColor(0, 255, 90),   // Vert
            QColor(0, 220, 255),  // Cyan
            QColor(255, 42, 42),  // Rouge
            QColor(255, 230, 0),  // Jaune
            QColor(255, 255, 255),// Blanc
            QColor(255, 51, 204)  // Magenta
        };
        auto applyCrosshairColor = [this, updateColorPreview](const QColor &c) {
            if (!c.isValid()) return;
            {
                std::lock_guard<std::mutex> lk(crosshairMutex_);
                crosshairCfg_.color = c;
            }
            updateColorPreview(c);
            overlayDirty_ = true;
            dispCv_.notify_one();
            logMessage(QString("[Crosshair] Couleur : %1").arg(c.name().toUpper()));
        };
        for (const QColor &pc : presets) {
            auto *sw = new QPushButton(screenSec);
            sw->setFixedSize(22, 22);
            sw->setFocusPolicy(Qt::NoFocus);
            sw->setCursor(Qt::PointingHandCursor);
            sw->setStyleSheet(QString(
                "QPushButton { background-color: %1; border: 2px solid #1a2130; border-radius: 11px; padding: 0; }"
                "QPushButton:hover { border: 2px solid #ffffff; }").arg(pc.name()));
            QObject::connect(sw, &QPushButton::clicked, this, [applyCrosshairColor, pc]() {
                applyCrosshairColor(pc);
            });
            swatchRow->addWidget(sw);
        }
        auto *pickColorBtn = new QPushButton("...", screenSec);
        pickColorBtn->setObjectName("clearBtn");
        pickColorBtn->setFixedHeight(22);
        pickColorBtn->setFocusPolicy(Qt::NoFocus);
        pickColorBtn->setToolTip("Choisir une couleur personnalisee");
        QObject::connect(pickColorBtn, &QPushButton::clicked, this, [this, applyCrosshairColor]() {
            QColor cur;
            {
                std::lock_guard<std::mutex> lk(crosshairMutex_);
                cur = crosshairCfg_.color;
            }
            const QColor chosen = QColorDialog::getColor(cur, this, "Couleur du crosshair");
            if (chosen.isValid()) applyCrosshairColor(chosen);
        });
        swatchRow->addStretch(1);
        swatchRow->addWidget(pickColorBtn);
        crossLay->addLayout(swatchRow);

        // Taille du crosshair
        auto *sizeHdr = new QHBoxLayout();
        auto *sizeLbl = new QLabel("Taille", screenSec);
        sizeLbl->setObjectName("muted");
        auto *sizeValLbl = new QLabel(QString("%1 px").arg(crosshairCfg_.sizePx), screenSec);
        sizeValLbl->setObjectName("value");
        sizeHdr->addWidget(sizeLbl);
        sizeHdr->addStretch(1);
        sizeHdr->addWidget(sizeValLbl);
        crossLay->addLayout(sizeHdr);

        auto *sizeSlider = new QSlider(Qt::Horizontal, screenSec);
        sizeSlider->setRange(4, 40);
        sizeSlider->setValue(crosshairCfg_.sizePx);
        sizeSlider->setFocusPolicy(Qt::NoFocus);
        crossLay->addWidget(sizeSlider);

        // Épaisseur du trait
        auto *thickHdr = new QHBoxLayout();
        auto *thickLbl = new QLabel("Épaisseur du trait", screenSec);
        thickLbl->setObjectName("muted");
        auto *thickValLbl = new QLabel(QString("%1 px").arg(crosshairCfg_.thicknessPx), screenSec);
        thickValLbl->setObjectName("value");
        thickHdr->addWidget(thickLbl);
        thickHdr->addStretch(1);
        thickHdr->addWidget(thickValLbl);
        crossLay->addLayout(thickHdr);

        auto *thickSlider = new QSlider(Qt::Horizontal, screenSec);
        thickSlider->setRange(1, 6);
        thickSlider->setValue(crosshairCfg_.thicknessPx);
        thickSlider->setFocusPolicy(Qt::NoFocus);
        crossLay->addWidget(thickSlider);

        // Connexions temps réel Crosshair -> D3D11
        QObject::connect(crossCheck, &QCheckBox::toggled, this, [this](bool checked) {
            {
                std::lock_guard<std::mutex> lk(crosshairMutex_);
                crosshairCfg_.enabled = checked;
            }
            overlayDirty_ = true;
            dispCv_.notify_one();
            logMessage(QString("[Crosshair] %1").arg(checked ? "ACTIVE" : "DESACTIVE"));
        });
        QObject::connect(styleCombo, qOverload<int>(&QComboBox::currentIndexChanged), this, [this, styleCombo](int idx) {
            {
                std::lock_guard<std::mutex> lk(crosshairMutex_);
                crosshairCfg_.style = idx;
            }
            overlayDirty_ = true;
            dispCv_.notify_one();
            logMessage(QString("[Crosshair] Style : %1").arg(styleCombo->itemText(idx)));
        });
        QObject::connect(sizeSlider, &QSlider::valueChanged, this, [this, sizeValLbl](int val) {
            {
                std::lock_guard<std::mutex> lk(crosshairMutex_);
                crosshairCfg_.sizePx = val;
            }
            sizeValLbl->setText(QString("%1 px").arg(val));
            overlayDirty_ = true;
            dispCv_.notify_one();
        });
        QObject::connect(thickSlider, &QSlider::valueChanged, this, [this, thickValLbl](int val) {
            {
                std::lock_guard<std::mutex> lk(crosshairMutex_);
                crosshairCfg_.thicknessPx = val;
            }
            thickValLbl->setText(QString("%1 px").arg(val));
            overlayDirty_ = true;
            dispCv_.notify_one();
        });

        // ── Section 3 (CoD MW4) : AFFICHAGE (FPS / vitesse cam / couleur / taille / position) ──
        auto *dispLay = ui::card("Informations", screenTab);

        auto *fpsCheck = new ToggleSwitch("Afficher les FPS", screenSec);
        fpsCheck->setChecked(displayCfg_.showFps);
        fpsCheck->setFocusPolicy(Qt::NoFocus);
        dispLay->addWidget(fpsCheck);

        auto *camCheck = new ToggleSwitch("Afficher la vitesse cam", screenSec);
        camCheck->setChecked(displayCfg_.showCamFps);
        camCheck->setFocusPolicy(Qt::NoFocus);
        dispLay->addWidget(camCheck);

        // Position à l'écran
        auto *posLbl = new QLabel("Position à l'écran", screenSec);
        posLbl->setObjectName("muted");
        dispLay->addWidget(posLbl);

        auto *posCombo = new QComboBox(screenSec);
        posCombo->setFocusPolicy(Qt::NoFocus);
        posCombo->addItems({"Haut-Gauche", "Haut-Centre", "Haut-Droite", "Bas-Gauche", "Bas-Centre", "Bas-Droite"});
        posCombo->setCurrentIndex(displayCfg_.position);
        dispLay->addWidget(posCombo);

        // Couleur du texte Affichage
        auto *dispColHdr = new QHBoxLayout();
        auto *dispColLbl = new QLabel("Couleur", screenSec);
        dispColLbl->setObjectName("muted");
        auto *dispColPreview = new QLabel(screenSec);
        dispColPreview->setFixedSize(22, 14);
        auto updateDispColorPreview = [dispColPreview](const QColor &c) {
            dispColPreview->setStyleSheet(
                QString("background-color: %1; border: 1px solid #cbd5e1; border-radius: 3px;").arg(c.name()));
        };
        updateDispColorPreview(displayCfg_.color);
        dispColHdr->addWidget(dispColLbl);
        dispColHdr->addStretch(1);
        dispColHdr->addWidget(dispColPreview);
        dispLay->addLayout(dispColHdr);

        auto *dispSwatchRow = new QHBoxLayout();
        dispSwatchRow->setSpacing(6);
        const std::array<QColor, 6> dispPresets = {
            QColor(0, 255, 130),  // Vert néon
            QColor(255, 255, 255),// Blanc
            QColor(0, 220, 255),  // Cyan
            QColor(255, 215, 0),  // Jaune / Or
            QColor(255, 120, 30), // Orange
            QColor(255, 65, 65)   // Rouge
        };
        auto applyDispColor = [this, updateDispColorPreview](const QColor &c) {
            if (!c.isValid()) return;
            displayCfg_.color = c;
            updateDispColorPreview(c);
            lastHudKey_.clear();
            refreshHudTexture();
            logMessage(QString("[Affichage] Couleur : %1").arg(c.name().toUpper()));
        };
        for (const QColor &pc : dispPresets) {
            auto *sw = new QPushButton(screenSec);
            sw->setFixedSize(22, 22);
            sw->setFocusPolicy(Qt::NoFocus);
            sw->setCursor(Qt::PointingHandCursor);
            sw->setStyleSheet(QString(
                "QPushButton { background-color: %1; border: 2px solid #1a2130; border-radius: 11px; padding: 0; }"
                "QPushButton:hover { border: 2px solid #ffffff; }").arg(pc.name()));
            QObject::connect(sw, &QPushButton::clicked, this, [applyDispColor, pc]() {
                applyDispColor(pc);
            });
            dispSwatchRow->addWidget(sw);
        }
        auto *dispPickBtn = new QPushButton("...", screenSec);
        dispPickBtn->setObjectName("clearBtn");
        dispPickBtn->setFixedHeight(22);
        dispPickBtn->setFocusPolicy(Qt::NoFocus);
        dispPickBtn->setToolTip("Choisir une couleur personnalisee");
        QObject::connect(dispPickBtn, &QPushButton::clicked, this, [this, applyDispColor]() {
            const QColor chosen = QColorDialog::getColor(displayCfg_.color, this, "Couleur de l'affichage");
            if (chosen.isValid()) applyDispColor(chosen);
        });
        dispSwatchRow->addStretch(1);
        dispSwatchRow->addWidget(dispPickBtn);
        dispLay->addLayout(dispSwatchRow);

        // Taille du texte
        auto *dispSizeHdr = new QHBoxLayout();
        auto *dispSizeLbl = new QLabel("Taille du texte", screenSec);
        dispSizeLbl->setObjectName("muted");
        auto *dispSizeValLbl = new QLabel(QString("%1 px").arg(displayCfg_.fontSizePx), screenSec);
        dispSizeValLbl->setObjectName("value");
        dispSizeHdr->addWidget(dispSizeLbl);
        dispSizeHdr->addStretch(1);
        dispSizeHdr->addWidget(dispSizeValLbl);
        dispLay->addLayout(dispSizeHdr);

        auto *dispSizeSlider = new QSlider(Qt::Horizontal, screenSec);
        dispSizeSlider->setRange(10, 32);
        dispSizeSlider->setValue(displayCfg_.fontSizePx);
        dispSizeSlider->setFocusPolicy(Qt::NoFocus);
        dispLay->addWidget(dispSizeSlider);

        QObject::connect(fpsCheck, &QCheckBox::toggled, this, [this](bool checked) {
            displayCfg_.showFps = checked;
            lastHudKey_.clear();
            refreshHudTexture();
            logMessage(QString("[Affichage] FPS : %1").arg(checked ? "ON" : "OFF"));
        });
        QObject::connect(camCheck, &QCheckBox::toggled, this, [this](bool checked) {
            displayCfg_.showCamFps = checked;
            lastHudKey_.clear();
            refreshHudTexture();
            logMessage(QString("[Affichage] Vitesse cam : %1").arg(checked ? "ON" : "OFF"));
        });
        QObject::connect(posCombo, qOverload<int>(&QComboBox::currentIndexChanged), this, [this, posCombo](int idx) {
            displayCfg_.position = idx;
            hudPositionAtomic_.store(idx);
            overlayDirty_ = true;
            dispCv_.notify_one();
            logMessage(QString("[Affichage] Position : %1").arg(posCombo->itemText(idx)));
        });
        QObject::connect(dispSizeSlider, &QSlider::valueChanged, this, [this, dispSizeValLbl](int val) {
            displayCfg_.fontSizePx = val;
            dispSizeValLbl->setText(QString("%1 px").arg(val));
            lastHudKey_.clear();
            refreshHudTexture();
        });

        noticeTimer_ = new QTimer(this);
        noticeTimer_->setSingleShot(true);
        QObject::connect(noticeTimer_, &QTimer::timeout, this, [this]() {
            noticeVisible_ = false;
            overlayDirty_ = true;
            dispCv_.notify_one();
        });
        reloadOffTimer_ = new QTimer(this);
        reloadOffTimer_->setSingleShot(true);
        QObject::connect(reloadOffTimer_, &QTimer::timeout, this, [this]() { hideReload(); });
        auto *reloadTimer = new QTimer(this);
        QObject::connect(reloadTimer, &QTimer::timeout, this, [this]() { updateReload(); });
        reloadTimer->start(50);
        auto *noticePanel = new NoticePanel(
            settingsFilePath(),
            [this](const NoticeConfig &cfg) {
                // Taille ou hauteur du RELOAD modifiée : aperçu immédiat (pas au premier chargement)
                const bool reloadMoved = noticeLoaded_ && (cfg.reloadSize != noticeCfg_.reloadSize ||
                                                           cfg.reloadY != noticeCfg_.reloadY);
                noticeLoaded_ = true;
                noticeCfg_ = cfg;
                zoneX_ = cfg.zoneX;
                zoneY_ = cfg.zoneY;
                zoneW_ = cfg.zoneW;
                showZone_ = cfg.showZone;
                if (!cfg.enabled) noticeVisible_ = false;
                if (!cfg.reload) reloadVisible_ = false;
                if (!cfg.reload || !cfg.autoReload) {
                    autoReloadSignal_.store(false);
                    autoReloadWasLow_ = false;
                }
                noticePosition_ = cfg.position;
                weaponOcr_.setZone(cfg.zoneX, cfg.zoneY, cfg.zoneW);
                recoilRecorder_.setNameZone(cfg.zoneX, cfg.zoneY);
                overlayDirty_ = true;
                dispCv_.notify_one();
                if (reloadMoved) showReload(1500);
            },
            [this]() { showNotice("La courbe de \"TEST\" est appliquée"); },
            [this]() { return readWeaponName(); }, [this]() { return ammoSeen_.load(); },
            [this]() { forgetMagSizes(); }, screenSec);
        auto *alertTitle = new QLabel("ALERTES", screenSec);
        alertTitle->setObjectName("sectionTitle");
        screenTab->addWidget(alertTitle);
        ui::card("Style des messages", screenTab)->addWidget(noticePanel);
        ui::card("Message d'arme", screenTab, noticePanel->messageSwitch())->addWidget(noticePanel->messageBox());
        ui::card("Alerte RELOAD", screenTab, noticePanel->reloadSwitch())->addWidget(noticePanel->reloadBox());

        auto *gpsPanel = new GpsPanel(
            settingsFilePath(),
            [this](const GpsConfig &cfg) {
                const bool change = cfg.actif != gps_.actif.load();
                gpsCfg_ = cfg;
                gps_.actif.store(cfg.actif);
                gps_.zoneX.store(cfg.x);
                gps_.zoneY.store(cfg.y);
                gps_.zoneTaille.store(cfg.taille);
                gps_.tracer.store(cfg.trace);
                gps_.montrerCadre.store(cfg.cadre);
                gpsX_.store(cfg.posX);
                gpsY_.store(cfg.posY);
                gpsRedessiner_ = true;
                overlayDirty_ = true;
                dispCv_.notify_one();
                if (change && gpsPret_) logMessage(QString("[GPS] %1").arg(cfg.actif ? "ACTIVE" : "DESACTIVE"));
                gpsPret_ = true;
            },
            [this]() { gpsEssaiJusqua_ = std::chrono::steady_clock::now() + std::chrono::seconds(3); },
            screenTab->parentWidget());
        ui::card("GPS mini-carte", screenTab, gpsPanel->titleSwitch())->addWidget(gpsPanel);
        auto *gpsTimer = new QTimer(this);
        QObject::connect(gpsTimer, &QTimer::timeout, this, [this]() { refreshGps(); });
        gpsTimer->start(100);

        auto *temoinsCheck = new ToggleSwitch("", this);
        temoinsCheck->setAccessibleName("Témoins des fonctions");
        temoinsCheck->setChecked(temoinsOn_);
        temoinsCheck->setFocusPolicy(Qt::NoFocus);
        auto *temoinsLay = ui::card("Témoins des fonctions", screenTab, temoinsCheck);
        auto *temoinsPos = new QComboBox(this);
        temoinsPos->setFocusPolicy(Qt::NoFocus);
        temoinsPos->addItems({"Haut-Gauche", "Haut-Centre", "Haut-Droite", "Bas-Gauche", "Bas-Centre", "Bas-Droite"});
        temoinsPos->setCurrentIndex(temoinsPosition_.load());
        temoinsLay->addWidget(temoinsPos);
        auto *temoinsAide = new QLabel("Légende des pictogrammes : onglet État.", this);
        temoinsAide->setObjectName("muted");
        temoinsAide->setWordWrap(true);
        temoinsLay->addWidget(temoinsAide);
        QObject::connect(temoinsCheck, &QCheckBox::toggled, this, [this](bool v) {
            temoinsOn_ = v;
            saveSettings();
        });
        QObject::connect(temoinsPos, qOverload<int>(&QComboBox::currentIndexChanged), this, [this](int v) {
            temoinsPosition_.store(v);
            overlayDirty_ = true;
            dispCv_.notify_one();
            saveSettings();
        });
        auto *temoinsTimer = new QTimer(this);
        QObject::connect(temoinsTimer, &QTimer::timeout, this, [this]() { refreshTemoins(); });
        temoinsTimer->start(50);

        // ─── Onglet État : lecture rapide de toutes les options ───
        const auto oui = [](bool v) { return v ? QString("oui") : QString(); };
        const auto couleurTemoins = [this]() { return noticeCfg_.color; };
        new etat::Carte("Automatismes", etatTab, {
            {temoins::TirAuto, "Tir auto (arme en main)", [this, oui] { return oui(autoFire_.load()); }},
            {temoins::Couteau, "Couteau auto", [this] {
                 if (!autoMeleeEnabled_.load()) return QString();
                 return autoMeleeRequireAds_.load() ? QString("avec L2") : QString("oui"); }},
            {temoins::Recharge, "Rechargement auto", [this] {
                 return noticeCfg_.reload && noticeCfg_.autoReload ? QString("à %1 %").arg(noticeCfg_.reloadPct) : QString(); }},
            {temoins::Strafe, "Strafe en duel", [this] {
                 return autoStrafe_.load() ? QString("%1 %").arg(strafeForce_.load()) : QString(); }},
            {temoins::Changement, "Changement d'arme", [this] {
                 return autoSwitch_.load() ? QString("≤ %1 balles").arg(switchAmmo_.load()) : QString(); }},
            {temoins::Posture, "Posture en duel", [this] {
                 const int pose = duelPose_.load();
                 return pose == 2 ? QString("Dropshot") : pose == 1 ? QString("Accroupi") : QString(); }},
            {temoins::Ping, "Ping ennemi", [this] {
                 return autoPing_.load() ? QString("%1 s").arg(pingDelai_.load()) : QString(); }},
            {temoins::Verrou, "Verrouillage collant", [this] {
                 return stickyLock_.load() ? QString("%1 %").arg(stickyForce_.load()) : QString(); }},
        }, couleurTemoins, this);
        new etat::Carte("Visée et armes", etatTab, {
            {-1, "Assistance à la visée", [this, oui] { return oui(trackingActif_.load()); }},
            {-1, "Soldats sans tag", [this, oui] { return oui(bodyFallbackAim_.load()); }},
            {-1, "Boost poursuite", [this, oui] { return oui(chaseBoostEnabled_.load()); }},
            {-1, "Suivre la taille du corps", [this, oui] { return oui(proportionalAim_.load()); }},
            {-1, "Variation du point visé", [this, oui] { return oui(randomAimEnabled_.load()); }},
            {-1, "Tir rapide (arme en main)", [this, oui] { return oui(rapidFire_.load()); }},
            {-1, "Anti-recul (arme en main)", [this, oui] {
                 return oui(recoilPct_.load() != 0.0 || recoilXPct_.load() != 0.0); }},
        }, couleurTemoins, this);
        new etat::Carte("Affichage", etatTab, {
            {-1, "GPS mini-carte", [this, oui] { return oui(gps_.actif.load()); }},
            {-1, "Cadres de détection", [this, oui] { return oui(showOverlays_.load()); }},
            {-1, "Message d'arme", [this, oui] { return oui(noticeCfg_.enabled); }},
            {-1, "Alerte RELOAD", [this, oui] { return oui(noticeCfg_.reload); }},
            {-1, "Témoins sur la vidéo", [this, oui] { return oui(temoinsOn_); }},
        }, couleurTemoins, this);
        etatTab->addStretch(1);
        ui::card("Rechargement", weaponTab)->addWidget(noticePanel->autoReloadBox());

        // Switch d'arme en duel : presque à sec face à un ennemi, on passe à l'autre arme au lieu de recharger
        auto *switchCheck = new ToggleSwitch("", weaponSec);
        switchCheck->setAccessibleName("Changer d'arme en duel");
        switchCheck->setChecked(autoSwitch_.load());
        switchCheck->setFocusPolicy(Qt::NoFocus);
        switchCheck->setToolTip("Ennemi vu, L2 ou R2 maintenu et chargeur presque vide : un appui sur Triangle / Y.\nLe rechargement automatique attend la fin du duel.");
        auto *switchLay = ui::card("Changer d'arme en duel", weaponTab, switchCheck);
        auto *switchLbl = new QLabel(QString("Balles restantes : %1 ou moins").arg(switchAmmo_.load()), weaponSec);
        switchLbl->setObjectName("muted");
        switchLay->addWidget(switchLbl);
        auto *switchSlider = new QSlider(Qt::Horizontal, weaponSec);
        switchSlider->setRange(0, 10);
        switchSlider->setValue(switchAmmo_.load());
        switchSlider->setFocusPolicy(Qt::NoFocus);
        switchSlider->setEnabled(autoSwitch_.load());
        switchLay->addWidget(switchSlider);
        QObject::connect(switchSlider, &QSlider::valueChanged, this, [this, switchSlider, switchLbl](int v) {
            switchAmmo_.store(v);
            switchLbl->setText(QString("Balles restantes : %1 ou moins").arg(v));
            if (!switchSlider->isSliderDown()) saveSettings();
        });
        QObject::connect(switchSlider, &QSlider::sliderReleased, this, [this]() { saveSettings(); });
        QObject::connect(switchCheck, &QCheckBox::toggled, this, [this, switchSlider](bool checked) {
            autoSwitch_.store(checked);
            switchSlider->setEnabled(checked);
            saveSettings();
            logMessage(QString("[Arme] Changement d'arme en duel : %1").arg(checked ? "ACTIVE" : "DESACTIVE"));
        });
        // Réglages faits une fois, repliés. La calibration du stick est globale, indépendante des armes.
        auto *hardwareLay = ui::fold("Réglage matériel", weaponTab);
        ui::card("Stick droit", hardwareLay)->addWidget(recoilPanel_->calibrationBox());
        ui::card("Lecture à l'écran", hardwareLay)->addWidget(noticePanel->zoneBox());
        noticePanel->refreshVisibility();
        screenTab->addStretch(1);
        weaponTab->addStretch(1);

        gameConfigStack_->addWidget(codTabs);

        // ══════ PAGE 1 : Fortnite (configuration dédiée indépendante de CoD) ══════
        auto *fnPage = new QWidget(gameConfigStack_);
        auto *fnLayout = new QVBoxLayout(fnPage);
        fnLayout->setContentsMargins(0, 2, 4, 4);
        fnLayout->setSpacing(10);

        auto *fnHdr = new QLabel("CONFIGURATION — FORTNITE", fnPage);
        fnHdr->setObjectName("sectionTitle");
        fnLayout->addWidget(fnHdr);

        auto *fnCard = new QFrame(fnPage);
        fnCard->setObjectName("card");
        auto *fnCardLay = new QVBoxLayout(fnCard);
        fnCardLay->setContentsMargins(12, 12, 12, 12);
        fnCardLay->setSpacing(6);
        auto *fnTitle = new QLabel("Profil Fortnite", fnCard);
        fnTitle->setStyleSheet("font-size: 13px; font-weight: 700; color: #f0f6fc; background: transparent;");
        auto *fnInfo = new QLabel(
            "La configuration, les modeles et la logique propres a Fortnite seront ajoutes ici.\n\n"
            "Les parametres de Call Of Duty - MW4 ne sont pas appliques lorsque Fortnite est selectionne.",
            fnCard);
        fnInfo->setWordWrap(true);
        fnInfo->setStyleSheet("color: #9aa4b2; font-size: 11px; background: transparent;");
        fnCardLay->addWidget(fnTitle);
        fnCardLay->addWidget(fnInfo);
        fnLayout->addWidget(fnCard);
        fnLayout->addStretch(1);
        gameConfigStack_->addWidget(fnPage);

        const auto placeSystemBox = [systemBox, systemTab, fnLayout](int idx) {
            if (idx == 0) systemTab->insertWidget(0, systemBox);
            else fnLayout->insertWidget(fnLayout->count() - 1, systemBox);
            systemBox->show();
        };
        placeSystemBox(initGameIdx);
        gameConfigStack_->setCurrentIndex(initGameIdx);
        QObject::connect(gameCombo_, qOverload<int>(&QComboBox::currentIndexChanged), this, [this, placeSystemBox](int idx) {
            if (idx < 0 || idx >= static_cast<int>(games_.size())) return;
            // différé : la liste des jeux est elle-même dans le bloc déplacé
            QTimer::singleShot(0, this, [placeSystemBox, idx]() { placeSystemBox(idx); });
            if (idx != 0 && testPreviewActive_.load()) {
                setTestPreviewMode(false);
            }
            activeGameIdx_.store(idx);
            applyTheme();
            gameReloadRequested_.store(true);
            if (gameConfigStack_ && idx < gameConfigStack_->count()) {
                gameConfigStack_->setCurrentIndex(idx);
            }
            overlayDirty_ = true;
            dispCv_.notify_one();
            capCv_.notify_one();
            logMessage(QString("[Jeu] Profil selectionne : %1").arg(games_[idx].displayName));
        });

        cfgRootLayout->addWidget(gameConfigStack_, 1);

        // 3) Panel de logs (bas, hauteur fixe non redimensionnable)
        logPanel_ = new QFrame(this);
        logPanel_->setObjectName("logPanel");
        logPanel_->setFixedHeight(160);
        auto *logLayout = new QVBoxLayout(logPanel_);
        logLayout->setContentsMargins(10, 8, 10, 8);
        logLayout->setSpacing(6);

        auto *logHeader = new QHBoxLayout();
        auto *logTitle = new QLabel("LOGS", logPanel_);
        logTitle->setObjectName("sectionTitle");
        auto *clearBtn = new QPushButton("Effacer", logPanel_);
        clearBtn->setObjectName("clearBtn");
        clearBtn->setFocusPolicy(Qt::NoFocus);
        logHeader->addWidget(logTitle);
        logHeader->addStretch(1);
        logHeader->addWidget(clearBtn);
        logLayout->addLayout(logHeader);

        logView_ = new QPlainTextEdit(logPanel_);
        logView_->setObjectName("logView");
        logView_->setReadOnly(true);
        logView_->setMaximumBlockCount(500);
        logView_->setFocusPolicy(Qt::NoFocus);
        logLayout->addWidget(logView_);

        QObject::connect(clearBtn, &QPushButton::clicked, this, [this]() {
            if (logView_) logView_->clear();
        });

        // Assemblage fixe (non redimensionnable à la main) : Haut = [Elgato / Test | Configuration], Bas = [Logs]
        auto *topRowWidget = new QWidget(this);
        auto *topRowLayout = new QHBoxLayout(topRowWidget);
        topRowLayout->setContentsMargins(0, 0, 0, 0);
        topRowLayout->setSpacing(0);
        topRowLayout->addWidget(leftStack_, 1);
        topRowLayout->addWidget(configPanel_, 0);

        auto *rootLayout = new QVBoxLayout(this);
        rootLayout->setContentsMargins(0, 0, 0, 0);
        rootLayout->setSpacing(0);
        rootLayout->addWidget(topRowWidget, 1);
        rootLayout->addWidget(logPanel_, 0);

        statusRecu_ = "Initialisation moteur IA...";
        badgeAllyImg_  = makeBadgeImage("ALLY",  QColor(0, 145, 235, 230));
        badgeEnemyImg_ = makeBadgeImage("ENEMY", QColor(220, 25, 25, 235));
        refreshCompatibleCaptureDevices(false);

        if (QScreen *scr = QGuiApplication::primaryScreen()) {
            logMessage(QString("[Display] Ecran principal: %1x%2 @ %3 Hz")
                           .arg(scr->size().width())
                           .arg(scr->size().height())
                           .arg(scr->refreshRate(), 0, 'f', 0));
        }

        // Rafraîchit la texture HUD (1280x28) + statut du panneau à 10 Hz sur le thread Qt
        auto *hudTimer = new QTimer(this);
        QObject::connect(hudTimer, &QTimer::timeout, this, [this]() {
            refreshHudTexture();
            refreshSidebarStatus();
            for (const auto &sync : uiSync_) sync();
        });
        hudTimer->start(100);

        refreshFavorite();

        lecteur_ = std::thread([this] { workerLoop(); });
        weaponNameThread_ = std::thread([this] { weaponNameLoop(); });
    }

    ~Fenetre() override {
        saveSettings();
        continuer_ = false;
        capCv_.notify_all();
        dispCv_.notify_all();
        if (renderThread_.joinable()) {
            renderThread_.join();
        }
        if (lecteur_.joinable()) {
            lecteur_.join();
        }
        if (weaponNameThread_.joinable()) {
            weaponNameThread_.join();
        }
        if (captureThread_.joinable()) {
            captureThread_.join();
        }
    }

protected:
    // Chaque raccourci laisse une trace : la touche appuyée et ce qu'elle a changé
    void logTouche(const char *touche, const QString &effet) {
        logMessage(QString("[Touche %1] %2").arg(QString::fromUtf8(touche), effet));
    }
    void logTouche(const char *touche, const char *effet) { logTouche(touche, QString::fromUtf8(effet)); }

    void keyPressEvent(QKeyEvent *e) override {
        // Touches 1, 2, 3, 4 de la rangée alphanumérique (compatible AZERTY sans Shift via nativeVirtualKey + QWERTY)
        if (!(e->modifiers() & Qt::KeypadModifier)) {
            const quint32 vk = e->nativeVirtualKey();
            if (vk == '1' || e->key() == Qt::Key_1 || e->key() == Qt::Key_Ampersand) {
                logTouche("1", "vue 1");
                applyViewProfile(1);
                return;
            }
            if (vk == '2' || e->key() == Qt::Key_2 || e->key() == Qt::Key_Eacute) {
                logTouche("2", "vue 2");
                applyViewProfile(2);
                return;
            }
            if (vk == '3' || e->key() == Qt::Key_3 || e->key() == Qt::Key_QuoteDbl) {
                logTouche("3", "vue 3");
                applyViewProfile(3);
                return;
            }
            if (vk == '4' || e->key() == Qt::Key_4 || e->key() == Qt::Key_Apostrophe) {
                logTouche("4", "vue 4");
                applyViewProfile(4);
                return;
            }
        }

        if (e->key() == Qt::Key_S && (e->modifiers() & Qt::ControlModifier)) {
            if (!e->isAutoRepeat()) {
                logTouche("Ctrl+S", "sauvegarde des réglages");
                saveFavorite();
            }
            return;
        }

        switch (e->key()) {
        case Qt::Key_Q:
            logTouche("Q", "fermeture");
            close();
            break;
        case Qt::Key_Escape:
            if (testPreviewActive_.load()) {
                logTouche("Échap", "image de test fermée");
                setTestPreviewMode(false);
            } else {
                logTouche("Échap", "fermeture");
                close();
            }
            break;
        case Qt::Key_H:
            showHud_ = !showHud_;
            logTouche("H", showHud_.load() ? "informations à l'écran : ACTIVEES" : "informations à l'écran : MASQUEES");
            refreshHudTexture();
            dispCv_.notify_one();
            break;
        case Qt::Key_V:
            vsync_ = !vsync_;
            dispCv_.notify_one();
            logTouche("V", QString("VSync : %1").arg(vsync_.load() ? "ON" : "OFF (DirectFlip/VRR)"));
            break;
        case Qt::Key_R: {
            const bool next = !showOverlays_.load();
            showOverlays_.store(next);
            if (overlayCheckBox_) {
                overlayCheckBox_->blockSignals(true);
                overlayCheckBox_->setChecked(next);
                overlayCheckBox_->blockSignals(false);
            }
            overlayDirty_ = true;
            dispCv_.notify_one();
            logTouche("R", QString("cadres de détection : %1").arg(next ? "ACTIVES" : "MASQUES"));
            break;
        }
        case Qt::Key_Z:
            roiActif_ = !roiActif_;
            logTouche("Z", QString("mode capture : %1").arg(roiActif_.load() ? "ROI 640" : "FULL"));
            break;
        case Qt::Key_G: {
            const bool next = !trackingActif_.load();
            trackingActif_.store(next);
            if (aimCheckBox_) {
                aimCheckBox_->blockSignals(true);
                aimCheckBox_->setChecked(next);
                aimCheckBox_->blockSignals(false);
            }
            logTouche("G", QString("assistance à la visée : %1").arg(next ? "ACTIVE" : "DESACTIVE"));
            break;
        }
        case Qt::Key_Up:
        case Qt::Key_Plus:
            logTouche("Haut / +", "tracking plus rapide");
            setTrackingGain(trackingGain_.load() + 0.15, true);
            break;
        case Qt::Key_Down:
        case Qt::Key_Minus:
            logTouche("Bas / -", "tracking moins rapide");
            setTrackingGain(trackingGain_.load() - 0.15, true);
            break;
        case Qt::Key_Right:
            logTouche("Droite", "point visé plus bas (+5 px)");
            setTagOffsets(int(std::round(tagOffsetXPx_.load())),
                          int(std::round(tagOffsetYPx_.load())) + 5,
                          true);
            break;
        case Qt::Key_Left:
            logTouche("Gauche", "point visé plus haut (-5 px)");
            setTagOffsets(int(std::round(tagOffsetXPx_.load())),
                          int(std::round(tagOffsetYPx_.load())) - 5,
                          true);
            break;
        case Qt::Key_T:
            if (!e->isAutoRepeat()) {
                const auto until = std::chrono::steady_clock::now() +
                                   std::chrono::milliseconds(kTestRotateDurationMs);
                const int64_t untilMs = std::chrono::duration_cast<std::chrono::milliseconds>(
                                            until.time_since_epoch())
                                            .count();
                testRotateUntilMs_.store(untilMs, std::memory_order_relaxed);
                capCv_.notify_one();
                logTouche("T", QString("test manette : rotation droite (+%1) pendant %2 s")
                               .arg(kTestRotateStick, 0, 'f', 0)
                               .arg(kTestRotateDurationMs / 1000.0, 0, 'f', 1));
            }
            break;
        default:
            QWidget::keyPressEvent(e);
        }
    }

private:
    static QString appDir() { return QString::fromStdString(getExecutableDir().u8string()); }

    // « Charger » n'est actif qu'après une première sauvegarde ; sa bulle en donne la date
    void refreshFavorite() {
        const bool saved = favorites::exists(appDir());
        loadFavBtn_->setEnabled(saved);
        loadFavBtn_->setToolTip(saved ? "Revenir aux réglages du " + favorites::savedAt(appDir())
                                      : QString("Rien de sauvé pour l'instant."));
    }

    void saveFavorite() {
        saveSettings();
        const bool ok = favorites::save(appDir());
        refreshFavorite();
        const QString message = ok ? "Meilleurs réglages sauvés" : "ERREUR : réglages non sauvés";
        logMessage("[Favoris] " + message);
        showNotice(message); // visible aussi sur la vidéo, en plein écran
        saveFavBtn_->setText(ok ? "✓ Sauvé" : "Échec");
        QTimer::singleShot(2000, this, [this]() { saveFavBtn_->setText("★ Sauver"); });
    }

    void loadFavorite() {
        const auto answer = QMessageBox::question(
            this, "Mes meilleurs réglages",
            "Remplacer les réglages actuels par ceux du " + favorites::savedAt(appDir()) +
                " ?\nL'application va redémarrer.");
        if (answer != QMessageBox::Yes) return;
        favorites::loadRequested() = true;
        close();
    }

    QString settingsFilePath() const {
        const auto p = getExecutableDir() / "VectorAim.ini";
        return QString::fromStdString(p.u8string());
    }

    // Clé du réglage de couleur du jeu sélectionné, et couleur par défaut de ce jeu
    QString themeKey() const {
        const int idx = activeGameIdx_.load();
        const QString id = idx >= 0 && idx < static_cast<int>(games_.size()) ? games_[idx].id : QString("default");
        return "theme/" + id;
    }

    void applyTheme() {
        const QString fallback = themeKey().endsWith("fortnite") ? "#a855f7" : "#38bdf8";
        const QColor c(QSettings(settingsFilePath(), QSettings::IniFormat).value(themeKey(), fallback).toString());
        ui::accent() = c.isValid() ? c : QColor(fallback);
        setStyleSheet(ui::styleSheet());
        for (QWidget *w : findChildren<QWidget *>()) w->update(); // les interrupteurs se redessinent
    }

    void setThemeColor(const QColor &c) {
        QSettings(settingsFilePath(), QSettings::IniFormat).setValue(themeKey(), c.name());
        applyTheme();
        logMessage(QString("[IHM] Couleur du thème : %1").arg(c.name().toUpper()));
    }

    void loadSettings() {
        QSettings s(settingsFilePath(), QSettings::IniFormat);

        // Crosshair
        crosshairCfg_.enabled     = s.value("crosshair/enabled", crosshairCfg_.enabled).toBool();
        crosshairCfg_.style       = std::clamp(s.value("crosshair/style", crosshairCfg_.style).toInt(), 0, 4);
        crosshairCfg_.sizePx      = std::clamp(s.value("crosshair/sizePx", crosshairCfg_.sizePx).toInt(), 4, 40);
        crosshairCfg_.thicknessPx = std::clamp(s.value("crosshair/thicknessPx", crosshairCfg_.thicknessPx).toInt(), 1, 6);
        {
            const QColor c(s.value("crosshair/color", crosshairCfg_.color.name()).toString());
            if (c.isValid()) crosshairCfg_.color = c;
        }

        // Affichage
        displayCfg_.showFps    = s.value("display/showFps", displayCfg_.showFps).toBool();
        displayCfg_.showCamFps = s.value("display/showCamFps", displayCfg_.showCamFps).toBool();
        displayCfg_.position   = std::clamp(s.value("display/position", displayCfg_.position).toInt(), 0, 5);
        displayCfg_.fontSizePx = std::clamp(s.value("display/fontSizePx", displayCfg_.fontSizePx).toInt(), 10, 32);
        hudPositionAtomic_.store(displayCfg_.position);
        {
            const QColor c(s.value("display/color", displayCfg_.color.name()).toString());
            if (c.isValid()) displayCfg_.color = c;
        }

        // Aim Configuration
        trackingActif_.store(s.value("aim/enabled", trackingActif_.load()).toBool());
        showOverlays_.store(s.value("aim/showOverlay", showOverlays_.load()).toBool());
        aimOverlayCfg_.showEnemies     = s.value("aim/showEnemies", aimOverlayCfg_.showEnemies).toBool();
        aimOverlayCfg_.showAllies      = s.value("aim/showAllies", aimOverlayCfg_.showAllies).toBool();
        aimOverlayCfg_.showGenericBody = s.value("aim/showGenericBody", aimOverlayCfg_.showGenericBody).toBool();
        aimOverlayCfg_.roiShape          = std::clamp(s.value("aim/roiShape", aimOverlayCfg_.roiShape).toInt(), 0, 1);
        aimOverlayCfg_.roiRadiusPx       = std::clamp(s.value("aim/roiRadiusPx", aimOverlayCfg_.roiRadiusPx).toInt(), 80, 500);
        aimOverlayCfg_.roiCornerRadiusPx = std::clamp(s.value("aim/roiCornerRadiusPx", aimOverlayCfg_.roiCornerRadiusPx).toInt(), 0, 120);
        aimOverlayCfg_.boxRadiusPx       = std::clamp(s.value("aim/boxRadiusPx", aimOverlayCfg_.boxRadiusPx).toInt(), 0, 30);
        roiShapeAtomic_.store(aimOverlayCfg_.roiShape);
        roiRadiusAtomic_.store(aimOverlayCfg_.roiRadiusPx);
        {
            const QColor c(s.value("aim/roiColor", aimOverlayCfg_.roiColor.name()).toString());
            if (c.isValid()) aimOverlayCfg_.roiColor = c;
        }
        trackingGain_.store(std::clamp(s.value("aim/gain", trackingGain_.load()).toDouble(), 0.25, 2.50));
        chaseBoostEnabled_.store(s.value("aim/chaseBoost", chaseBoostEnabled_.load()).toBool());
        bodyFallbackAim_.store(s.value("aim/bodyFallbackAim", bodyFallbackAim_.load()).toBool());
        autoMeleeEnabled_.store(s.value("aim/autoMelee", autoMeleeEnabled_.load()).toBool());
        autoMeleeHeightPct_.store(std::clamp(s.value("aim/autoMeleeHeightPct", autoMeleeHeightPct_.load()).toInt(), 25, 75));
        autoMeleeRequireAds_.store(s.value("aim/autoMeleeRequireAds", autoMeleeRequireAds_.load()).toBool());
        autoStrafe_.store(s.value("aim/autoStrafe", autoStrafe_.load()).toBool());
        strafeForce_.store(std::clamp(s.value("aim/strafeForce", strafeForce_.load()).toInt(), 30, 100));
        strafeMs_.store(std::clamp(s.value("aim/strafeMs", strafeMs_.load()).toInt(), 150, 800));
        autoSwitch_.store(s.value("aim/autoSwitch", autoSwitch_.load()).toBool());
        switchAmmo_.store(std::clamp(s.value("aim/switchAmmo", switchAmmo_.load()).toInt(), 0, 10));
        stickyLock_.store(s.value("aim/stickyLock", stickyLock_.load()).toBool());
        stickyForce_.store(std::clamp(s.value("aim/stickyForce", stickyForce_.load()).toInt(), 20, 90));
        temoinsOn_ = s.value("hud/temoins", temoinsOn_).toBool();
        temoinsPosition_.store(std::clamp(s.value("hud/temoinsPos", temoinsPosition_.load()).toInt(), 0, 5));
        autoPing_.store(s.value("aim/autoPing", autoPing_.load()).toBool());
        pingDelai_.store(std::clamp(s.value("aim/pingDelai", pingDelai_.load()).toInt(), 2, 10));
        duelPose_.store(std::clamp(s.value("aim/duelPose", duelPose_.load()).toInt(), 0, 2));
        dropMinPct_.store(std::clamp(s.value("aim/dropMinPct", dropMinPct_.load()).toInt(), 0, 70));
        dropMaxPct_.store(std::clamp(s.value("aim/dropMaxPct", dropMaxPct_.load()).toInt(), 20, 100));
        proportionalAim_.store(s.value("aim/proportional", proportionalAim_.load()).toBool());
        proportionalBeforeRandom_ = s.value("aim/proportionalBeforeRandom", false).toBool();
        aimBodyPct_.store(std::clamp(s.value("aim/bodyPct", aimBodyPct_.load()).toInt(), 0, 100));
        latencyMs_.store(std::clamp(s.value("aim/latencyMs", latencyMs_.load()).toInt(), 0, 150));
        tagOffsetXPx_.store(std::clamp(s.value("aim/offsetXPx", tagOffsetXPx_.load()).toDouble(), -100.0, 100.0));
        tagOffsetYPx_.store(std::clamp(s.value("aim/offsetYPx", tagOffsetYPx_.load()).toDouble(), -50.0, 150.0));
        randomAimEnabled_.store(s.value("aim/randomEnabled", randomAimEnabled_.load()).toBool());
        randomAimMode_.store(std::clamp(s.value("aim/randomMode", randomAimMode_.load()).toInt(), 0, 3));
        randomAimRadiusPx_.store(std::clamp(s.value("aim/randomRadiusPx", randomAimRadiusPx_.load()).toInt(), 4, 60));
        randomRectWidthPx_.store(std::clamp(s.value("aim/randomRectWidthPx", randomRectWidthPx_.load()).toInt(), 8, 160));
        randomRectHeightPx_.store(std::clamp(s.value("aim/randomRectHeightPx", randomRectHeightPx_.load()).toInt(), 8, 200));
        randomOffsetXPx_.store(std::clamp(s.value("aim/randomOffsetXPx", randomOffsetXPx_.load()).toDouble(), -100.0, 100.0));
        randomOffsetYPx_.store(std::clamp(s.value("aim/randomOffsetYPx", randomOffsetYPx_.load()).toDouble(), -50.0, 150.0));
        if (randomAimEnabled_.load() && proportionalAim_.load()) {
            proportionalBeforeRandom_ = true;
            proportionalAim_.store(false);
        }

        // Jeu
        const QString savedGameId = s.value("game/id", "").toString();
        int idx = 0;
        for (int i = 0; i < static_cast<int>(games_.size()); ++i) {
            if (games_[i].id == savedGameId) {
                idx = i;
                break;
            }
        }
        activeGameIdx_.store(idx);
    }

    void saveSettings() {
        QSettings s(settingsFilePath(), QSettings::IniFormat);

        {
            std::lock_guard<std::mutex> lk(crosshairMutex_);
            s.setValue("crosshair/enabled", crosshairCfg_.enabled);
            s.setValue("crosshair/style", crosshairCfg_.style);
            s.setValue("crosshair/sizePx", crosshairCfg_.sizePx);
            s.setValue("crosshair/thicknessPx", crosshairCfg_.thicknessPx);
            s.setValue("crosshair/color", crosshairCfg_.color.name());
        }

        s.setValue("display/showFps", displayCfg_.showFps);
        s.setValue("display/showCamFps", displayCfg_.showCamFps);
        s.setValue("display/position", displayCfg_.position);
        s.setValue("display/fontSizePx", displayCfg_.fontSizePx);
        s.setValue("display/color", displayCfg_.color.name());

        {
            std::lock_guard<std::mutex> lk(aimOverlayMutex_);
            s.setValue("aim/showEnemies", aimOverlayCfg_.showEnemies);
            s.setValue("aim/showAllies", aimOverlayCfg_.showAllies);
            s.setValue("aim/showGenericBody", aimOverlayCfg_.showGenericBody);
            s.setValue("aim/roiShape", aimOverlayCfg_.roiShape);
            s.setValue("aim/roiRadiusPx", aimOverlayCfg_.roiRadiusPx);
            s.setValue("aim/roiCornerRadiusPx", aimOverlayCfg_.roiCornerRadiusPx);
            s.setValue("aim/boxRadiusPx", aimOverlayCfg_.boxRadiusPx);
            s.setValue("aim/roiColor", aimOverlayCfg_.roiColor.name());
        }
        s.setValue("aim/enabled", trackingActif_.load());
        s.setValue("aim/showOverlay", showOverlays_.load());
        s.setValue("aim/gain", defaultAim_.gain);
        s.setValue("aim/chaseBoost", chaseBoostEnabled_.load());
        s.setValue("aim/bodyFallbackAim", bodyFallbackAim_.load());
        s.setValue("aim/autoMelee", autoMeleeEnabled_.load());
        s.setValue("aim/autoMeleeHeightPct", autoMeleeHeightPct_.load());
        s.setValue("aim/autoMeleeRequireAds", autoMeleeRequireAds_.load());
        s.setValue("aim/autoStrafe", autoStrafe_.load());
        s.setValue("aim/strafeForce", strafeForce_.load());
        s.setValue("aim/strafeMs", strafeMs_.load());
        s.setValue("aim/autoSwitch", autoSwitch_.load());
        s.setValue("aim/switchAmmo", switchAmmo_.load());
        s.setValue("aim/duelPose", duelPose_.load());
        s.setValue("aim/autoPing", autoPing_.load());
        s.setValue("hud/temoins", temoinsOn_);
        s.setValue("hud/temoinsPos", temoinsPosition_.load());
        s.setValue("aim/stickyLock", stickyLock_.load());
        s.setValue("aim/stickyForce", stickyForce_.load());
        s.setValue("aim/pingDelai", pingDelai_.load());
        s.setValue("aim/dropMinPct", dropMinPct_.load());
        s.setValue("aim/dropMaxPct", dropMaxPct_.load());
        s.setValue("aim/proportional", proportionalAim_.load());
        s.setValue("aim/proportionalBeforeRandom", proportionalBeforeRandom_);
        s.setValue("aim/bodyPct", aimBodyPct_.load());
        s.setValue("aim/latencyMs", latencyMs_.load());
        s.setValue("aim/offsetXPx", tagOffsetXPx_.load());
        s.setValue("aim/offsetYPx", tagOffsetYPx_.load());
        s.setValue("aim/randomEnabled", randomAimEnabled_.load());
        s.setValue("aim/randomMode", randomAimMode_.load());
        s.setValue("aim/randomRadiusPx", randomAimRadiusPx_.load());
        s.setValue("aim/randomRectWidthPx", randomRectWidthPx_.load());
        s.setValue("aim/randomRectHeightPx", randomRectHeightPx_.load());
        s.setValue("aim/randomOffsetXPx", randomOffsetXPx_.load());
        s.setValue("aim/randomOffsetYPx", randomOffsetYPx_.load());

        const int gIdx = activeGameIdx_.load();
        if (gIdx >= 0 && gIdx < static_cast<int>(games_.size())) {
            s.setValue("game/id", games_[gIdx].id);
        }
        s.sync();
    }

    void setTagOffsets(int xPx, int yPx, bool logIt) {
        const int cx = std::clamp(xPx, -100, 100);
        const int cy = std::clamp(yPx, -50, 150);
        tagOffsetXPx_.store(static_cast<double>(cx));
        tagOffsetYPx_.store(static_cast<double>(cy));
        if (offsetXSlider_ && offsetXSlider_->value() != cx) {
            offsetXSlider_->blockSignals(true);
            offsetXSlider_->setValue(cx);
            offsetXSlider_->blockSignals(false);
        }
        if (offsetYSlider_ && offsetYSlider_->value() != cy) {
            offsetYSlider_->blockSignals(true);
            offsetYSlider_->setValue(cy);
            offsetYSlider_->blockSignals(false);
        }
        if (offsetXValLbl_) {
            offsetXValLbl_->setText(QString("%1%2 px").arg(cx >= 0 ? "+" : "").arg(cx));
        }
        if (offsetYValLbl_) {
            offsetYValLbl_->setText(QString("%1%2 px").arg(cy >= 0 ? "+" : "").arg(cy));
        }
        if (aimPreview_) {
            aimPreview_->setOffset(cx, cy);
        }
        if (logIt) {
            saveSettings();
            logMessage(QString("[Aim] Accroche : X=%1%2 px, Y=%3%4 px")
                           .arg(cx >= 0 ? "+" : "").arg(cx)
                           .arg(cy >= 0 ? "+" : "").arg(cy));
        }
    }

    void setRandomZoneOffsets(int xPx, int yPx, bool logIt) {
        const int cx = std::clamp(xPx, -100, 100);
        const int cy = std::clamp(yPx, -50, 150);
        randomOffsetXPx_.store(static_cast<double>(cx));
        randomOffsetYPx_.store(static_cast<double>(cy));
        if (randOffXSlider_ && randOffXSlider_->value() != cx) {
            randOffXSlider_->blockSignals(true);
            randOffXSlider_->setValue(cx);
            randOffXSlider_->blockSignals(false);
        }
        if (randOffYSlider_ && randOffYSlider_->value() != cy) {
            randOffYSlider_->blockSignals(true);
            randOffYSlider_->setValue(cy);
            randOffYSlider_->blockSignals(false);
        }
        if (randOffXValLbl_) {
            randOffXValLbl_->setText(QString("%1%2 px").arg(cx >= 0 ? "+" : "").arg(cx));
        }
        if (randOffYValLbl_) {
            randOffYValLbl_->setText(QString("%1%2 px").arg(cy >= 0 ? "+" : "").arg(cy));
        }
        if (aimPreview_) {
            aimPreview_->setRandomZone(randomAimEnabled_.load(),
                                       randomAimMode_.load(),
                                       randomAimRadiusPx_.load(),
                                       randomRectWidthPx_.load(),
                                       randomRectHeightPx_.load(),
                                       cx, cy);
        }
        overlayDirty_ = true;
        dispCv_.notify_one();
        if (logIt) {
            saveSettings();
            logMessage(QString("[Aim] Zone aleatoire : X=%1%2 px, Y=%3%4 px")
                           .arg(cx >= 0 ? "+" : "").arg(cx)
                           .arg(cy >= 0 ? "+" : "").arg(cy));
        }
    }

    void setRandomRectSize(int wPx, int hPx, bool logIt) {
        const int cw = std::clamp(wPx, 8, 160);
        const int ch = std::clamp(hPx, 8, 200);
        randomRectWidthPx_.store(cw);
        randomRectHeightPx_.store(ch);
        if (randRectWSlider_ && randRectWSlider_->value() != cw) {
            randRectWSlider_->blockSignals(true);
            randRectWSlider_->setValue(cw);
            randRectWSlider_->blockSignals(false);
        }
        if (randRectHSlider_ && randRectHSlider_->value() != ch) {
            randRectHSlider_->blockSignals(true);
            randRectHSlider_->setValue(ch);
            randRectHSlider_->blockSignals(false);
        }
        if (randRectWValLbl_) {
            randRectWValLbl_->setText(QString("%1 px").arg(cw));
        }
        if (randRectHValLbl_) {
            randRectHValLbl_->setText(QString("%1 px").arg(ch));
        }
        if (aimPreview_) {
            aimPreview_->setRandomZone(randomAimEnabled_.load(),
                                       randomAimMode_.load(),
                                       randomAimRadiusPx_.load(),
                                       cw, ch,
                                       int(std::round(randomOffsetXPx_.load())),
                                       int(std::round(randomOffsetYPx_.load())));
        }
        overlayDirty_ = true;
        dispCv_.notify_one();
        if (logIt) {
            saveSettings();
            logMessage(QString("[Aim] Zone rectangulaire : %1x%2 px").arg(cw).arg(ch));
        }
    }

    WeaponStore::Aim liveAim() const {
        return {trackingGain_.load(), autoFire_.load(), autoFireRadiusPx_.load(), autoFireBurstMs_.load()};
    }

    // Vitesse ou tir automatique modifiés : enregistrés dans l'arme en main, sinon dans les réglages généraux
    void aimEdited() {
        if (recoilPanel_ && recoilPanel_->storeAim(liveAim())) return;
        defaultAim_ = liveAim();
        saveSettings();
    }

    void setTrackingGain(double gain, bool logIt) {
        const double g = std::clamp(gain, 0.25, 2.00);
        trackingGain_.store(g);
        const int sliderVal = int(std::round(g * 100.0));
        if (gainSlider_ && gainSlider_->value() != sliderVal) {
            gainSlider_->blockSignals(true);
            gainSlider_->setValue(sliderVal);
            gainSlider_->blockSignals(false);
        }
        if (gainValLbl_) {
            gainValLbl_->setText(QString("%1x").arg(g, 0, 'f', 2));
        }
        if (logIt) {
            aimEdited();
            logMessage(QString("[Aim] Vitesse tracking : %1x").arg(g, 0, 'f', 2));
        }
    }

    void setTestPreviewMode(bool enabled, bool focusRandom = false) {
        testPreviewActive_.store(enabled);
        if (leftStack_) {
            leftStack_->setCurrentIndex(enabled ? 1 : 0);
        }
        if (testPreviewBtn_) {
            if (testPreviewBtn_->isChecked() != enabled) {
                testPreviewBtn_->blockSignals(true);
                testPreviewBtn_->setChecked(enabled);
                testPreviewBtn_->blockSignals(false);
            }
            testPreviewBtn_->setText(enabled ? "Retour à la fenêtre de jeu" : "Image de test d'accroche");
        }
        if (randPreviewBtn_) {
            if (randPreviewBtn_->isChecked() != enabled) {
                randPreviewBtn_->blockSignals(true);
                randPreviewBtn_->setChecked(enabled);
                randPreviewBtn_->blockSignals(false);
            }
            randPreviewBtn_->setText(enabled ? "Retour à la fenêtre de jeu" : "Image de positionnement");
            randPreviewBtn_->setEnabled(randomAimEnabled_.load() || enabled);
        }
        if (enabled && aimPreview_) {
            aimPreview_->setRandomFocus(focusRandom);
            aimPreview_->setOffset(int(std::round(tagOffsetXPx_.load())), int(std::round(tagOffsetYPx_.load())));
            aimPreview_->setRandomZone(randomAimEnabled_.load(),
                                       randomAimMode_.load(),
                                       randomAimRadiusPx_.load(),
                                       randomRectWidthPx_.load(),
                                       randomRectHeightPx_.load(),
                                       int(std::round(randomOffsetXPx_.load())),
                                       int(std::round(randomOffsetYPx_.load())));
            aimPreview_->update();
        } else {
            overlayDirty_ = true;
            dispCv_.notify_one();
        }
        logMessage(enabled ? (focusRandom ? "[Aim] Mode image de positionnement (tir aleatoire) ACTIVE"
                                          : "[Aim] Mode image de test d'accroche ACTIVE")
                           : "[Aim] Retour a la fenetre de jeu");
    }

    // Sortie du plein écran : la fenêtre retrouve l'état qu'elle avait (agrandie ou non)
    void leaveFullScreen() {
        if (!isFullScreen()) return;
        if (wasMaximized_) showMaximized();
        else showNormal();
    }

    void applyViewProfile(int profile) {
        if (profile >= 1 && profile <= 3) {
            lastWindowedProfile_ = profile;
        }
        switch (profile) {
        case 1:
            leaveFullScreen();
            if (configPanel_) {
                configPanel_->setFixedWidth(kConfigPanelWidth);
                configPanel_->show();
            }
            if (logPanel_) {
                logPanel_->setFixedHeight(160);
                logPanel_->show();
            }
            logMessage("[IHM] Profil 1 : Tous les panels");
            break;
        case 2:
            leaveFullScreen();
            if (configPanel_) {
                configPanel_->setFixedWidth(kConfigPanelWidth);
                configPanel_->show();
            }
            if (logPanel_) logPanel_->hide();
            logMessage("[IHM] Profil 2 : Jeu + Configuration (sans logs)");
            break;
        case 3:
            leaveFullScreen();
            if (configPanel_) configPanel_->hide();
            if (logPanel_) logPanel_->hide();
            logMessage("[IHM] Profil 3 : Fenetre de jeu seule");
            break;
        case 4:
            if (configPanel_) configPanel_->hide();
            if (logPanel_) logPanel_->hide();
            if (!isFullScreen()) {
                wasMaximized_ = isMaximized();
                showFullScreen();
            }
            logMessage("[IHM] Profil 4 : Plein ecran");
            break;
        default:
            break;
        }
        dispCv_.notify_one();
    }

    void logMessage(const QString &msg) {
        const QString line = QString("[%1] %2").arg(QTime::currentTime().toString("HH:mm:ss"), msg);
        std::cerr << msg.toStdString() << "\n";
        if (!continuer_.load()) return;
        QMetaObject::invokeMethod(
            this,
            [this, line]() {
                if (logView_) {
                    logView_->appendPlainText(line);
                }
            },
            Qt::QueuedConnection);
    }

    void refreshCompatibleCaptureDevices(bool verboseLog) {
#ifdef _WIN32
        const auto devs = ElgatoMfCapture::listCompatibleDevices();
#else
        std::vector<CaptureDeviceInfo> devs;
#endif
        if (!captureCombo_) return;
        captureCombo_->blockSignals(true);
        captureCombo_->clear();
        if (devs.empty()) {
            captureCombo_->addItem("Aucune carte Elgato connectee", -1);
            captureCombo_->setEnabled(false);
            camIndex_.store(-1);
            captureConnectedAtomic_.store(false);
            if (verboseLog) {
                logMessage("[Acquisition] Aucune carte Elgato compatible detectee.");
            }
        } else {
            captureCombo_->setEnabled(true);
            int curWanted = camIndex_.load();
            int selPos = 0;
            for (int i = 0; i < static_cast<int>(devs.size()); ++i) {
                const QString label = QString::fromStdString(devs[i].name);
                captureCombo_->addItem(label, devs[i].mfIndex);
                if (devs[i].mfIndex == curWanted) selPos = i;
            }
            captureCombo_->setCurrentIndex(selPos);
            const int chosenMf = devs[selPos].mfIndex;
            const bool changed = (chosenMf != curWanted);
            camIndex_.store(chosenMf);
            if (changed && captureStartedAtomic_.load()) {
                camRestartRequested_.store(true);
            }
            if (verboseLog) {
                logMessage(QString("[Acquisition] %1 carte(s) Elgato detectee(s) : %2")
                               .arg(devs.size())
                               .arg(QString::fromStdString(devs[selPos].name)));
            }
        }
        captureCombo_->blockSignals(false);
    }

    void refreshSidebarStatus() {
        const int t2State = t2ConnectedAtomic_.load() ? 1 : 0;
        if (t2StatusLbl_ && t2State != lastUiT2State_) {
            lastUiT2State_ = t2State;
            const bool t2Ok = (t2State == 1);
            t2StatusLbl_->setText("● Titan Two");
            t2StatusLbl_->setToolTip(t2Ok ? "Connecté" : "Hors ligne");
            t2StatusLbl_->setStyleSheet(t2Ok ? "color: #4ade80;" : "color: #f87171;");
        }

        const bool capOk = captureConnectedAtomic_.load();
        QString capName;
        {
            std::lock_guard<std::mutex> lk(capInfoMutex_);
            capName = captureDeviceName_;
        }
        const QString capKey = QString("%1|%2").arg(capOk ? 1 : 0).arg(capName);
        if (capStatusLbl_ && capKey != lastUiCapKey_) {
            lastUiCapKey_ = capKey;
            const QString display = !capOk ? "Non connectée" : (capName.isEmpty() ? "Elgato" : capName);
            capStatusLbl_->setText("● Capture");
            capStatusLbl_->setToolTip(display);
            capStatusLbl_->setStyleSheet(capOk ? "color: #4ade80;" : "color: #f87171;");
        }
    }
    // Bande de pictogrammes : redessinée seulement quand une fonction change d'état (thread UI)
    void refreshTemoins() {
        int actives = 0, allumees = 0;
        if (temoinsOn_ && showHud_.load()) {
            const bool on[temoins::Nombre] = {
                autoFire_.load(), autoMeleeEnabled_.load(), noticeCfg_.reload && noticeCfg_.autoReload,
                autoStrafe_.load(), autoSwitch_.load(), duelPose_.load() != 0, autoPing_.load(), stickyLock_.load()};
            const int64_t now = temoins::maintenantMs();
            for (int f = 0; f < temoins::Nombre; ++f) {
                if (!on[f]) continue;
                actives |= 1 << f;
                if (now - temoinVu_[f].load() < 600) allumees |= 1 << f; // assez long pour être vu
            }
        }
        const bool allonge = duelPose_.load() == 2;
        const QString key = QString("%1|%2|%3|%4").arg(actives).arg(allumees).arg(allonge).arg(noticeCfg_.color.name());
        if (key == temoinsKey_) return;
        temoinsKey_ = key;
        QImage img = temoins::bande(actives, allumees, allonge, noticeCfg_.color);
        temoinsVisible_ = !img.isNull();
        if (temoinsVisible_) {
            std::lock_guard<std::mutex> lk(hudMutex_);
            temoinsImg_ = std::move(img);
            temoinsDirty_ = true;
        }
        overlayDirty_ = true;
        dispCv_.notify_one();
    }

    // Flèche du GPS mini-carte : redessinée quand la consigne change (thread UI)
    void refreshGps() {
        gps::Resultat res;
        const bool essai = std::chrono::steady_clock::now() < gpsEssaiJusqua_;
        if (essai) { // aperçu pour régler taille, couleurs et position
            res.valide = true;
            res.cote = 1;
            res.rues = 1;
        } else if (gps_.actif.load() && gpsCfg_.fleches && showHud_.load()) {
            res = gps_.lire();
        }
        if (res == gpsAffiche_ && !gpsRedessiner_) return;
        gpsRedessiner_ = false;
        gpsAffiche_ = res;
        gpsVisible_ = res.valide;
        if (res.valide) {
            std::lock_guard<std::mutex> lk(hudMutex_);
            gpsImg_ = gps::fleche(res, gpsCfg_.couleur, gpsCfg_.branche, gpsCfg_.echelle / 100.0);
            gpsCouleur_ = gpsCfg_.couleur;
            gpsDirty_ = true;
        }
        overlayDirty_ = true;
        dispCv_.notify_one();
    }

    void refreshHudTexture() {
        const bool anyEnabled = showHud_.load() && (displayCfg_.showFps || displayCfg_.showCamFps);
        hudVisibleAtomic_.store(anyEnabled);
        hudPositionAtomic_.store(displayCfg_.position);
        if (!anyEnabled) {
            if (!lastHudKey_.isEmpty()) {
                lastHudKey_.clear();
                overlayDirty_ = true;
                dispCv_.notify_one();
            }
            return;
        }

        QStringList lines;
        if (displayCfg_.showFps) {
            lines << QString("FPS : %1  (IA: %2)")
                         .arg(int(std::round(dispFps_.load())))
                         .arg(int(std::round(yoloFpsAtomic_.load())));
        }
        if (displayCfg_.showCamFps) {
            lines << QString("CAM : %1 FPS").arg(int(std::round(capFpsAtomic_.load())));
        }

        const QString key = lines.join("\n") + "|" + QString::number(displayCfg_.fontSizePx) + "|" + displayCfg_.color.name();
        if (key == lastHudKey_) return;
        lastHudKey_ = key;

        QFont font("Consolas");
        font.setPixelSize(displayCfg_.fontSizePx);
        font.setBold(true);
        const QFontMetrics fm(font);

        const int padX = std::max(10, displayCfg_.fontSizePx / 2 + 4);
        const int padY = std::max(6, displayCfg_.fontSizePx / 3 + 2);
        const int lineGap = std::max(2, displayCfg_.fontSizePx / 5);
        int maxW = 0;
        for (const QString &l : lines) {
            maxW = std::max(maxW, fm.horizontalAdvance(l));
        }
        const int lineH = fm.height();
        const int w = std::max(60, maxW + padX * 2);
        const int h = std::max(24, lineH * static_cast<int>(lines.size()) +
                                       lineGap * std::max(0, static_cast<int>(lines.size()) - 1) +
                                       padY * 2);

        QImage img(w, h, QImage::Format_ARGB32);
        img.fill(Qt::transparent);
        QPainter p(&img);
        p.setRenderHint(QPainter::Antialiasing, true);
        p.setRenderHint(QPainter::TextAntialiasing, true);
        p.setPen(QPen(QColor(255, 255, 255, 45), 1.0));
        p.setBrush(QColor(10, 14, 20, 180));
        p.drawRoundedRect(QRectF(0.5, 0.5, w - 1.0, h - 1.0), 6.0, 6.0);

        p.setFont(font);
        int y = padY;
        for (const QString &l : lines) {
            // Légère ombre pour la lisibilité sur fond clair en jeu
            p.setPen(QColor(0, 0, 0, 190));
            p.drawText(QRect(padX + 1, y + 1, maxW + 4, lineH), Qt::AlignVCenter | Qt::AlignLeft, l);
            p.setPen(displayCfg_.color);
            p.drawText(QRect(padX, y, maxW + 4, lineH), Qt::AlignVCenter | Qt::AlignLeft, l);
            y += lineH + lineGap;
        }
        p.end();

        {
            std::lock_guard<std::mutex> lk(hudMutex_);
            hudImg_ = std::move(img);
            hudDirty_ = true;
        }
        dispCv_.notify_one();
    }

    QString readWeaponName() {
        std::lock_guard<std::mutex> lk(weaponNameMutex_);
        return weaponName_;
    }

    // Lit le nom en continu hors du thread de l'interface (une lecture dure environ 50 ms)
    void weaponNameLoop() {
        const auto tessdata = getExecutableDir() / "tessdata";
        while (continuer_.load()) {
            const QString name = QString::fromStdString(weaponOcr_.read(tessdata));
            {
                std::lock_guard<std::mutex> lk(weaponNameMutex_);
                weaponName_ = name;
            }
            ammoSeen_.store(weaponOcr_.readAmmo(tessdata));
            std::this_thread::sleep_for(std::chrono::milliseconds(40));
        }
    }

    // Affiche « RELOAD » quand les munitions passent sous le seuil (thread UI). La taille du chargeur est le
    // plus grand nombre vu de façon stable avec l'arme en main.
    void updateReload() {
        const int ammo = ammoSeen_.load();
        const QString name = readWeaponName();
        const auto now = std::chrono::steady_clock::now();
        if (!name.isEmpty() && name != reloadWeapon_) { // nouvelle arme : l'ancien compte ne vaut plus
            reloadWeapon_ = name;
            weaponSince_ = now;
            ammoStable_ = ammoCandidate_ = -1;
            ammoConfirmed_.store(-1);
        }
        if (ammo >= 0 && (ammo != ammoCandidate_ || reloadWeapon_ != ammoCandidateWeapon_)) {
            ammoCandidate_ = ammo;
            ammoCandidateWeapon_ = reloadWeapon_;
            ammoSince_ = now;
        }
        // Deux lectures espacées avant d'y croire ; une seconde avant d'en faire la taille du chargeur
        if (ammo >= 0 && now - ammoSince_ >= std::chrono::milliseconds(150)) ammoStable_ = ammo;
        // Pour le changement d'arme : confirmation un peu plus longue, une fausse lecture ferait changer d'arme
        if (ammo >= 0 && now - ammoSince_ >= std::chrono::milliseconds(250)) ammoConfirmed_.store(ammo);
        // Taille mémorisée d'une session à l'autre, pour les armes enregistrées uniquement
        auto it = magSize_.find(reloadWeapon_);
        if (it == magSize_.end()) {
            const int saved = reloadWeapon_.isEmpty()
                                  ? 0
                                  : QSettings(settingsFilePath(), QSettings::IniFormat).value("chargeurs/" + reloadWeapon_).toInt();
            it = magSize_.emplace(reloadWeapon_, saved).first;
        }
        int &capacity = it->second;
        // Taille apprise seulement si le nom est lisible et l'arme établie : sinon les balles d'une autre arme
        // pourraient lui être attribuées
        if (!name.isEmpty() && now - weaponSince_ >= std::chrono::milliseconds(1500) && ammo > capacity &&
            now - ammoSince_ >= std::chrono::seconds(1)) {
            capacity = ammo;
            if (magStore_.contains(reloadWeapon_)) {
                QSettings(settingsFilePath(), QSettings::IniFormat).setValue("chargeurs/" + reloadWeapon_, capacity);
            }
        }

        const bool below = noticeCfg_.reload && !recoilRecorder_.active() && capacity > 0 && ammoStable_ >= 0 &&
                           ammoStable_ * 100 <= capacity * noticeCfg_.reloadPct;
        // Sous le seuil pendant 0,3 s avant d'y croire : écarte une lecture fausse d'un instant
        if (!below) belowSince_ = {};
        else if (belowSince_ == std::chrono::steady_clock::time_point{}) belowSince_ = now;
        const bool low = below && now - belowSince_ >= std::chrono::milliseconds(300);
        if (!low) reloadLowSince_ = {};
        else if (reloadLowSince_ == std::chrono::steady_clock::time_point{}) {
            reloadLowSince_ = now; // seuil tout juste atteint : un seul signal
            if (noticeCfg_.reloadSound) sound::play(noticeCfg_.soundKind, noticeCfg_.soundVolume);
        }

        bool show = false;
        if (low) {
            const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(now - reloadLowSince_).count();
            show = (noticeCfg_.reloadHold || elapsed < 3000) &&
                   (!noticeCfg_.reloadBlink || (elapsed / noticeCfg_.reloadBlinkMs) % 2 == 0);
        }
        if (show) {
            if (reloadVisible_) reloadOffTimer_->start(500);
            else showReload(500);
        } else if (reloadVisible_ && (low || reloadActive_)) { // phase éteinte ou fin ; un aperçu reste affiché
            hideReload();
        }
        reloadActive_ = low;

        // Auto-reload vers le GPC : actif uniquement si coché, compteur lisible et seuil atteint
        const bool autoRel = low && noticeCfg_.autoReload && ammo >= 0 && !stickCalibrator_.active();
        autoReloadSignal_.store(autoRel);
        if (autoRel && !autoReloadWasLow_) {
            logMessage(QString("[Reload] Seuil atteint (%1/%2) -> auto-reload envoye au GPC")
                           .arg(ammoStable_)
                           .arg(capacity));
        }
        autoReloadWasLow_ = autoRel;
    }

    // Le RELOAD a son propre emplacement : il s'affiche en même temps que les autres messages
    void forgetMagSizes() {
        magSize_.clear();
        QSettings(settingsFilePath(), QSettings::IniFormat).remove("chargeurs");
        logMessage("[Affichage] Tailles de chargeur oubliées");
    }

    void showReload(int ms) {
        QImage img = messageImage("RELOAD", noticeCfg_.reloadSize, noticeCfg_.opacity);
        {
            std::lock_guard<std::mutex> lk(hudMutex_);
            reloadImg_ = std::move(img);
        }
        reloadPosition_ = 1000 + noticeCfg_.reloadY;
        reloadDirty_ = true;
        reloadVisible_ = true;
        reloadOffTimer_->start(ms);
        overlayDirty_ = true;
        dispCv_.notify_one();
    }

    void hideReload() {
        reloadOffTimer_->stop();
        reloadVisible_ = false;
        overlayDirty_ = true;
        dispCv_.notify_one();
    }

    // Message au changement d'arme, selon les réglages d'affichage (thread UI)
    void showNotice(const QString &text) {
        if (noticeCfg_.enabled) showMessage(text, noticeCfg_.position, 22, noticeCfg_.opacity, 3000);
    }

    // Consigne au centre de la vidéo, toujours affichée ; ms = 0 efface
    void showGuide(const QString &text, int ms) {
        if (ms > 0) {
            showMessage(text, 6, 34, 100, ms);
        } else {
            noticeTimer_->stop();
            noticeVisible_ = false;
            overlayDirty_ = true;
            dispCv_.notify_one();
        }
    }

    QImage messageImage(const QString &text, int fontPx, int opacity) const {
        QFont font(noticeCfg_.font);
        font.setPixelSize(fontPx);
        font.setBold(true);
        const QFontMetrics fm(font);
        const int w = fm.horizontalAdvance(text) + fontPx * 2;
        const int h = fm.height() + fontPx;

        QImage img(w, h, QImage::Format_ARGB32);
        img.fill(Qt::transparent);
        QPainter p(&img);
        p.setRenderHint(QPainter::Antialiasing, true);
        p.setRenderHint(QPainter::TextAntialiasing, true);
        p.setOpacity(opacity / 100.0);
        p.setPen(Qt::NoPen);
        p.setBrush(QColor(10, 14, 20, 210));
        p.drawRoundedRect(QRectF(0, 0, w, h), 8.0, 8.0);
        p.setFont(font);
        p.setPen(noticeCfg_.color);
        p.drawText(img.rect(), Qt::AlignCenter, text);
        p.end();
        return img;
    }

    void showMessage(const QString &text, int position, int fontPx, int opacity, int ms) {
        QImage img = messageImage(text, fontPx, opacity);

        {
            std::lock_guard<std::mutex> lk(hudMutex_);
            noticeImg_ = std::move(img);
        }
        noticePosition_ = position;
        noticeDirty_ = true;
        noticeVisible_ = true;
        noticeTimer_->start(ms);
        overlayDirty_ = true;
        dispCv_.notify_one();
    }

    void annonce(const QString &msg) {
        std::lock_guard<std::mutex> verrou(mutex_);
        statusRecu_ = msg;
    }

    int pickFreeSlot() const {
        for (int i = 0; i < kRingSize; ++i) {
            if (i != latestIdx_ && i != dispSlot_ && i != workerSlot_) {
                return i;
            }
        }
        for (int i = 0; i < kRingSize; ++i) {
            if (i != dispSlot_ && i != workerSlot_) {
                return i;
            }
        }
        return 0;
    }

#ifdef _WIN32
    // Thread dédié Direct3D 11 Flip-Model : rendu natif 120 FPS (sur AMD Radeon iGPU si dispo) sans jamais toucher au thread Qt ni à la RTX 3070
    void renderLoop() {
        D3D11Renderer renderer;
        if (!renderer.init(hwnd_, pendingW_.load(), pendingH_.load(), gpuIndex_)) {
            logMessage("[D3D11] Echec initialisation Direct3D 11.");
            return;
        }
        logMessage(QString("[D3D11] GPU actif : %1 (DirectFlip=%2)")
                       .arg(QString::fromStdString(renderer.adapterName()))
                       .arg(renderer.allowsTearing() ? "OK" : "standard"));
        if (!badgeAllyImg_.isNull()) {
            renderer.uploadLabelBgra(0, badgeAllyImg_.constBits(), badgeAllyImg_.width(), badgeAllyImg_.height(),
                                     static_cast<int>(badgeAllyImg_.bytesPerLine()));
        }
        if (!badgeEnemyImg_.isNull()) {
            renderer.uploadLabelBgra(1, badgeEnemyImg_.constBits(), badgeEnemyImg_.width(), badgeEnemyImg_.height(),
                                     static_cast<int>(badgeEnemyImg_.bytesPerLine()));
        }

        std::vector<D3DLineVertex> lineVerts;
        lineVerts.reserve(2048);
        std::vector<D3DOverlayLabel> overlayLabels;
        overlayLabels.reserve(32);
        uint64_t lastDispSeq = 0;
        int dispCount = 0;
        int perfLogTick = 0;
        double lastRenderMs = 0.0;
        auto lastLog = std::chrono::steady_clock::now();

        while (continuer_) {
            int slotIdx = -1;
            bool newVideo = false;
            bool needRedraw = false;

            // Ne présente QUE lorsqu'une nouvelle frame vidéo (ou resize/HUD) arrive — jamais de double Present() !
            {
                std::unique_lock<std::mutex> lk(dispMutex_);
                dispCv_.wait_for(lk, std::chrono::milliseconds(16), [&]() {
                    return !continuer_ || resizeDirty_.load() || hudDirty_.load() ||
                           overlayDirty_.load() || dispNotifySeq_.load() != lastDispSeq;
                });
            }
            if (!continuer_) break;

            if (resizeDirty_.exchange(false)) {
                renderer.resize(pendingW_.load(), pendingH_.load());
                needRedraw = true;
            }
            if (overlayDirty_.exchange(false)) {
                needRedraw = true;
            }

            if (hudDirty_.exchange(false)) {
                QImage localHud;
                {
                    std::lock_guard<std::mutex> lk(hudMutex_);
                    localHud = hudImg_;
                }
                if (!localHud.isNull()) {
                    renderer.uploadHudBgra(localHud.constBits(), localHud.width(), localHud.height(),
                                           static_cast<int>(localHud.bytesPerLine()));
                    needRedraw = true;
                }
            }

            {
                std::lock_guard<std::mutex> lk(capMutex_);
                if (latestIdx_ >= 0) {
                    if (ring_[latestIdx_].seq != lastDispSeq) {
                        dispSlot_ = latestIdx_;
                        lastDispSeq = ring_[dispSlot_].seq;
                        newVideo = true;
                        needRedraw = true;
                    }
                    slotIdx = dispSlot_;
                }
            }

            int vidW = 0, vidH = 0;
            if (slotIdx >= 0) {
                const FrameSlot &slot = ring_[slotIdx];
                vidW = slot.width;
                vidH = slot.height;
                if (newVideo && !slot.data.empty() && vidW > 0 && vidH > 0) {
                    if (slot.isNv12) {
                        renderer.uploadNv12(slot.data.data, vidW, vidH);
                    } else {
                        renderer.uploadBgr(slot.data.data, vidW, vidH, static_cast<int>(slot.data.step));
                    }
                }
            }

            if (reloadDirty_.exchange(false)) {
                QImage reload;
                {
                    std::lock_guard<std::mutex> lk(hudMutex_);
                    reload = reloadImg_;
                }
                if (!reload.isNull()) {
                    renderer.uploadToastBgra(reload.constBits(), reload.width(), reload.height(),
                                             static_cast<int>(reload.bytesPerLine()), 1);
                    needRedraw = true;
                }
            }
            if (gpsDirty_.exchange(false)) {
                QImage fleche;
                {
                    std::lock_guard<std::mutex> lk(hudMutex_);
                    fleche = gpsImg_;
                }
                if (!fleche.isNull()) {
                    renderer.uploadToastBgra(fleche.constBits(), fleche.width(), fleche.height(),
                                             static_cast<int>(fleche.bytesPerLine()), 3);
                    needRedraw = true;
                }
            }
            if (temoinsDirty_.exchange(false)) {
                QImage bande;
                {
                    std::lock_guard<std::mutex> lk(hudMutex_);
                    bande = temoinsImg_;
                }
                if (!bande.isNull()) {
                    renderer.uploadToastBgra(bande.constBits(), bande.width(), bande.height(),
                                             static_cast<int>(bande.bytesPerLine()), 2);
                    needRedraw = true;
                }
            }
            if (noticeDirty_.exchange(false)) {
                QImage notice;
                {
                    std::lock_guard<std::mutex> lk(hudMutex_);
                    notice = noticeImg_;
                }
                if (!notice.isNull()) {
                    renderer.uploadToastBgra(notice.constBits(), notice.width(), notice.height(),
                                             static_cast<int>(notice.bytesPerLine()));
                    needRedraw = true;
                }
            }

            if (!needRedraw || testPreviewActive_.load()) continue;

            // Construit les lignes GPU (ROI carré/rond + boîtes + cibles) et les badges ALLY / ENEMY si activés
            lineVerts.clear();
            overlayLabels.clear();
            // Cadre de la zone lue par l'OCR (pendant son réglage)
            if (showZone_.load() && vidW > 0 && vidH > 0) {
                const cv::Rect zone(vidW * zoneX_.load() / 1920, vidH * zoneY_.load() / 1080,
                                    vidW * zoneW_.load() / 1920, vidH * 32 / 1080);
                addThickRectLines(lineVerts, zone, vidW, vidH, 1.0f, 0.9f, 0.1f, 1.0f);
            }
            if (showOverlays_.load() && vidW > 0 && vidH > 0) {
                AimOverlayConfig aimCfg;
                {
                    std::lock_guard<std::mutex> lk(aimOverlayMutex_);
                    aimCfg = aimOverlayCfg_;
                }
                const float rr = aimCfg.roiColor.redF();
                const float rg = aimCfg.roiColor.greenF();
                const float rb = aimCfg.roiColor.blueF();
                const float ra = 0.85f;

                const double boxRad = static_cast<double>(aimCfg.boxRadiusPx);
                const double roiRadCorner = static_cast<double>(aimCfg.roiCornerRadiusPx);

                std::lock_guard<std::mutex> verrou(mutex_);
                if (roiRectRecu_.width > 0 && roiRectRecu_.height > 0) {
                    if (aimCfg.roiShape == 1) {
                        const double rcx = roiRectRecu_.x + roiRectRecu_.width * 0.5;
                        const double rcy = roiRectRecu_.y + roiRectRecu_.height * 0.5;
                        const double rad = std::min(roiRectRecu_.width, roiRectRecu_.height) * 0.5;
                        addCircleLines(lineVerts, rcx, rcy, rad, vidW, vidH, rr, rg, rb, ra, 64);
                    } else {
                        addRectLines(lineVerts, roiRectRecu_, vidW, vidH, rr, rg, rb, ra, roiRadCorner);
                    }
                }
                if (aimCfg.showGenericBody) {
                    for (const auto &r : personnesRecues_) {
                        addRectLines(lineVerts, r, vidW, vidH, 0.45f, 0.45f, 0.45f, 0.75f, boxRad);
                    }
                }
                if (aimCfg.showAllies) {
                    for (const auto &b : corpsAlliesRecus_) {
                        addThickRectLines(lineVerts, b, vidW, vidH, 0.0f, 0.75f, 1.0f, 0.95f, boxRad);
                    }
                    for (const auto &a : tagsAlliesRecus_) {
                        addThickRectLines(lineVerts, a, vidW, vidH, 0.0f, 0.75f, 1.0f, 1.0f, boxRad);
                        overlayLabels.push_back({static_cast<float>(a.x), static_cast<float>(a.y), 0});
                    }
                }
                if (aimCfg.showEnemies) {
                    for (const auto &b : corpsEnnemisRecus_) {
                        addThickRectLines(lineVerts, b, vidW, vidH, 1.0f, 0.15f, 0.15f, 0.95f, boxRad);
                    }
                    for (const auto &t : tagsRecus_) {
                        addThickRectLines(lineVerts, t, vidW, vidH, 1.0f, 0.12f, 0.12f, 1.0f, boxRad);
                        overlayLabels.push_back({static_cast<float>(t.x), static_cast<float>(t.y), 1});
                    }
                    for (const auto &c : ciblesRecues_) {
                        if (randomZoneActiveRecu_) {
                            const int rMode = randomAimMode_.load();
                            double cdx = 0.0, cdy = 0.0, rx = 0.0, ry = 0.0;
                            computeRandomZoneGeom(rMode,
                                                  static_cast<double>(randomAimRadiusPx_.load()),
                                                  static_cast<double>(randomRectWidthPx_.load()),
                                                  static_cast<double>(randomRectHeightPx_.load()),
                                                  tagOffsetXPx_.load(),
                                                  tagOffsetYPx_.load(),
                                                  randomOffsetXPx_.load(),
                                                  randomOffsetYPx_.load(),
                                                  cdx, cdy, rx, ry);
                            if (rMode == 3) {
                                const cv::Rect zoneRc(
                                    int(std::round(c.x + cdx - rx)),
                                    int(std::round(c.y + cdy - ry)),
                                    std::max(2, int(std::round(rx * 2.0))),
                                    std::max(2, int(std::round(ry * 2.0))));
                                addRectLines(lineVerts, zoneRc, vidW, vidH, 1.0f, 0.30f, 0.25f, 0.90f);
                            } else {
                                addEllipseLines(lineVerts, c.x + cdx, c.y + cdy, rx, ry, vidW, vidH, 1.0f, 0.30f, 0.25f, 0.90f, 36);
                            }
                        }
                        addCircleLines(lineVerts, c.x, c.y, 8.0, vidW, vidH, 0.0f, 1.0f, 0.0f, 1.0f);
                        // Ligne de visée du centre vers la cible (ou vers le point oscillant si actif)
                        const double lineTx = hasPredRecu_ ? predXRecu_ : c.x;
                        const double lineTy = hasPredRecu_ ? predYRecu_ : c.y;
                        const float x0 = 0.0f;
                        const float y0 = 0.0f;
                        const float x1 = (2.0f * float(lineTx) / float(vidW)) - 1.0f;
                        const float y1 = 1.0f - (2.0f * float(lineTy) / float(vidH));
                        lineVerts.push_back({x0, y0, 0.0f, 1.0f, 0.0f, 0.75f});
                        lineVerts.push_back({x1, y1, 0.0f, 1.0f, 0.0f, 0.75f});
                    }
                    if (hasPredRecu_) {
                        if (randomZoneActiveRecu_) {
                            addFilledDot(lineVerts, predXRecu_, predYRecu_, 4.5, vidW, vidH, 1.0f, 0.18f, 0.18f, 1.0f);
                        } else {
                            addCircleLines(lineVerts, predXRecu_, predYRecu_, 5.0, vidW, vidH, 0.0f, 1.0f, 1.0f, 1.0f);
                        }
                    }
                }
            }

            // GPS : cadre analysé (réglage) et chemin tracé sur la mini-carte
            if (vidW > 0 && vidH > 0) {
                const cv::Rect z = gps_.zone(vidW, vidH);
                if (gps_.montrerCadre.load()) {
                    addThickRectLines(lineVerts, z, vidW, vidH, 1.0f, 0.9f, 0.1f, 1.0f);
                    addCircleLines(lineVerts, z.x + z.width * double(gps::kCx) / gps::kN,
                                   z.y + z.height * double(gps::kCy) / gps::kN, z.width * 0.06, vidW, vidH,
                                   1.0f, 0.9f, 0.1f, 1.0f);
                }
                if (gps_.actif.load() && gps_.tracer.load()) {
                    QColor c;
                    {
                        std::lock_guard<std::mutex> lk(hudMutex_);
                        c = gpsCouleur_;
                    }
                    const auto trace = gps_.lireTrace();
                    for (size_t i = 1; i < trace.size(); ++i) {
                        for (int e = -2; e <= 2; ++e) { // épaisseur : traits parallèles
                            for (const bool horizontal : {true, false}) {
                                for (const cv::Point &p : {trace[i - 1], trace[i]}) {
                                    const float px = z.x + p.x * float(z.width) / gps::kN + (horizontal ? e * 0.7f : 0.f);
                                    const float py = z.y + p.y * float(z.height) / gps::kN + (horizontal ? 0.f : e * 0.7f);
                                    lineVerts.push_back({2.0f * px / vidW - 1.0f, 1.0f - 2.0f * py / vidH,
                                                         float(c.redF()), float(c.greenF()), float(c.blueF()), 1.0f});
                                }
                            }
                        }
                    }
                }
            }

            // Crosshair personnalisé GPU (indépendant de R, piloté par la section Crosshair Configuration)
            if (vidW > 0 && vidH > 0) {
                CrosshairConfig chCfg;
                {
                    std::lock_guard<std::mutex> lk(crosshairMutex_);
                    chCfg = crosshairCfg_;
                }
                addCustomCrosshair(lineVerts, chCfg, vidW, vidH);
            }

            const auto r0 = std::chrono::steady_clock::now();
            renderer.renderAndPresent(lineVerts, overlayLabels, hudVisibleAtomic_.load(), hudPositionAtomic_.load(), vsync_.load(), noticeVisible_.load(), noticePosition_.load(),
                                     reloadVisible_.load(), reloadPosition_.load(),
                                     temoinsVisible_.load(), temoinsPosition_.load(),
                                     gpsVisible_.load(), 1000 + gpsY_.load(), gpsX_.load());
            const auto r1 = std::chrono::steady_clock::now();
            lastRenderMs = std::chrono::duration<double, std::milli>(r1 - r0).count();

            if (newVideo) ++dispCount;
            const double logDt = std::chrono::duration<double>(r1 - lastLog).count();
            if (logDt >= 1.0) {
                const double exactDispFps = dispCount / logDt;
                dispCount = 0;
                lastLog = r1;
                dispFps_.store(exactDispFps);
                const QString perfLine = QString("[Perf] cam=%1 | disp=%2 (present=%3ms) | ia=%4 | vsync=%5")
                                             .arg(int(std::round(capFpsAtomic_.load())))
                                             .arg(int(std::round(exactDispFps)))
                                             .arg(lastRenderMs, 0, 'f', 2)
                                             .arg(int(std::round(yoloFpsAtomic_.load())))
                                             .arg(vsync_.load() ? "ON" : "OFF");
                if (++perfLogTick % 3 == 0) {
                    logMessage(perfLine);
                } else {
                    std::cerr << perfLine.toStdString() << "\n";
                }
            }
        }

        renderer.shutdown();
    }
#endif

    // Thread dédié à la capture Elgato 4K S : MF ASYNC (avec reconnexion / changement de périphérique à chaud)
    void captureLoop() {
        captureStartedAtomic_.store(true);
#ifdef _WIN32
        while (continuer_) {
            camRestartRequested_.store(false);
            const int targetCam = camIndex_.load();
            if (targetCam < 0) {
                captureConnectedAtomic_.store(false);
                capError_ = true;
                capFpsAtomic_.store(0.0);
                std::this_thread::sleep_for(std::chrono::milliseconds(250));
                continue;
            }

            ElgatoMfCapture mfCap;
            auto camT0 = std::chrono::steady_clock::now();
            int camCount = 0;
            double camFps = 0.0;
            bool firstLogged = false;

            auto onSample = [&](const uint8_t *data, size_t sizeBytes, int w, int h, int stride, bool isNv12, const GUID &sub) {
                if (!continuer_ || camRestartRequested_.load()) return;
                int writeIdx = 0;
                {
                    std::lock_guard<std::mutex> lk(capMutex_);
                    writeIdx = pickFreeSlot();
                }
                FrameSlot &slot = ring_[writeIdx];
                bool ok = false;

                if (isNv12) {
                    const int expectedStride = (stride >= w) ? stride : w;
                    const int nv12Rows = h * 3 / 2;
                    const size_t needed = static_cast<size_t>(expectedStride) * static_cast<size_t>(nv12Rows);
                    if (sizeBytes >= needed) {
                        if (slot.data.rows != nv12Rows || slot.data.cols != w || slot.data.type() != CV_8UC1) {
                            slot.data.create(nv12Rows, w, CV_8UC1);
                        }
                        if (expectedStride == w) {
                            std::memcpy(slot.data.data, data, static_cast<size_t>(w) * static_cast<size_t>(nv12Rows));
                        } else {
                            for (int y = 0; y < h; ++y) {
                                std::memcpy(slot.data.ptr<uint8_t>(y), data + static_cast<size_t>(y) * expectedStride, static_cast<size_t>(w));
                            }
                            const uint8_t *uvSrc = data + static_cast<size_t>(expectedStride) * h;
                            for (int y = 0; y < h / 2; ++y) {
                                std::memcpy(slot.data.ptr<uint8_t>(h + y), uvSrc + static_cast<size_t>(y) * expectedStride, static_cast<size_t>(w));
                            }
                        }
                        slot.width = w;
                        slot.height = h;
                        slot.isNv12 = true;
                        ok = true;
                    }
                } else if (IsEqualGUID(sub, MFVideoFormat_YUY2)) {
                    const int expectedStride = (stride >= w * 2) ? stride : w * 2;
                    if (sizeBytes >= static_cast<size_t>(expectedStride) * h) {
                        cv::Mat yuy2(h, w, CV_8UC2, const_cast<uint8_t *>(data), static_cast<size_t>(expectedStride));
                        cv::cvtColor(yuy2, slot.data, cv::COLOR_YUV2BGR_YUY2);
                        slot.width = w;
                        slot.height = h;
                        slot.isNv12 = false;
                        ok = !slot.data.empty();
                    }
                } else if (IsEqualGUID(sub, MFVideoFormat_MJPG)) {
                    cv::Mat raw(1, static_cast<int>(sizeBytes), CV_8UC1, const_cast<uint8_t *>(data));
                    cv::imdecode(raw, cv::IMREAD_COLOR, &slot.data);
                    slot.width = slot.data.cols;
                    slot.height = slot.data.rows;
                    slot.isNv12 = false;
                    ok = !slot.data.empty();
                }

                if (!ok) return;

                if (!firstLogged) {
                    firstLogged = true;
                    logMessage(QString("[Acquisition] Flux actif (%1x%2, %3)")
                                   .arg(slot.width)
                                   .arg(slot.height)
                                   .arg(slot.isNv12 ? "NV12 GPU" : "BGR"));
                }

                ++camCount;
                const auto nowCam = std::chrono::steady_clock::now();
                const double camDt = std::chrono::duration<double>(nowCam - camT0).count();
                if (camDt >= 0.5) {
                    camFps = camCount / camDt;
                    camCount = 0;
                    camT0 = nowCam;
                }

                uint64_t newSeq = 0;
                {
                    std::lock_guard<std::mutex> lk(capMutex_);
                    newSeq = ++capSeq_;
                    slot.seq = newSeq;
                    slot.stamp = nowCam;
                    latestIdx_ = writeIdx;
                    capFps_ = camFps;
                }
                capFpsAtomic_.store(camFps);
                dispNotifySeq_ = newSeq;
                dispCv_.notify_one();
                capCv_.notify_one();
            };

            if (mfCap.startAsync(targetCam, 1920, 1080, 120, onSample)) {
                {
                    std::lock_guard<std::mutex> lk(capInfoMutex_);
                    captureDeviceName_ = QString::fromStdString(mfCap.activeDeviceName());
                }
                capError_ = false;
                captureConnectedAtomic_.store(true);
                while (continuer_ && !camRestartRequested_.load()) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(50));
                }
                mfCap.close();
                captureConnectedAtomic_.store(false);
                if (!continuer_) return;
                continue;
            }

            captureConnectedAtomic_.store(false);
            capError_ = true;
            capFpsAtomic_.store(0.0);
            std::this_thread::sleep_for(std::chrono::milliseconds(1000));
        }
#endif
    }

    // Thread dédié : inférence GPU (TensorRT FP16) + envoi Titan Two HID selon le profil de jeu sélectionné
    void workerLoop() {
        std::unique_ptr<Yolo> yoloBody;
        std::unique_ptr<Yolo> yoloTag;
        GameProfile activeProfile = games_.empty() ? getSupportedGames()[0] : games_[0];

        auto loadGameModels = [&](int gameIdx, bool applyProfileDefaults) -> bool {
            if (gameIdx < 0 || gameIdx >= static_cast<int>(games_.size())) return false;
            activeProfile = games_[gameIdx];
            if (activeProfile.logic == GameLogicMode::FortnitePending || activeProfile.bodyVam.empty()) {
                yoloBody.reset();
                yoloTag.reset();
                yoloFpsAtomic_.store(0.0);
                {
                    std::lock_guard<std::mutex> verrou(mutex_);
                    roiRectRecu_ = cv::Rect();
                    personnesRecues_.clear();
                    corpsAlliesRecus_.clear();
                    corpsEnnemisRecus_.clear();
                    tagsAlliesRecus_.clear();
                    tagsRecus_.clear();
                    ciblesRecues_.clear();
                    hasPredRecu_ = false;
                }
                overlayDirty_ = true;
                dispCv_.notify_one();
                logMessage(QString("[Jeu] %1 actif (aucun modele configure pour le moment)").arg(activeProfile.displayName));
                return true;
            }
            try {
                const std::string bodyModelPath = resolveModelPath(
                    activeProfile.bodyVam.c_str(),
                    activeProfile.bodyOnnx.c_str(),
                    activeProfile.bodyRel.c_str(),
                    MODEL_BODY);
                const std::string tagModelPath = resolveModelPath(
                    activeProfile.tagVam.c_str(),
                    activeProfile.tagOnnx.c_str(),
                    activeProfile.tagRel.c_str(),
                    MODEL_TAG);

                if (demarrage_ == Demarrage::EnCours) annonce("Chargement du modèle de reconnaissance 1...");
                auto newBody = std::make_unique<Yolo>(bodyModelPath, kModelSize);
                newBody->seuil = activeProfile.confBody;
                newBody->classePersonne = 0;
                newBody->classeTagAllie = -1;
                newBody->classeTagEnnemi = -1;

                if (demarrage_ == Demarrage::EnCours) annonce("Chargement du modèle de reconnaissance 2...");
                auto newTag = std::make_unique<Yolo>(tagModelPath, kModelSize);
                // Seuil bas côté NMS, filtrage par hystérésis (kConfNametag / kConfTagMaintain) côté tracking
                newTag->seuil = std::min(activeProfile.confTag, kConfTagMaintain);
                newTag->classePersonne = -1;
                newTag->classeTagAllie = 0;
                newTag->classeTagEnnemi = 1;

                yoloBody = std::move(newBody);
                yoloTag = std::move(newTag);
                if (applyProfileDefaults) {
                    tagOffsetYPx_.store(activeProfile.defaultOffsetYPx);
                }
                logMessage(QString("[Jeu] Modeles charges pour %1 (%2)")
                               .arg(activeProfile.displayName)
                               .arg(QString::fromStdString(yoloBody->providerName())));
                return true;
            } catch (const std::exception &e) {
                logMessage(QString("[IA] Erreur chargement modeles : %1").arg(e.what()));
                return false;
            }
        };

        if (!loadGameModels(activeGameIdx_.load(), false)) {
            demarrage_ = Demarrage::Echec;
            return;
        }

        // Inférence à blanc : compile le moteur GPU maintenant plutôt qu'à la première image du jeu
        try {
            const cv::Mat imageVide = cv::Mat::zeros(kModelSize, kModelSize, CV_8UC3);
            if (yoloBody) {
                annonce("Préparation du modèle de reconnaissance 1...");
                yoloBody->detecte(imageVide);
            }
            if (yoloTag) {
                annonce("Préparation du modèle de reconnaissance 2...");
                yoloTag->detecte(imageVide);
            }
        } catch (const std::exception &e) {
            logMessage(QString("[IA] Preparation GPU impossible : %1").arg(e.what()));
        }
        demarrage_ = Demarrage::Pret;

        titan::TitanTwoHid t2(titanIndex_);
        t2ConnectedAtomic_.store(t2.isOpen());
        logMessage(QString("[Init] Moteur=%1 | HID=%2 | T2:%3")
                       .arg(yoloBody ? QString::fromStdString(yoloBody->providerName()) : QString("En attente"))
                       .arg(titan::TitanTwoHid::backendName())
                       .arg(t2.isOpen() ? "OK" : "OFF"));

        annonce("Ouverture Elgato 1080p120 (Media Foundation)...");
        captureThread_ = std::thread([this] { captureLoop(); });

        std::mutex bodyMtx;
        std::condition_variable bodyCv;
        bool bodyBusy = false;
        bool bodyRun = false;
        bool bodyDone = true;
        bool bodyStop = false;
        std::vector<float> bodyBlobBuf;
        int bodyImgW = 0;
        int bodyImgH = 0;
        double bodyEchelle = 1.0;
        int bodyPadX = 0;
        int bodyPadY = 0;
        double bodyMapScaleX = 1.0;
        double bodyMapScaleY = 1.0;
        cv::Rect bodyRoiOffset;
        std::vector<Objet> latestBodyObjs;
        double latestBodyMs = 0.0;

        std::thread bodyWorker([&]() {
            while (true) {
                std::unique_lock<std::mutex> lk(bodyMtx);
                bodyCv.wait(lk, [&]() { return bodyRun || bodyStop; });
                if (bodyStop) break;
                bodyRun = false;
                const int w = bodyImgW;
                const int h = bodyImgH;
                const double sc = bodyEchelle;
                const int px = bodyPadX;
                const int py = bodyPadY;
                const double msx = bodyMapScaleX;
                const double msy = bodyMapScaleY;
                const cv::Rect roiOff = bodyRoiOffset;
                lk.unlock();

                const auto ts0 = std::chrono::steady_clock::now();
#ifdef HAVE_ONNXRUNTIME
                auto objs = yoloBody->detecteBlob(bodyBlobBuf.data(), bodyBlobBuf.size(), w, h, sc, px, py);
#else
                (void)w; (void)h; (void)sc; (void)px; (void)py;
                std::vector<Objet> objs;
#endif
                const auto ts1 = std::chrono::steady_clock::now();
                const double ms = std::chrono::duration<double, std::milli>(ts1 - ts0).count();

                std::vector<Objet> mapped;
                mapped.reserve(objs.size());
                for (auto o : objs) {
                    if (o.type == KindObjet::Personne) {
                        o.rectangle = cv::Rect(
                            int(std::round(o.rectangle.x * msx)) + roiOff.x,
                            int(std::round(o.rectangle.y * msy)) + roiOff.y,
                            int(std::round(o.rectangle.width * msx)),
                            int(std::round(o.rectangle.height * msy))
                        );
                        mapped.push_back(o);
                    }
                }

                lk.lock();
                latestBodyObjs = std::move(mapped);
                latestBodyMs = ms;
                bodyBusy = false;
                bodyDone = true;
                lk.unlock();
                bodyCv.notify_one();
            }
        });

        cv::Mat sharedBlobMat;
        cv::Mat scratchRedim;
        cv::Mat scratchCarre;
        cv::Mat roiNv12Scratch;
        cv::Mat fullNv12Small;
        cv::Mat frameInferBgr;

        // Anti-clignotement visuel + ancrage exact sur la pointe basse du losange jaune (indépendant du cadre texte)
        struct HeldTag {
            cv::Rect rect;
            double anchorX = 0.0;
            double anchorY = 0.0;
            std::chrono::steady_clock::time_point lastSeen;
            // Corps situé sous le tag : écart avec la pointe du losange et dimensions suivies avec le tag
            double bodyGap = 0.0;
            double bodyHeight = 0.0;
            double bodyOffX = 0.0;
            double bodyOffY = 0.0;
            double bodyW = 0.0;
            double bodyH = 0.0;
            std::chrono::steady_clock::time_point bodySeen{};
            bool bodyComplete = false;
            std::chrono::steady_clock::time_point bodyCompleteSeen{};
        };
        struct DetectedTag {
            cv::Rect rect;
            double anchorX = 0.0;
            double anchorY = 0.0;
        };
        std::vector<HeldTag> heldEnemyTags;
        std::vector<HeldTag> heldAllyTags;
        std::vector<std::pair<int, int>> yellowPtsScratch;
        yellowPtsScratch.reserve(512);
        std::vector<int> diaXsScratch;
        diaXsScratch.reserve(128);

        uint64_t lastSeq = 0;
        double camFps = 0.0;
        auto yoloT0 = std::chrono::steady_clock::now();
        int yoloCount = 0;
        auto lastT2Retry = yoloT0;
        double fps = 0.0;

        // État contrôleur PD (freinage dérivé + hystérésis stop anti-cercles)
        bool hasPrevCible = false;
        double prevCibleX = 0.0;
        double prevCibleY = 0.0;
        std::chrono::steady_clock::time_point prevCibleTime{};
        // Verrouillage collant : ancre et vitesse à l'écran de la cible accrochée
        double lockX = 0.0, lockY = 0.0, lockVx = 0.0, lockVy = 0.0;
        std::chrono::steady_clock::time_point lockSeen{};
        double dErrX = 0.0;
        double dErrY = 0.0;
        double worldVelX = 0.0; // Vitesse monde estimée de la cible (px/s, indépendante du mouvement caméra)
        double worldVelY = 0.0;
        bool inDeadzone = false;
        double smoothRx = 0.0;
        double smoothRy = 0.0;
        double randBlend = 0.0; // Fondu 0..1 : l'oscillation aléatoire ne s'engage qu'une fois verrouillé sur la cible
        bool wasLocked = false;
        bool testRotateWasActive = false;
        uint64_t bodyFrameCounter = 0;
        bool wasFiring = false; // tir automatique en cours
        MotionPredictor predictor;
        const QString calibrationPath = QString::fromStdString((getExecutableDir() / "recoil" / "calibration.json").u8string());
        predictor.load(calibrationPath);
        bool wasCalibrating = false;
        std::chrono::steady_clock::time_point fireUntil{};
        int meleeHits = 0;
        std::chrono::steady_clock::time_point meleeHoldUntil{};
        std::chrono::steady_clock::time_point strafeUntil{};
        std::chrono::steady_clock::time_point duelUntil{};
        std::chrono::steady_clock::time_point pingUntil{}, pingNext{};
        int pingVues = 0; // images de suite avec le viseur sur l'ennemi
        std::chrono::steady_clock::time_point dropUntil{}; // ennemi assez près pour le dropshot
        std::chrono::steady_clock::time_point lastMeleeLog{};
        struct HeldBody {
            cv::Rect rect;
            int hits = 1;
            std::chrono::steady_clock::time_point lastSeen{};
        };
        std::vector<cv::Rect> cachedPersonnes;
        std::vector<HeldBody> heldBodies;
        SmoothDiskOscillator randOsc;
        auto lastRandTime = std::chrono::steady_clock::now();

        auto getTestRotate = [&]() -> std::pair<bool, double> {
            const int64_t nowMs = std::chrono::duration_cast<std::chrono::milliseconds>(
                                      std::chrono::steady_clock::now().time_since_epoch())
                                      .count();
            const int64_t untilMs = testRotateUntilMs_.load(std::memory_order_relaxed);
            if (untilMs > nowMs) {
                return {true, static_cast<double>(untilMs - nowMs) / 1000.0};
            }
            return {false, 0.0};
        };

        while (continuer_) {
            if (gameReloadRequested_.exchange(false)) {
                {
                    std::unique_lock<std::mutex> lk(bodyMtx);
                    bodyCv.wait(lk, [&]() { return !bodyBusy; });
                }
                loadGameModels(activeGameIdx_.load(), false);
                heldEnemyTags.clear();
                heldAllyTags.clear();
                cachedPersonnes.clear();
                heldBodies.clear();
                hasPrevCible = false;
                wasLocked = false;
                smoothRx = 0.0;
                smoothRy = 0.0;
            }

            if (!yoloBody || !yoloTag) {
                t2.send({1.0, 0.0, 0.0});
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
                continue;
            }

            const auto nowRetry = std::chrono::steady_clock::now();
            if (!t2.isOpen() && std::chrono::duration<double>(nowRetry - lastT2Retry).count() >= 2.0) {
                lastT2Retry = nowRetry;
                if (t2.reconnect()) {
                    logMessage("[TitanTwo] Reconnecte via win32-hid.");
                }
            }
            t2ConnectedAtomic_.store(t2.isOpen());

            const auto [testActivePre, testRemPre] = getTestRotate();

            if (capError_) {
                if (stickCalibrator_.active()) {
                    stickCalibrator_.cancel();
                    t2.send({1.0, 0.0, 0.0});
                    logMessage("[Calib] Annulee : capture perdue.");
                }
                int wTest = 0;
                if (testActivePre) {
                    wTest = t2.send({1.0, kTestRotateStick, 0.0});
                    testRotateWasActive = true;
                } else if (testRotateWasActive) {
                    wTest = t2.send({1.0, 0.0, 0.0});
                    testRotateWasActive = false;
                    std::cerr << "[Test HID] Fin rotation droite (reset {1.0, 0.0})\n";
                }
                const QString testInfo = testActivePre
                                             ? QString(" | TEST T2:+%1 (%2s, w=%3)")
                                                   .arg(kTestRotateStick, 0, 'f', 0)
                                                   .arg(testRemPre, 0, 'f', 1)
                                                   .arg(wTest)
                                             : QString();
                annonce(QString("T2:%1 | Elgato introuvable (cam %2, MF/DSHOW).%3")
                            .arg(t2.isOpen() ? "OK" : "OFF")
                            .arg(camIndex_.load())
                            .arg(testInfo));
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
                continue;
            }

            int slotIdx = -1;
            {
                std::unique_lock<std::mutex> lk(capMutex_);
                capCv_.wait_for(lk, std::chrono::milliseconds(20), [&]() {
                    return !continuer_ || (latestIdx_ >= 0 && ring_[latestIdx_].seq != lastSeq);
                });
                if (!continuer_) break;
                if (latestIdx_ >= 0 && ring_[latestIdx_].seq != lastSeq) {
                    workerSlot_ = latestIdx_;
                    slotIdx = workerSlot_;
                    lastSeq = ring_[slotIdx].seq;
                    camFps = capFps_;
                }
            }
            if (slotIdx < 0) {
                // Aucune image : remet le stick à zéro pour éviter qu'une ancienne commande continue de pousser
                if (stickCalibrator_.active() || wasLocked || wasFiring || smoothRx != 0.0 || smoothRy != 0.0) {
                    smoothRx = 0.0;
                    smoothRy = 0.0;
                    wasLocked = false;
                    wasFiring = false;
                    fireUntil = std::chrono::steady_clock::time_point{};
                    const double recul = (recoilRecorder_.active() || stickCalibrator_.active()) ? 0.0 : recoilPct_.load();
                    const double reculX = (recoilRecorder_.active() || stickCalibrator_.active()) ? 0.0 : recoilXPct_.load();
                    const double rapide = (!stickCalibrator_.active() && rapidFire_.load()) ? 1.0 : 0.0;
                    t2.send({1.0, 0.0, 0.0, recul, reculX, rapide > 0.0 ? double(titan::kTirRapide) : 0.0});
                }
                if (testActivePre) {
                    t2.send({1.0, kTestRotateStick, 0.0});
                    testRotateWasActive = true;
                } else if (testRotateWasActive) {
                    t2.send({1.0, 0.0, 0.0});
                    testRotateWasActive = false;
                    std::cerr << "[Test HID] Fin rotation droite (reset {1.0, 0.0})\n";
                }
                continue;
            }

            const FrameSlot &slot = ring_[slotIdx];
            const int frameW = slot.width;
            const int frameH = slot.height;
            if (slot.data.empty() || frameW <= 0 || frameH <= 0) continue;

            // Zone du nom d'arme gardée pour l'OCR (copie 2 fois par seconde, lecture à la demande)
            gps_.offrir(slot.data, frameW, frameH, slot.isNv12);
            weaponOcr_.offer(slot.isNv12 ? cv::Mat(frameH, frameW, CV_8UC1, const_cast<uint8_t *>(slot.data.data)) : slot.data);

            // Enregistrement du recul : mesure sur l'image native, indépendante du mode ROI / FULL
            if (recoilRecorder_.active()) {
                const cv::Mat measure = slot.isNv12
                    ? cv::Mat(frameH, frameW, CV_8UC1, const_cast<uint8_t *>(slot.data.data))
                    : slot.data;
                const double tCap = std::chrono::duration<double>(slot.stamp.time_since_epoch()).count();
                const std::string recMsg = recoilRecorder_.feed(measure, tCap);
                if (!recMsg.empty()) logMessage(QString::fromStdString(recMsg));
            }

            const int curRoiRadius = std::clamp(roiRadiusAtomic_.load(), 80, 500);
            const int curRoiDiam = curRoiRadius * 2;
            cv::Rect roiRect(0, 0, frameW, frameH);
            cv::Rect overlayZoneRect(
                std::max(0, (frameW - curRoiDiam) / 2),
                std::max(0, (frameH - curRoiDiam) / 2),
                std::min(frameW, curRoiDiam),
                std::min(frameH, curRoiDiam));
            double mapScaleX = 1.0;
            double mapScaleY = 1.0;
            cv::Mat frameInfer;
            if (slot.isNv12) {
                if (roiActif_ && frameW >= kModelSize && frameH >= kModelSize) {
                    const int rx1 = ((frameW - kModelSize) / 2) & ~1;
                    const int ry1 = ((frameH - kModelSize) / 2) & ~1;
                    roiRect = cv::Rect(rx1, ry1, kModelSize, kModelSize);
                    overlayZoneRect = roiRect;

                    const int roiNvRows = kModelSize * 3 / 2;
                    if (roiNv12Scratch.rows != roiNvRows || roiNv12Scratch.cols != kModelSize) {
                        roiNv12Scratch.create(roiNvRows, kModelSize, CV_8UC1);
                    }
                    const uint8_t *yBase = slot.data.data;
                    const uint8_t *uvBase = yBase + static_cast<size_t>(frameW) * static_cast<size_t>(frameH);
                    for (int y = 0; y < kModelSize; ++y) {
                        std::memcpy(roiNv12Scratch.ptr<uint8_t>(y),
                                    yBase + static_cast<size_t>(ry1 + y) * frameW + rx1,
                                    static_cast<size_t>(kModelSize));
                    }
                    for (int y = 0; y < kModelSize / 2; ++y) {
                        std::memcpy(roiNv12Scratch.ptr<uint8_t>(kModelSize + y),
                                    uvBase + static_cast<size_t>(ry1 / 2 + y) * frameW + rx1,
                                    static_cast<size_t>(kModelSize));
                    }
                    cv::cvtColor(roiNv12Scratch, frameInferBgr, cv::COLOR_YUV2BGR_NV12);
                    frameInfer = frameInferBgr;
                } else {
                    // Mode FULL optimisé : redimensionne NV12 1080p -> 640x360 avant cvtColor (9x plus rapide, échelle 1:1 avec l'entraînement)
                    const double s = double(kModelSize) / std::max(frameW, frameH);
                    const int dstW = std::max(2, (int(std::round(frameW * s)) + 1) & ~1);
                    const int dstH = std::max(2, (int(std::round(frameH * s)) + 1) & ~1);
                    const int dstNvRows = dstH * 3 / 2;
                    if (fullNv12Small.rows != dstNvRows || fullNv12Small.cols != dstW) {
                        fullNv12Small.create(dstNvRows, dstW, CV_8UC1);
                    }
                    const cv::Mat ySrc(frameH, frameW, CV_8UC1, const_cast<uint8_t *>(slot.data.data));
                    const cv::Mat uvSrc(frameH / 2, frameW / 2, CV_8UC2,
                                        const_cast<uint8_t *>(slot.data.data) + static_cast<size_t>(frameW) * static_cast<size_t>(frameH));
                    cv::Mat yDst = fullNv12Small(cv::Rect(0, 0, dstW, dstH));
                    cv::Mat uvDst(dstH / 2, dstW / 2, CV_8UC2,
                                  fullNv12Small.data + static_cast<size_t>(dstW) * static_cast<size_t>(dstH));
                    cv::resize(ySrc, yDst, cv::Size(dstW, dstH), 0, 0, cv::INTER_LINEAR);
                    cv::resize(uvSrc, uvDst, cv::Size(dstW / 2, dstH / 2), 0, 0, cv::INTER_LINEAR);
                    cv::cvtColor(fullNv12Small, frameInferBgr, cv::COLOR_YUV2BGR_NV12);
                    frameInfer = frameInferBgr;
                    mapScaleX = double(frameW) / double(dstW);
                    mapScaleY = double(frameH) / double(dstH);
                }
            } else {
                if (roiActif_ && frameW >= kModelSize && frameH >= kModelSize) {
                    const int rx1 = (frameW - kModelSize) / 2;
                    const int ry1 = (frameH - kModelSize) / 2;
                    roiRect = cv::Rect(rx1, ry1, kModelSize, kModelSize);
                    overlayZoneRect = roiRect;
                    frameInfer = slot.data(roiRect);
                } else {
                    frameInfer = slot.data;
                }
            }

            const auto t0 = std::chrono::steady_clock::now();
            double echelle = 1.0;
            int padX = 0;
            int padY = 0;
            std::vector<Objet> objetsTag;
            double tagMs = 0.0;

            // 1) EXÉCUTION PARALLÈLE SUR LA MÊME FRAME : lance body.vam sur bodyWorker pendant que tag.vam tourne
            //    body.vam (~3-4 ms) finit avant tag.vam (~10-12 ms) -> IA à ~85-100 FPS au lieu de 50 FPS, zéro décalage !
            const bool randOn = randomAimEnabled_.load();
            const bool bodyFallbackOn = bodyFallbackAim_.load();
            const bool overlaysOn = showOverlays_.load();
            bool needGeneric = false;
            bool needEnemies = false;
            bool needAllies = false;
            if (overlaysOn) {
                std::lock_guard<std::mutex> lk(aimOverlayMutex_);
                needGeneric = aimOverlayCfg_.showGenericBody;
                needEnemies = aimOverlayCfg_.showEnemies;
                needAllies  = aimOverlayCfg_.showAllies;
            }
            const bool bodyNeedAlways = (bodyFallbackOn || autoMeleeEnabled_.load() || duelPose_.load() == 2 || autoPing_.load()) && trackingActif_.load();
            const bool bodyNeedAux = needGeneric || needEnemies || needAllies ||
                                     ((proportionalAim_.load() || randOn || autoFire_.load() || autoMeleeEnabled_.load() || duelPose_.load() == 2 || autoPing_.load()) && trackingActif_.load());
            bool bodyDispatched = false;
#ifdef HAVE_ONNXRUNTIME
            Yolo::prepareBlob(frameInfer, kModelSize, sharedBlobMat, scratchRedim, scratchCarre, echelle, padX, padY);
            const float *blobPtr = sharedBlobMat.ptr<float>();
            const size_t blobElems = sharedBlobMat.total();

            if (bodyNeedAlways || (bodyNeedAux && (bodyFrameCounter % 2) == 0)) {
                {
                    std::unique_lock<std::mutex> lk(bodyMtx);
                    bodyCv.wait(lk, [&]() { return !bodyBusy; });
                    bodyBlobBuf.assign(blobPtr, blobPtr + blobElems);
                    bodyImgW = frameInfer.cols;
                    bodyImgH = frameInfer.rows;
                    bodyEchelle = echelle;
                    bodyPadX = padX;
                    bodyPadY = padY;
                    bodyMapScaleX = mapScaleX;
                    bodyMapScaleY = mapScaleY;
                    bodyRoiOffset = roiRect;
                    bodyBusy = true;
                    bodyDone = false;
                    bodyRun = true;
                }
                bodyCv.notify_one();
                bodyDispatched = true;
            }
            ++bodyFrameCounter;

            const auto tt0 = std::chrono::steady_clock::now();
            objetsTag = yoloTag->detecteBlob(blobPtr, blobElems,
                                             frameInfer.cols, frameInfer.rows, echelle, padX, padY);
            const auto tt1 = std::chrono::steady_clock::now();
            tagMs = std::chrono::duration<double, std::milli>(tt1 - tt0).count();
#else
            const auto tt0 = std::chrono::steady_clock::now();
            objetsTag = yoloTag->detecte(frameInfer);
            const auto tt1 = std::chrono::steady_clock::now();
            tagMs = std::chrono::duration<double, std::milli>(tt1 - tt0).count();
#endif
            const auto tEnd = std::chrono::steady_clock::now();
            (void)t0;
            (void)tagMs;

            const double cx0 = frameW * 0.5;
            const double cy0 = frameH * 0.5;
            const int roiShape = roiShapeAtomic_.load(); // 0 = Carré, 1 = Rond
            const double roiRad = static_cast<double>(curRoiRadius);
            auto isInsideRoi = [cx0, cy0, roiShape, roiRad](double px, double py) -> bool {
                const double dx = px - cx0;
                const double dy = py - cy0;
                if (roiShape == 1) {
                    return (dx * dx + dy * dy) <= (roiRad * roiRad);
                }
                return std::abs(dx) <= roiRad && std::abs(dy) <= roiRad;
            };
            // Marge élargie pour les tags ALLY : un allié proche du bord haut du ROI garde son tag au-dessus du ROI
            auto isNearRoi = [cx0, cy0, roiShape, roiRad](double px, double py, double pad) -> bool {
                const double dx = px - cx0;
                const double dy = py - cy0;
                const double r = roiRad + pad;
                if (roiShape == 1) {
                    return (dx * dx + dy * dy) <= (r * r);
                }
                return std::abs(dx) <= r && std::abs(dy) <= r;
            };

            auto matchesHeldTag = [&](const std::vector<HeldTag> &held, const cv::Rect &r) -> bool {
                const double rcx = r.x + r.width * 0.5;
                const double rcy = r.y + r.height * 0.5;
                for (const auto &h : held) {
                    if (std::chrono::duration_cast<std::chrono::milliseconds>(tEnd - h.lastSeen).count() > kTagHoldMs) {
                        continue;
                    }
                    const double hcx = h.rect.x + h.rect.width * 0.5;
                    const double hcy = h.rect.y + h.rect.height * 0.5;
                    if (std::hypot(rcx - hcx, rcy - hcy) < 95.0) {
                        return true;
                    }
                }
                return false;
            };

            // Vérification couleur jaune nametag + ancrage exact sur la pointe basse du losange jaune en 1080p brut :
            // 1) Élimine les artefacts ENEMY (caméras, panneaux, coins de lunette)
            // 2) Verrouille toujours (anchorX, anchorY) sur le losange jaune (jamais 20 px trop haut si seul le texte est détecté)
            auto refineEnemyTagAnchor = [&](const cv::Rect &rc, int minYellowBlocks, double &outAnchorX, double &outAnchorY) -> bool {
                if (rc.width < 10 || rc.height < 6 || rc.width > 260 || rc.height > 120) return false;
                const int x1 = std::max(0, rc.x - 8);
                const int y1 = std::max(0, rc.y - 18);
                const int x2 = std::min(frameW, rc.x + rc.width + 8);
                const int y2 = std::min(frameH, rc.y + rc.height + 12);
                if (x2 <= x1 || y2 <= y1) return false;

                yellowPtsScratch.clear();
                if (slot.isNv12) {
                    const uint8_t *yPlane = slot.data.data;
                    const uint8_t *uvPlane = yPlane + static_cast<size_t>(frameW) * static_cast<size_t>(frameH);
                    for (int y = y1 & ~1; y < y2; y += 2) {
                        const uint8_t *yRow = yPlane + static_cast<size_t>(y) * frameW;
                        const uint8_t *uvRow = uvPlane + static_cast<size_t>(y >> 1) * frameW;
                        for (int x = x1 & ~1; x < x2; x += 2) {
                            const int Y = yRow[x];
                            const int U = uvRow[x];
                            const int V = uvRow[x + 1];
                            if (Y >= 105 && U <= 104 && V >= 116 && V <= 174) {
                                yellowPtsScratch.emplace_back(x, y);
                            }
                        }
                    }
                } else {
                    for (int y = y1; y < y2; y += 2) {
                        const cv::Vec3b *row = slot.data.ptr<cv::Vec3b>(y);
                        for (int x = x1; x < x2; x += 2) {
                            const int B = row[x][0];
                            const int G = row[x][1];
                            const int R = row[x][2];
                            if (R >= 150 && G >= 135 && B <= 115 && (R - B) >= 55 && (G - B) >= 45 && std::abs(R - G) <= 60) {
                                yellowPtsScratch.emplace_back(x, y);
                            }
                        }
                    }
                }

                if (static_cast<int>(yellowPtsScratch.size()) < minYellowBlocks) return false;

                // Les points sont déjà triés par y croissant (parcours ligne par ligne) :
                // 98e percentile en Y = pointe basse exacte du losange jaune (robuste contre 1 pixel isolé)
                const size_t idx98 = (yellowPtsScratch.size() * 98) / 100;
                const int botY = yellowPtsScratch[std::min(idx98, yellowPtsScratch.size() - 1)].second;

                // Médiane horizontale des pixels dans les 12 px du bas (= le losange, indépendant de la longueur du pseudo)
                diaXsScratch.clear();
                for (const auto &pt : yellowPtsScratch) {
                    if (pt.second >= botY - 12) {
                        diaXsScratch.push_back(pt.first);
                    }
                }
                if (diaXsScratch.empty()) {
                    outAnchorX = rc.x + rc.width * 0.5;
                } else {
                    const size_t mid = diaXsScratch.size() / 2;
                    std::nth_element(diaXsScratch.begin(), diaXsScratch.begin() + mid, diaXsScratch.end());
                    outAnchorX = static_cast<double>(diaXsScratch[mid]);
                }
                outAnchorY = static_cast<double>(botY);
                return true;
            };

            std::vector<DetectedTag> tagsAlliesRects;
            std::vector<DetectedTag> tagsRects;
            tagsAlliesRects.reserve(objetsTag.size());
            tagsRects.reserve(objetsTag.size());

            // Double seuil (hystérésis) + signature couleur jaune + recalage exact sur le losange
            for (auto obj : objetsTag) {
                obj.rectangle = cv::Rect(
                    int(std::round(obj.rectangle.x * mapScaleX)) + roiRect.x,
                    int(std::round(obj.rectangle.y * mapScaleY)) + roiRect.y,
                    int(std::round(obj.rectangle.width * mapScaleX)),
                    int(std::round(obj.rectangle.height * mapScaleY))
                );
                const double tcx = obj.rectangle.x + obj.rectangle.width * 0.5;
                const double tcy = obj.rectangle.y + obj.rectangle.height * 0.5;

                if (obj.type == KindObjet::TagEnnemi) {
                    if (!isInsideRoi(tcx, tcy)) continue;
                    const bool isHeld = matchesHeldTag(heldEnemyTags, obj.rectangle);
                    const float minConf = isHeld ? kConfTagMaintain : kConfNametag;
                    double ax = tcx;
                    double ay = obj.rectangle.y + obj.rectangle.height;
                    if (obj.confiance >= minConf && refineEnemyTagAnchor(obj.rectangle, isHeld ? 3 : 4, ax, ay)) {
                        tagsRects.push_back({obj.rectangle, ax, ay});
                    }
                } else if (obj.type == KindObjet::TagAllie) {
                    if (!isNearRoi(tcx, tcy, 120.0)) continue;
                    const bool isHeld = matchesHeldTag(heldAllyTags, obj.rectangle);
                    const float minConf = isHeld ? kConfAllyMaintain : kConfAllyAcquire;
                    if (obj.confiance >= minConf) {
                        tagsAlliesRects.push_back({obj.rectangle, tcx, double(obj.rectangle.y + obj.rectangle.height)});
                    }
                }
            }

            // Met à jour la persistance anti-clignotement (kTagHoldMs ms) pour des badges ALLY/ENEMY stables
            auto updateHeld = [&](std::vector<HeldTag> &held, const std::vector<DetectedTag> &fresh) {
                for (const auto &f : fresh) {
                    const double rcx = f.rect.x + f.rect.width * 0.5;
                    const double rcy = f.rect.y + f.rect.height * 0.5;
                    HeldTag *best = nullptr;
                    double bestD = 95.0;
                    for (auto &h : held) {
                        const double hcx = h.rect.x + h.rect.width * 0.5;
                        const double hcy = h.rect.y + h.rect.height * 0.5;
                        const double d = std::hypot(rcx - hcx, rcy - hcy);
                        if (d < bestD) {
                            bestD = d;
                            best = &h;
                        }
                    }
                    if (best) {
                        best->rect = f.rect;
                        best->anchorX = f.anchorX;
                        best->anchorY = f.anchorY;
                        best->lastSeen = tEnd;
                    } else {
                        held.push_back({f.rect, f.anchorX, f.anchorY, tEnd});
                    }
                }
                held.erase(std::remove_if(held.begin(), held.end(), [&](const HeldTag &h) {
                               return std::chrono::duration_cast<std::chrono::milliseconds>(tEnd - h.lastSeen).count() > kTagHoldMs;
                           }),
                           held.end());
            };
            updateHeld(heldEnemyTags, tagsRects);
            updateHeld(heldAllyTags, tagsAlliesRects);

            // 2) Sélection directe du tag ENEMY le plus proche du curseur (ancré sur la pointe exacte du losange jaune)
            bool found = false;
            double bestDist2 = 1e18;
            int64_t bestAgeMs = 0;
            Cible bestCible{0.0, 0.0, false};
            std::vector<Cible> cibles;
            // Corps et ancrage de la cible retenue, pour le tir automatique
            double bestAnchorX = 0.0, bestAnchorY = 0.0;
            double bodyTop = 0.0, bodyTall = 0.0;
            bool bestHasBodyBox = false;
            cv::Rect2d bestBodyRect{};

            bool bestBodyComplete = false;
            bool bodyConsumedThisFrame = false;
            bool bodyPostProcessed = false;
            std::vector<Objet> frameBodyObjs;

            auto collectBodyResults = [&]() {
                if (!bodyDispatched || bodyConsumedThisFrame) return;
                std::unique_lock<std::mutex> lk(bodyMtx);
                bodyCv.wait(lk, [&]() { return bodyDone; });
                frameBodyObjs = latestBodyObjs;
                bodyConsumedThisFrame = true;
            };

            auto isAllyByTag = [&](const cv::Rect &p) -> bool {
                const double pCx = p.x + p.width * 0.5;
                for (const auto &a : heldAllyTags) {
                    const double tCx = a.rect.x + a.rect.width * 0.5;
                    const double tY2 = a.rect.y + a.rect.height;
                    if (p.y >= tY2 - 90.0 &&
                        (p.y - tY2) <= std::max(140.0, p.height * 0.9) &&
                        std::abs(pCx - tCx) <= std::max(75.0, p.width * 1.1)) {
                        return true;
                    }
                }
                return false;
            };
            auto isValidFallbackBody = [frameW, frameH](const cv::Rect &p) -> bool {
                if (p.width < 16 || p.height < 36) return false;
                if (p.height > int(frameH * 0.98) || p.width > int(frameW * 0.85)) return false;
                const double ar = double(p.height) / double(p.width);
                return ar >= 0.55 && ar <= 3.8;
            };

            // Verrouillage collant : où la cible accrochée devrait être sur cette image. Oubliée après
            // 300 ms sans la voir (morte ou hors champ).
            const double depuisLock = std::chrono::duration<double>(tEnd - lockSeen).count();
            const bool lockActif = stickyLock_.load() && trackingActif_.load() && depuisLock < 0.3;
            const double lockPredX = lockX + lockVx * depuisLock;
            const double lockPredY = lockY + lockVy * depuisLock;
            const double lockPoids = 1.0 - stickyForce_.load() / 100.0; // distance comptée pour la cible accrochée
            constexpr double kLockRayon = 90.0;

            const double offsetXPx = tagOffsetXPx_.load();
            const double offsetYPx = tagOffsetYPx_.load();
            const void *accroche = nullptr;
            double accrocheDist = kLockRayon;
            if (lockActif) {
                for (const auto &h : heldEnemyTags) {
                    const double d = std::hypot(h.anchorX - lockPredX, h.anchorY - lockPredY);
                    if (d < accrocheDist) {
                        accrocheDist = d;
                        accroche = &h;
                    }
                }
            }
            for (const auto &h : heldEnemyTags) {
                const auto ageMs = std::chrono::duration_cast<std::chrono::milliseconds>(tEnd - h.lastSeen).count();
                if (ageMs > kTrackHoldMs) continue;

                const bool bodyComplete = h.bodyComplete &&
                    std::chrono::duration_cast<std::chrono::milliseconds>(tEnd - h.bodyCompleteSeen).count() <= kBodyCompleteHoldMs;

                double tx = h.anchorX + offsetXPx;
                double ty = h.anchorY + offsetYPx;
                if (randOn && !bodyComplete) {
                    // Box ennemie absente ou incomplète (seul le tag est visible) : visée directe sur la tête
                    tx = h.anchorX + kTagAimOffsetXPx;
                    ty = h.anchorY + kTagAimOffsetPx;
                } else {
                    // Visée proportionnelle : même endroit du corps à toute distance ; sinon décalage fixe en pixels
                    const bool useBody = proportionalAim_.load() && !randOn && h.bodyHeight > 0.0 &&
                                         std::chrono::duration_cast<std::chrono::milliseconds>(tEnd - h.bodySeen).count() <= kBodyHoldMs;
                    if (useBody) {
                        ty = h.anchorY + h.bodyGap + h.bodyHeight * aimBodyPct_.load() / 100.0;
                    }
                }
                if (!isInsideRoi(h.anchorX, h.anchorY)) continue;

                const double dx = tx - cx0;
                const double dy = ty - cy0;
                const double d2 = (dx * dx + dy * dy) * (&h == accroche ? lockPoids * lockPoids : 1.0);
                if (d2 < bestDist2) {
                    bestDist2 = d2;
                    bestAgeMs = ageMs;
                    bestCible = {tx, ty, true};
                    bestBodyComplete = bodyComplete;
                    found = true;
                    const bool bodyKnown = h.bodyHeight > 0.0 &&
                        std::chrono::duration_cast<std::chrono::milliseconds>(tEnd - h.bodySeen).count() <= kBodyHoldMs;
                    bestAnchorX = h.anchorX;
                    bestAnchorY = h.anchorY;
                    bodyTop = h.bodyGap;
                    bodyTall = bodyKnown ? h.bodyHeight : 0.0;
                    bestHasBodyBox = bodyKnown && h.bodyW > 0.0 && h.bodyH > 0.0;
                    if (bestHasBodyBox) {
                        bestBodyRect = cv::Rect2d(h.anchorX + h.bodyOffX, h.anchorY + h.bodyOffY, h.bodyW, h.bodyH);
                    }
                }
            }

            // Priorité 2 : aucun tag ENEMY visible -> récupère les corps déjà calculés EN PARALLÈLE sur la MÊME frame
            // Seuil strict (0.62 acquisition / 0.50 maintien) pour bloquer les décors (feux tricolores, panneaux, caisses)
            if (!found && bodyFallbackOn && trackingActif_.load()) {
                collectBodyResults();
                bodyPostProcessed = true;
                std::vector<cv::Rect> freshPersonnes;
                freshPersonnes.reserve(frameBodyObjs.size());
                for (const auto &o : frameBodyObjs) {
                    if (o.type != KindObjet::Personne) continue;
                    const cv::Rect &r = o.rectangle;
                    if (isInsideRoi(r.x + r.width * 0.5, r.y + r.height * 0.5)) {
                        freshPersonnes.push_back(r);
                    }
                    if (!isValidFallbackBody(r)) continue;
                    const double rcx = r.x + r.width * 0.5;
                    const double rcy = r.y + r.height * 0.5;
                    HeldBody *bestHb = nullptr;
                    double bestD = 85.0;
                    for (auto &hb : heldBodies) {
                        const double hcx = hb.rect.x + hb.rect.width * 0.5;
                        const double hcy = hb.rect.y + hb.rect.height * 0.5;
                        const double d = std::hypot(rcx - hcx, rcy - hcy);
                        if (d < bestD) {
                            bestD = d;
                            bestHb = &hb;
                        }
                    }
                    const float minConf = (bestHb && bestHb->hits >= 2) ? kConfBodyHold : kConfBodyFallback;
                    if (o.confiance < minConf) continue;
                    if (bestHb) {
                        bestHb->rect = r;
                        bestHb->hits = std::min(10, bestHb->hits + 1);
                        bestHb->lastSeen = tEnd;
                    } else {
                        const int initHits = (o.confiance >= kConfBodyInstant) ? 2 : 1;
                        heldBodies.push_back({r, initHits, tEnd});
                    }
                }
                cachedPersonnes = std::move(freshPersonnes);
                heldBodies.erase(std::remove_if(heldBodies.begin(), heldBodies.end(), [&](const HeldBody &hb) {
                                     return std::chrono::duration_cast<std::chrono::milliseconds>(tEnd - hb.lastSeen).count() > 60;
                                 }),
                                 heldBodies.end());

                const void *corpsAccroche = nullptr;
                double corpsDist = kLockRayon;
                if (lockActif) {
                    for (const auto &hb : heldBodies) {
                        if (hb.lastSeen != tEnd || hb.hits < 2) continue;
                        const double d = std::hypot(hb.rect.x + hb.rect.width * 0.5 - lockPredX, hb.rect.y - lockPredY);
                        if (d < corpsDist) {
                            corpsDist = d;
                            corpsAccroche = &hb;
                        }
                    }
                }
                for (const auto &hb : heldBodies) {
                    if (hb.lastSeen != tEnd || hb.hits < 2) continue;
                    if (isAllyByTag(hb.rect)) continue;
                    const double tx = hb.rect.x + hb.rect.width * 0.5;
                    const double pctY = (proportionalAim_.load() && !randOn) ? (aimBodyPct_.load() / 100.0) : 0.20;
                    const double ty = hb.rect.y + hb.rect.height * pctY;
                    if (!isInsideRoi(tx, hb.rect.y + hb.rect.height * 0.5) && !isInsideRoi(tx, ty)) continue;
                    const double dx = tx - cx0;
                    const double dy = ty - cy0;
                    const double d2 = (dx * dx + dy * dy) * (&hb == corpsAccroche ? lockPoids * lockPoids : 1.0);
                    if (d2 < bestDist2) {
                        bestDist2 = d2;
                        bestAgeMs = 0;
                        bestCible = {tx, ty, true};
                        bestBodyComplete = false;
                        found = true;
                        bestAnchorX = tx;
                        bestAnchorY = hb.rect.y;
                        bodyTop = 0.0;
                        bodyTall = hb.rect.height;
                        bestHasBodyBox = true;
                        bestBodyRect = cv::Rect2d(hb.rect.x, hb.rect.y, hb.rect.width, hb.rect.height);
                    }
                }
            } else {
                heldBodies.clear();
            }
            if (found) {
                cibles.push_back(bestCible);
            }

            // 3) Contrôleur vectoriel PD (freinage dérivé + hystérésis stop = zéro cercles à l'acquisition)
            double rx = 0.0;
            double ry = 0.0;
            double errDx = 0.0;
            double errDy = 0.0;
            bool hasPred = false;
            bool inRandomZone = false;
            double predX = 0.0;
            double predY = 0.0;

            const double gainMult = trackingGain_.load();
            const double effGainScale = std::min(kGainScalePx, roiRad);
            // Commande stick uniquement sur détection fraîche (frame courante) : zéro poussée fantôme quand la cible meurt ou disparaît
            const bool trackFresh = found && bestAgeMs == 0;
            if (trackFresh && trackingActif_.load()) {
                // Même cible que précédemment : sa vitesse à l'écran sert à la retrouver à l'image suivante
                const bool meme = lockActif && depuisLock > 1e-4 &&
                                  std::hypot(bestAnchorX - lockPredX, bestAnchorY - lockPredY) < kLockRayon;
                lockVx = meme ? 0.6 * lockVx + 0.4 * std::clamp((bestAnchorX - lockX) / depuisLock, -2000.0, 2000.0) : 0.0;
                lockVy = meme ? 0.6 * lockVy + 0.4 * std::clamp((bestAnchorY - lockY) / depuisLock, -2000.0, 2000.0) : 0.0;
                lockX = bestAnchorX;
                lockY = bestAnchorY;
                lockSeen = tEnd;
                if (meme) temoinVu_[temoins::Verrou].store(temoins::maintenantMs());
            }

            if (trackFresh && trackingActif_.load()) {
                const auto nowFf = std::chrono::steady_clock::now();
                // Mesure la vitesse de rapprochement (dErr/dt) sur les détections fraîches
                if (hasPrevCible) {
                    const double jumpDist = std::hypot(bestCible.x - prevCibleX, bestCible.y - prevCibleY);
                    const double dtFf = std::chrono::duration<double>(nowFf - prevCibleTime).count();
                    if (jumpDist > kTargetJumpPx || dtFf > 0.12) {
                        dErrX = 0.0;
                        dErrY = 0.0;
                        worldVelX = 0.0;
                        worldVelY = 0.0;
                        randBlend = 0.0;
                        inDeadzone = false;
                    } else if (dtFf > 1e-4) {
                        double rawDx = (bestCible.x - prevCibleX) / dtFf;
                        double rawDy = (bestCible.y - prevCibleY) / dtFf;
                        if (std::abs(rawDx) < kVelDeadzone) rawDx = 0.0;
                        if (std::abs(rawDy) < kVelDeadzone) rawDy = 0.0;
                        rawDx = std::clamp(rawDx, -kVelMaxPxS, kVelMaxPxS);
                        rawDy = std::clamp(rawDy, -kVelMaxPxS, kVelMaxPxS);
                        dErrX = kVelLissage * dErrX + (1.0 - kVelLissage) * rawDx;
                        dErrY = kVelLissage * dErrY + (1.0 - kVelLissage) * rawDy;

                        // Reconstruit la vraie vitesse monde de la cible : v_target = dErr + 0.85 * v_cam
                        // Sur cible immobile : dErr ≈ -v_cam -> worldVel ≈ 0 (zéro oscillation)
                        // Sur cible en strafe : même si dErr ≈ 0, worldVel capte la vitesse réelle du strafe !
                        if (predictor.ready()) {
                            const double latEst = std::max(0.015, latencyMs_.load() / 1000.0);
                            const auto [camVx, camVy] = predictor.cameraVelocityAt(nowFf, latEst);
                            double rawWx = (bestCible.x - prevCibleX) / dtFf + 0.85 * camVx;
                            double rawWy = (bestCible.y - prevCibleY) / dtFf + 0.85 * camVy;
                            if (std::abs(rawWx) < 55.0) rawWx = 0.0;
                            if (std::abs(rawWy) < 55.0) rawWy = 0.0;
                            rawWx = std::clamp(rawWx, -450.0, 450.0);
                            rawWy = std::clamp(rawWy, -300.0, 300.0);
                            worldVelX = 0.50 * worldVelX + 0.50 * rawWx;
                            worldVelY = 0.50 * worldVelY + 0.50 * rawWy;
                        } else {
                            worldVelX = 0.0;
                            worldVelY = 0.0;
                        }
                    }
                }
                prevCibleX = bestCible.x;
                prevCibleY = bestCible.y;
                prevCibleTime = nowFf;
                hasPrevCible = true;

                const double baseTargetX = bestCible.x;
                const double baseTargetY = bestCible.y;
                predX = baseTargetX;
                predY = baseTargetY;

                // Le tir aléatoire ne s'applique que si la box ennemie apparaît complète ; sinon visée tête directe
                if (randOn && bestBodyComplete) {
                    const double dtRand = std::clamp(std::chrono::duration<double>(nowFf - lastRandTime).count(), 0.001, 0.1);
                    lastRandTime = nowFf;
                    const int rMode = randomAimMode_.load();
                    double cdx = 0.0, cdy = 0.0, rxZ = 0.0, ryZ = 0.0;
                    computeRandomZoneGeom(rMode,
                                          static_cast<double>(randomAimRadiusPx_.load()),
                                          static_cast<double>(randomRectWidthPx_.load()),
                                          static_cast<double>(randomRectHeightPx_.load()),
                                          offsetXPx,
                                          offsetYPx,
                                          randomOffsetXPx_.load(),
                                          randomOffsetYPx_.load(),
                                          cdx, cdy, rxZ, ryZ);
                    const double baseDist = std::hypot(baseTargetX - cx0, baseTargetY - cy0);
                    const double lockDist = std::max(32.0, std::max(rxZ, ryZ) * 1.6);
                    if (baseDist <= lockDist) {
                        randBlend = std::min(1.0, randBlend + dtRand / 0.18);
                        randOsc.stepZone(rMode, dtRand, rxZ, ryZ);
                    } else {
                        randBlend = std::max(0.0, randBlend - dtRand / 0.12);
                    }
                    predX += (cdx + randOsc.curX) * randBlend;
                    predY += (cdy + randOsc.curY) * randBlend;
                    const double zcx = baseTargetX + cdx;
                    const double zcy = baseTargetY + cdy;
                    if (rMode == 3) {
                        inRandomZone = std::abs(cx0 - zcx) <= rxZ + 4.0 && std::abs(cy0 - zcy) <= ryZ + 4.0;
                    } else {
                        const double nx = (cx0 - zcx) / std::max(1.0, rxZ + 4.0);
                        const double ny = (cy0 - zcy) / std::max(1.0, ryZ + 4.0);
                        inRandomZone = (nx * nx + ny * ny) <= 1.0;
                    }
                } else {
                    randOsc.reset();
                    randBlend = 0.0;
                    lastRandTime = nowFf;
                }
                hasPred = true;

                errDx = predX - cx0;
                errDy = predY - cy0;
                // Compense le mouvement caméra déjà commandé, EN TENANT COMPTE du déplacement de la cible pendant la latence :
                // - Sur cible immobile (worldVel ≈ 0) : coupe net avant de dépasser (anti-oscillation)
                // - Sur cible en strafe : ne soustrait plus la vitesse caméra qui suit déjà le déplacement de l'ennemi !
                const double latency = latencyMs_.load() / 1000.0;
                const bool compensate = latency > 0.0 && predictor.ready();
                const bool useChaseBoost = chaseBoostEnabled_.load();
                if (compensate) {
                    const auto [movedX, movedY] = predictor.pending(nowFf, latency);
                    const double netMovedX = movedX - (useChaseBoost ? worldVelX * latency : 0.0);
                    const double netMovedY = movedY - (useChaseBoost && worldVelY < 0.0 ? worldVelY * latency : 0.0);
                    if (errDx * netMovedX > 0.0) {
                        errDx -= std::copysign(std::min(std::abs(netMovedX), std::abs(errDx)), errDx);
                    }
                    if (errDy * netMovedY > 0.0) {
                        errDy -= std::copysign(std::min(std::abs(netMovedY), std::abs(errDy)), errDy);
                    }
                }
                const double rawDist = std::hypot(errDx, errDy);

                // Hystérésis Schmitt : stop net sous kStopDeadzonePx, ne ré-engage qu'au-delà de kStartDeadzonePx
                // (si la cible strafe activement, garde le verrouillage fluide sans micro-arrêt)
                const bool activeStrafe = useChaseBoost && std::abs(worldVelX) >= 75.0;
                if (activeStrafe) {
                    inDeadzone = false;
                } else if (inDeadzone) {
                    if (rawDist > kStartDeadzonePx) inDeadzone = false;
                } else {
                    if (rawDist <= kStopDeadzonePx) inDeadzone = true;
                }

                if (!inDeadzone) {
                    // PD asymétrique + anticipation vitesse monde :
                    // - Rapprochement (err * dErr < 0) : freinage PD toujours actif (anti-oscillation)
                    // - Strafe / poursuite : avance proportionnelle à la vraie vitesse monde (jamais vers le bas : zéro à-coup à la mort)
                    const double brakeSec = kBrakeSec * std::clamp(1.0 - (compensate ? latency / 0.070 : 0.0), 0.35, 1.0);
                    double effErrX = errDx;
                    double effErrY = errDy;
                    if (useChaseBoost && std::abs(worldVelX) >= 60.0 && (errDx * worldVelX >= 0.0 || std::abs(errDx) <= 14.0)) {
                        effErrX += std::clamp(worldVelX * kWorldLeadSec, -kChaseMaxLeadPx, kChaseMaxLeadPx);
                    } else if (errDx * dErrX < 0.0) {
                        const double brake = std::clamp(dErrX * brakeSec, -std::abs(errDx), std::abs(errDx));
                        effErrX += brake;
                    } else if (useChaseBoost && errDx * dErrX > 0.0 && rawDist > 12.0) {
                        const double lead = std::clamp(dErrX * kChaseLeadSec, -kChaseMaxLeadPx, kChaseMaxLeadPx);
                        effErrX += lead;
                    }
                    if (useChaseBoost && worldVelY <= -60.0 && errDy <= 0.0) {
                        effErrY += std::clamp(worldVelY * (kWorldLeadSec * 0.7), -kChaseMaxLeadPx, 0.0);
                    } else if (errDy * dErrY < 0.0) {
                        const double brake = std::clamp(dErrY * brakeSec, -std::abs(errDy), std::abs(errDy));
                        effErrY += brake;
                    } else if (useChaseBoost && errDy * dErrY > 0.0 && errDy < 0.0 && rawDist > 12.0) {
                        const double lead = std::clamp(dErrY * kChaseLeadSec, -kChaseMaxLeadPx, kChaseMaxLeadPx);
                        effErrY += lead;
                    }

                    const double effDist = std::hypot(effErrX, effErrY);
                    if (effDist > 1.5) {
                        const double activeDist = std::max(0.0, effDist - kStopDeadzonePx * 0.5);
                        const double ramp = std::clamp(activeDist / kSoftRampPx, 0.0, 1.0);
                        const double norm = std::clamp(activeDist / std::max(1.0, effGainScale - kStopDeadzonePx), 0.0, 1.0);
                        const double maxCap = useChaseBoost ? kHardMaxStick : kNomMaxStick;
                        const double dynCap = std::clamp(kNomMaxStick * std::max(0.80, gainMult), 50.0, maxCap);
                        const double mag = std::min(dynCap,
                                                    (kStickDeadzoneComp * ramp) +
                                                        (kNomMaxStick - kStickDeadzoneComp) * std::pow(norm, kStickGamma) * gainMult);
                        rx = titan::clampStick((effErrX / effDist) * mag);
                        ry = titan::clampStick((effErrY / effDist) * mag);
                    }
                }
            } else if (!found || !trackingActif_.load()) {
                hasPrevCible = false;
                dErrX = 0.0;
                dErrY = 0.0;
                worldVelX = 0.0;
                worldVelY = 0.0;
                inDeadzone = false;
                randOsc.reset();
                randBlend = 0.0;
                lastRandTime = std::chrono::steady_clock::now();
            }

            if (trackFresh && trackingActif_.load()) {
                smoothRx = kSmoothStick * smoothRx + (1.0 - kSmoothStick) * rx;
                smoothRy = kSmoothStick * smoothRy + (1.0 - kSmoothStick) * ry;
                wasLocked = true;
            } else {
                // Arrêt net dès que le tag n'est plus vu sur la frame courante : le curseur reste exactement où il est
                smoothRx = 0.0;
                smoothRy = 0.0;
                wasLocked = false;
            }

            // Enregistrement / calibration du recul : aucun tracking envoyé pendant la mesure
            const bool recording = recoilRecorder_.active();
            const bool calibrating = stickCalibrator_.active();
            double calibRy = 0.0;
            if (calibrating) {
                const cv::Mat measure = slot.isNv12
                    ? cv::Mat(frameH, frameW, CV_8UC1, const_cast<uint8_t *>(slot.data.data))
                    : slot.data;
                const double tCap = std::chrono::duration<double>(slot.stamp.time_since_epoch()).count();
                const auto calib = stickCalibrator_.update(measure, tCap);
                calibRy = calib.ry;
                if (!calib.message.empty()) logMessage(QString::fromStdString(calib.message));
            }

            const auto [testActive, testRemSec] = getTestRotate();
            int written = 0;
            double sentRx = titan::clampStick(smoothRx);
            double sentRy = titan::clampStick(smoothRy);
            if (recording) {
                // Aucune correction pendant la mesure : on veut le recul de l'arme seul
                sentRx = 0.0;
                sentRy = 0.0;
            }
            if (calibrating) {
                sentRx = 0.0;
                sentRy = calibRy;
            }
            if (testActive) {
                sentRx = kTestRotateStick;
                sentRy = 0.0;
                written = t2.send({1.0, sentRx, sentRy});
                testRotateWasActive = true;
            } else if (testRotateWasActive) {
                sentRx = 0.0;
                sentRy = 0.0;
                smoothRx = 0.0;
                smoothRy = 0.0;
                written = t2.send({1.0, 0.0, 0.0});
                testRotateWasActive = false;
                std::cerr << "[Test HID] Fin rotation droite (reset {1.0, 0.0})\n";
            } else {
                // Toujours cv_flag=1.0 pour garantir la remise à zéro (0.0, 0.0) même avec input_test.gpc
                // 4e et 5e valeurs : recul vertical et horizontal de l'arme, appliqué par le script quand L2 + R2 sont maintenus
                const double recul = (recording || calibrating) ? 0.0 : recoilPct_.load();
                const double reculX = (recording || calibrating) ? 0.0 : recoilXPct_.load();
                const double rapide = (!calibrating && rapidFire_.load()) ? 1.0 : 0.0;
                // Tir automatique (réglé par arme dans l'onglet Armes)
                const bool allowed = autoFire_.load() && trackingActif_.load() && !recording && !calibrating;
                const auto nowFire = std::chrono::steady_clock::now();
                if (!allowed) {
                    fireUntil = std::chrono::steady_clock::time_point{};
                } else if (trackFresh) {
                    const double margin = autoFireRadiusPx_.load() * (wasFiring ? 1.5 : 1.0);
                    // 1) Viseur directement dans le rectangle ennemi (box corps complète)
                    const bool onEnemyBox = bestHasBodyBox &&
                                            cx0 >= (bestBodyRect.x - 4.0) &&
                                            cx0 <= (bestBodyRect.x + bestBodyRect.width + 4.0) &&
                                            cy0 >= (bestBodyRect.y - 4.0) &&
                                            cy0 <= (bestBodyRect.y + bestBodyRect.height + 4.0);
                    // 2) Fallback corps si hauteur connue sans box complète
                    const double aimOffX = cx0 - bestAnchorX;
                    const double depth = cy0 - bestAnchorY;
                    const bool onBody = !onEnemyBox && bodyTall > 0.0 && std::abs(aimOffX) <= 0.18 * bodyTall &&
                                        depth >= bodyTop && depth <= bodyTop + 0.65 * bodyTall;
                    // 3) Dans la marge du point visé (ou de la zone aléatoire)
                    const double distPred = std::hypot(errDx, errDy);
                    const double distBase = std::hypot(bestCible.x - cx0, bestCible.y - cy0);
                    const bool inMargin = (distPred <= margin || distBase <= margin || inRandomZone);
                    // 4) En approche directe vers la cible : pré-tir ~90 ms avant d'entrer dans la marge (compense la latence gâchette)
                    bool approachingTarget = false;
                    if (!inMargin && hasPrevCible && distPred > margin && distPred <= std::max(margin * 2.2, 85.0)) {
                        const double radialVel = (errDx * dErrX + errDy * dErrY) / std::max(1.0, distPred);
                        if (radialVel < -60.0) {
                            const double timeToMarginSec = (distPred - margin) / (-radialVel);
                            if (timeToMarginSec <= 0.090) approachingTarget = true;
                        }
                    }
                    if (onEnemyBox || onBody || inMargin || approachingTarget) {
                        const int burstMs = std::max(40, autoFireBurstMs_.load());
                        fireUntil = nowFire + std::chrono::milliseconds(burstMs);
                    }
                }
                // Auto-reload (1.0 quand les munitions passent sous le seuil configuré et option cochée)
                // Duel : un ennemi vu dans les 300 dernières ms
                if (!trackingActif_.load() || recording || calibrating) {
                    duelUntil = std::chrono::steady_clock::time_point{};
                } else if (trackFresh) {
                    duelUntil = nowFire + std::chrono::milliseconds(300);
                }
                const bool duel = nowFire < duelUntil;
                // En duel avec le changement d'arme actif, on ne recharge pas
                const double recharger = (!recording && !calibrating && autoReloadSignal_.load() &&
                                          !(autoSwitch_.load() && duel)) ? 1.0 : 0.0;
                // Spam coup de couteau auto R3 (toujours, ou uniquement si L2 maintenu)
                // Inspecte directement TOUS les corps détectés sur la frame (y compris si le tag est hors ROI ou caché par un autre ennemi)
                const bool meleeAllowed = autoMeleeEnabled_.load() && trackingActif_.load() && !recording && !calibrating;
                if (!meleeAllowed) {
                    meleeHits = 0;
                    meleeHoldUntil = std::chrono::steady_clock::time_point{};
                } else {
                    collectBodyResults();
                    const double minH = frameH * (autoMeleeHeightPct_.load() / 100.0);
                    bool closeEnemySeen = false;
                    float bestCloseConf = 0.0f;
                    double bestClosePct = 0.0;

                    auto evalCloseRect = [&](const cv::Rect2d &rc, double estTall, float conf) {
                        if (rc.width < frameW * 0.07 || rc.height < frameH * 0.18) return;
                        // Si le bas de la boîte est coupé par l'arme ou le bas de l'écran, la largeur révèle la vraie proximité
                        const bool cutLow = (rc.y + rc.height >= frameH * 0.62);
                        double effH = std::max(rc.height, estTall);
                        if (cutLow) {
                            effH = std::max(effH, rc.width * 2.2);
                        }
                        if (effH < minH) return;
                        const bool inFront = cx0 >= (rc.x - 110.0) &&
                                             cx0 <= (rc.x + rc.width + 110.0) &&
                                             cy0 >= (rc.y - 100.0) &&
                                             cy0 <= (rc.y + rc.height + 130.0);
                        if (!inFront) return;
                        closeEnemySeen = true;
                        bestCloseConf = std::max(bestCloseConf, conf);
                        bestClosePct = std::max(bestClosePct, (effH / double(frameH)) * 100.0);
                    };

                    for (const auto &o : frameBodyObjs) {
                        if (o.type != KindObjet::Personne || o.confiance < 0.45f) continue;
                        if (isAllyByTag(o.rectangle)) continue;
                        evalCloseRect(cv::Rect2d(o.rectangle.x, o.rectangle.y, o.rectangle.width, o.rectangle.height),
                                      0.0, o.confiance);
                    }
                    if (!closeEnemySeen && trackFresh && bestHasBodyBox) {
                        evalCloseRect(bestBodyRect, bodyTall, 0.70f);
                    }

                    if (closeEnemySeen) {
                        meleeHits = std::min(10, meleeHits + ((bestCloseConf >= 0.55f) ? 2 : 1));
                        if (meleeHits >= 2) {
                            meleeHoldUntil = nowFire + std::chrono::milliseconds(250);
                            if (nowFire - lastMeleeLog >= std::chrono::seconds(1)) {
                                lastMeleeLog = nowFire;
                                logMessage(QString("[Couteau] Ennemi tres proche (%1% ecran, conf=%2) -> spam R3")
                                               .arg(int(std::round(bestClosePct)))
                                               .arg(bestCloseConf, 0, 'f', 2));
                            }
                        }
                    } else {
                        meleeHits = 0;
                    }
                }
                const bool meleeActive = meleeAllowed && nowFire < meleeHoldUntil;
                // La rafale se poursuit pendant sa durée minimale configurée pour cette arme (résiste au flash du canon)
                const bool fire = allowed && !meleeActive && nowFire < fireUntil;
                wasFiring = fire;
                // 7e et 8e valeurs : auto-strafe (amplitude du stick, puis durée d'un côté en pas de 50 ms,
                // les valeurs envoyées étant bornées à 100). Le script ne l'applique que pendant le tir.
                const bool strafeAllowed = autoStrafe_.load() && trackingActif_.load() && !recording && !calibrating;
                if (!strafeAllowed) {
                    strafeUntil = std::chrono::steady_clock::time_point{};
                } else if (trackFresh) {
                    strafeUntil = nowFire + std::chrono::milliseconds(300); // tolère quelques images sans ennemi
                }
                const bool strafing = strafeAllowed && !meleeActive && nowFire < strafeUntil;
                const double strafe = strafing ? double(strafeForce_.load()) : 0.0;
                const double strafePas = strafing ? double(strafeMs_.load() / 50) : 0.0;
                predictor.record(std::chrono::steady_clock::now(), sentRx, sentRy);
                if (wasCalibrating && !calibrating) predictor.load(calibrationPath); // nouvelle calibration
                wasCalibrating = calibrating;
                // Tous les oui/non tiennent dans un seul mot (poids définis dans titan_hid.hpp)
                const bool enDuel = duel && !meleeActive;
                const int balles = ammoConfirmed_.load();
                int etats = 0;
                if (rapide > 0.0) etats |= titan::kTirRapide;
                if (fire) etats |= titan::kTirAuto;
                if (recharger > 0.0) etats |= titan::kRecharger;
                if (meleeActive) etats |= autoMeleeRequireAds_.load() ? titan::kCouteauVisee : titan::kCouteau;
                if (enDuel) etats |= titan::kDuel;
                if (duelPose_.load() == 1) etats |= titan::kAccroupi;
                // Dropshot : ennemi ni trop loin ni trop près, d'après sa taille à l'écran (inconnue = pas de dropshot)
                double tailleEnnemi = std::max(bodyTall, bestHasBodyBox ? bestBodyRect.height : 0.0);
                // Bas du corps caché par l'arme ou hors écran : la largeur révèle la vraie proximité
                if (bestHasBodyBox && bestBodyRect.y + bestBodyRect.height >= frameH * 0.62) {
                    tailleEnnemi = std::max(tailleEnnemi, bestBodyRect.width * 2.2);
                }
                const double taillePct = 100.0 * tailleEnnemi / frameH;
                const int dropMin = dropMinPct_.load();
                const int dropMax = dropMaxPct_.load();
                const bool aDistance = (dropMin == 0 && dropMax >= 100) ||
                                       (trackFresh && tailleEnnemi > 0.0 && taillePct >= dropMin &&
                                        (dropMax >= 100 || taillePct <= dropMax));
                if (!enDuel || (trackFresh && !aDistance)) {
                    dropUntil = std::chrono::steady_clock::time_point{};
                } else if (aDistance) {
                    dropUntil = nowFire + std::chrono::milliseconds(300);
                }
                if (duelPose_.load() == 2 && nowFire < dropUntil) etats |= titan::kAllonge;
                if (autoSwitch_.load() && balles <= switchAmmo_.load()) etats |= titan::kPresqueVide; // -1 = illisible
                // Ping : le jeu marque ce qui est sous le viseur, il faut donc être dessus (3 images de suite)
                const bool surEnnemi =
                    trackFresh && ((bestHasBodyBox && bestBodyRect.contains(cv::Point2d(cx0, cy0))) ||
                                   std::hypot(bestCible.x - cx0, bestCible.y - cy0) <= 40.0);
                pingVues = (autoPing_.load() && enDuel && surEnnemi) ? std::min(pingVues + 1, 3) : 0;
                if (pingVues >= 3 && nowFire >= pingNext) {
                    pingUntil = nowFire + std::chrono::milliseconds(150);
                    pingNext = nowFire + std::chrono::seconds(pingDelai_.load());
                }
                if (autoPing_.load() && enDuel && nowFire < pingUntil) etats |= titan::kPing;
                // Témoins à l'écran : ce qui est demandé au Titan Two à cet instant
                const int64_t vuMs = temoins::maintenantMs();
                const auto temoin = [&](temoins::Fonction f, bool declenche) {
                    if (declenche) temoinVu_[f].store(vuMs);
                };
                temoin(temoins::TirAuto, fire);
                temoin(temoins::Couteau, meleeActive);
                temoin(temoins::Recharge, recharger > 0.0);
                temoin(temoins::Strafe, strafing);
                temoin(temoins::Changement, enDuel && (etats & titan::kPresqueVide));
                temoin(temoins::Posture, enDuel && (etats & (titan::kAccroupi | titan::kAllonge)));
                temoin(temoins::Ping, etats & titan::kPing);
                written = t2.send({1.0, sentRx, sentRy, recul, reculX, double(etats), strafe, strafePas});
            }

            // 4) APRÈS envoi Titan Two : récupère les corps déjà calculés en parallèle (zéro attente avant envoi T2 !)
            std::vector<cv::Rect> personnes;
            std::vector<cv::Rect> displayEnemyTags;
            std::vector<cv::Rect> displayAllyTags;
            std::vector<cv::Rect> corpsEnnemis;
            std::vector<cv::Rect> corpsAllies;

            const bool aimNeedsBody = (proportionalAim_.load() || randOn || autoFire_.load() || autoMeleeEnabled_.load() || duelPose_.load() == 2 || autoPing_.load()) && trackingActif_.load() && !heldEnemyTags.empty();
            if (overlaysOn) {
                if (needEnemies) {
                    displayEnemyTags.reserve(heldEnemyTags.size());
                    for (const auto &h : heldEnemyTags) displayEnemyTags.push_back(h.rect);
                }
                if (needAllies) {
                    displayAllyTags.reserve(heldAllyTags.size());
                    for (const auto &h : heldAllyTags) {
                        if (isInsideRoi(h.rect.x + h.rect.width * 0.5, h.rect.y + h.rect.height * 0.5)) {
                            displayAllyTags.push_back(h.rect);
                        }
                    }
                }
            }

            const bool needBodyModel = needGeneric || !displayEnemyTags.empty() || !displayAllyTags.empty() || aimNeedsBody;
            if (needBodyModel || bodyConsumedThisFrame) {
                if (bodyDispatched && !bodyPostProcessed) {
                    collectBodyResults();
                    std::vector<cv::Rect> freshPersonnes;
                    std::vector<cv::Rect> allBodies; // y compris ceux dont le centre sort de la zone (ennemi proche)
                    freshPersonnes.reserve(frameBodyObjs.size());
                    for (const auto &o : frameBodyObjs) {
                        if (o.type == KindObjet::Personne) {
                            const cv::Rect &r = o.rectangle;
                            allBodies.push_back(r);
                            if (isInsideRoi(r.x + r.width * 0.5, r.y + r.height * 0.5)) {
                                freshPersonnes.push_back(r);
                            }
                        }
                    }
                    cachedPersonnes = std::move(freshPersonnes);

                    // Rattache à chaque tag ennemi le corps le plus proche en dessous de lui
                    for (auto &h : heldEnemyTags) {
                        const cv::Rect *best = nullptr;
                        double bestD = kAssocMaxDy;
                        for (const auto &p : allBodies) {
                            const double dx = std::abs(p.x + p.width * 0.5 - h.anchorX);
                            const double d = dx + std::abs(p.y - h.anchorY);
                            if (p.y >= h.anchorY - 20.0 && dx < kAssocMaxDx && d < bestD) {
                                bestD = d;
                                best = &p;
                            }
                        }
                        if (!best) continue;
                        double height = best->height;
                        const bool touchesBottom = (best->y + best->height >= roiRect.y + roiRect.height - 4);
                        // Corps coupé par le bas de la zone analysée : hauteur estimée d'après la largeur
                        if (touchesBottom) {
                            height = std::max(height, best->width * 2.5);
                        }
                        const bool closeToTag = (best->y - h.anchorY <= 120.0);
                        const bool fullAspect = (best->height >= best->width * 1.25) ||
                                                (touchesBottom && best->height >= best->width * 0.90 && best->height >= 90);
                        if (closeToTag && best->width >= 10 && best->height >= 32 && fullAspect) {
                            h.bodyComplete = true;
                            h.bodyCompleteSeen = tEnd;
                        }
                        const bool recent = tEnd - h.bodySeen < std::chrono::milliseconds(kBodyHoldMs);
                        const double keep = recent ? 0.5 : 0.0; // lissage : évite que le point visé tremble
                        h.bodyGap = keep * h.bodyGap + (1.0 - keep) * (best->y - h.anchorY);
                        h.bodyHeight = keep * h.bodyHeight + (1.0 - keep) * height;
                        h.bodyOffX = keep * h.bodyOffX + (1.0 - keep) * (best->x - h.anchorX);
                        h.bodyOffY = keep * h.bodyOffY + (1.0 - keep) * (best->y - h.anchorY);
                        h.bodyW = keep * h.bodyW + (1.0 - keep) * best->width;
                        h.bodyH = keep * h.bodyH + (1.0 - keep) * best->height;
                        h.bodySeen = tEnd;
                    }
                }
                if (overlaysOn) personnes = cachedPersonnes;
            } else {
                cachedPersonnes.clear();
            }

            if (overlaysOn) {
                // Association visuelle corps <-> tags (rouge = ennemi, bleu = allié)
                corpsEnnemis.reserve(displayEnemyTags.size());
                corpsAllies.reserve(displayAllyTags.size());

                auto findAssociatedBody = [&](const cv::Rect &tagRect) -> const cv::Rect * {
                    const double tCx = tagRect.x + tagRect.width * 0.5;
                    const double tY2 = tagRect.y + tagRect.height;
                    const cv::Rect *bestBody = nullptr;
                    double bestD = 1e18;
                    for (const auto &p : personnes) {
                        const double pCx = p.x + p.width * 0.5;
                        const double pY1 = p.y;
                        if (pY1 >= tY2 - 20.0 && std::abs(pCx - tCx) < kAssocMaxDx) {
                            const double d = std::abs(pCx - tCx) + std::abs(pY1 - tY2);
                            if (d < bestD && d < kAssocMaxDy) {
                                bestD = d;
                                bestBody = &p;
                            }
                        }
                    }
                    return bestBody;
                };

                for (const auto &t : displayEnemyTags) {
                    if (const cv::Rect *bestBody = findAssociatedBody(t)) {
                        corpsEnnemis.push_back(*bestBody);
                    }
                }
                for (const auto &a : displayAllyTags) {
                    if (const cv::Rect *bestBody = findAssociatedBody(a)) {
                        corpsAllies.push_back(*bestBody);
                    }
                }
                if (needEnemies && bodyFallbackOn) {
                    for (const auto &hb : heldBodies) {
                        if (hb.lastSeen != tEnd || hb.hits < 2 || isAllyByTag(hb.rect)) continue;
                        if (std::find(corpsEnnemis.begin(), corpsEnnemis.end(), hb.rect) == corpsEnnemis.end()) {
                            corpsEnnemis.push_back(hb.rect);
                        }
                    }
                }
            }

            ++yoloCount;
            const auto nowYolo = std::chrono::steady_clock::now();
            const double yDt = std::chrono::duration<double>(nowYolo - yoloT0).count();
            if (yDt >= 0.5) {
                fps = yoloCount / yDt;
                yoloCount = 0;
                yoloT0 = nowYolo;
                yoloFpsAtomic_.store(fps);
            }

            const QString testBanner = testActive
                                           ? QString(" | TEST T2:+%1 (%2s)")
                                                 .arg(kTestRotateStick, 0, 'f', 0)
                                                 .arg(testRemSec, 0, 'f', 1)
                                           : QString();

            const QString msg = QString(
                "T2:%1(%2) TRK:%3(%4x Y:+%5px) | IA:%6 DISP:%7 | E:%8 A:%9 | d:%10,%11 | rx:%12 ry:%13%14")
                .arg(t2.isOpen() ? "OK" : "OFF")
                .arg(written)
                .arg(trackingActif_.load() ? "ON" : "OFF")
                .arg(gainMult, 0, 'f', 2)
                .arg(offsetYPx, 0, 'f', 0)
                .arg(fps, 0, 'f', 0)
                .arg(dispFps_.load(), 0, 'f', 0)
                .arg(displayEnemyTags.size())
                .arg(displayAllyTags.size())
                .arg(errDx, 0, 'f', 0)
                .arg(errDy, 0, 'f', 0)
                .arg(sentRx, 0, 'f', 1)
                .arg(sentRy, 0, 'f', 1)
                .arg(testBanner);

            {
                std::lock_guard<std::mutex> verrou(mutex_);
                roiRectRecu_ = overlayZoneRect;
                personnesRecues_ = std::move(personnes);
                corpsAlliesRecus_ = std::move(corpsAllies);
                corpsEnnemisRecus_ = std::move(corpsEnnemis);
                tagsAlliesRecus_ = std::move(displayAllyTags);
                tagsRecus_ = std::move(displayEnemyTags);
                ciblesRecues_ = std::move(cibles);
                randomZoneActiveRecu_ = (found && randOn && bestBodyComplete);
                hasPredRecu_ = hasPred;
                predXRecu_ = predX;
                predYRecu_ = predY;
                statusRecu_ = msg;
            }
        }

        {
            std::lock_guard<std::mutex> lk(bodyMtx);
            bodyStop = true;
        }
        bodyCv.notify_one();
        if (bodyWorker.joinable()) {
            bodyWorker.join();
        }

        t2.send({1.0, 0.0, 0.0});
    }

    static constexpr int kRingSize = 4;

    std::atomic<int> camIndex_{0};
    int titanIndex_ = 0;
    int gpuIndex_ = -1;

    // Widgets IHM (Gauche: Elgato D3D11 / Image de test | Droite: Configuration fixe | Bas: Logs fixe)
    QStackedWidget *leftStack_ = nullptr;
    VideoViewport *viewport_ = nullptr;
    AimTestPreviewWidget *aimPreview_ = nullptr;
    QFrame *configPanel_ = nullptr;
    QFrame *logPanel_ = nullptr;
    QStackedWidget *gameConfigStack_ = nullptr;
    QCheckBox *aimCheckBox_ = nullptr;
    std::vector<std::function<void()>> uiSync_; // boutons à choix unique à tenir à jour
    QCheckBox *overlayCheckBox_ = nullptr;
    QSlider *offsetXSlider_ = nullptr;
    QSlider *offsetYSlider_ = nullptr;
    QLabel *offsetXValLbl_ = nullptr;
    QLabel *offsetYValLbl_ = nullptr;
    QSlider *randOffXSlider_ = nullptr;
    QSlider *randOffYSlider_ = nullptr;
    QLabel *randOffXValLbl_ = nullptr;
    QLabel *randOffYValLbl_ = nullptr;
    QSlider *randRectWSlider_ = nullptr;
    QSlider *randRectHSlider_ = nullptr;
    QLabel *randRectWValLbl_ = nullptr;
    QLabel *randRectHValLbl_ = nullptr;
    QSlider *gainSlider_ = nullptr;
    QLabel *aimScopeLbl_ = nullptr;
    WeaponStore::Aim defaultAim_{1.0, false, 25, 350};
    QLabel *gainValLbl_ = nullptr;
    QPushButton *testPreviewBtn_ = nullptr;
    QPushButton *randPreviewBtn_ = nullptr;
    QComboBox *captureCombo_ = nullptr;
    QComboBox *gameCombo_ = nullptr;
    QLabel *t2StatusLbl_ = nullptr;
    QLabel *capStatusLbl_ = nullptr;
    QPlainTextEdit *logView_ = nullptr;
    std::atomic<bool> testPreviewActive_{false};
    int lastUiT2State_ = -1;
    int lastWindowedProfile_ = 1;
    bool wasMaximized_ = true; // état de la fenêtre avant le plein écran
    QString lastUiCapKey_;
    std::atomic<bool> t2ConnectedAtomic_{false};
    std::atomic<bool> captureConnectedAtomic_{false};
    std::atomic<bool> captureStartedAtomic_{false};
    std::atomic<bool> camRestartRequested_{false};
    std::mutex capInfoMutex_;
    QString captureDeviceName_;
    std::vector<GameProfile> games_;
    std::atomic<int> activeGameIdx_{0};
    std::atomic<bool> gameReloadRequested_{false};
    std::mutex crosshairMutex_;
    CrosshairConfig crosshairCfg_;
    std::mutex aimOverlayMutex_;
    AimOverlayConfig aimOverlayCfg_;
    std::atomic<int> roiShapeAtomic_{0};    // 0 = Carré, 1 = Rond
    std::atomic<int> roiRadiusAtomic_{320}; // Rayon ROI en pixels (défaut = 320 px -> zone 640x640)
    DisplayOverlayConfig displayCfg_;
    std::atomic<bool> hudVisibleAtomic_{true};
    std::atomic<int> hudPositionAtomic_{0};
    QString lastHudKey_;

#ifdef _WIN32
    HWND hwnd_ = nullptr;
    bool renderStarted_ = false;
#endif
    std::atomic<int> pendingW_{1280};
    std::atomic<int> pendingH_{720};
    std::atomic<bool> resizeDirty_{false};
    std::atomic<bool> showHud_{true};
    std::atomic<bool> showOverlays_{true};
    std::atomic<bool> overlayDirty_{false};
    std::atomic<bool> vsync_{true}; // VSync matérielle sur 165 Hz par défaut (touche V pour DirectFlip/VRR sans VSync)

    // Texture HUD rendue à 10 Hz sur le thread Qt + badges statiques ALLY/ENEMY
    std::mutex hudMutex_;
    QImage hudImg_;
    QImage badgeAllyImg_;
    QImage badgeEnemyImg_;
    QString lastHudText_;
    std::atomic<bool> hudDirty_{false};

    // Signal réveil thread D3D11
    std::mutex dispMutex_;
    std::condition_variable dispCv_;
    std::atomic<uint64_t> dispNotifySeq_{0};
    std::atomic<long> overlayNotifySeq_{0};
    std::atomic<double> dispFps_{0.0};
    std::atomic<double> capFpsAtomic_{0.0};
    std::atomic<double> yoloFpsAtomic_{0.0};

    // Ring buffer 4 slots pré-alloués partagé capture -> D3D11 + worker YOLO (zéro malloc !)
    std::mutex capMutex_;
    std::condition_variable capCv_;
    std::array<FrameSlot, kRingSize> ring_;
    int latestIdx_ = -1;
    int dispSlot_ = 0;
    int workerSlot_ = -1;
    uint64_t capSeq_ = 0;
    double capFps_ = 0.0;
    std::atomic<bool> capError_{false};
    std::atomic<bool> roiActif_{false}; // FULL par défaut : échelle 1:1 avec l'entraînement de best.onnx (Z pour ROI 640)
    std::atomic<bool> trackingActif_{true}; // Tracking tag ENEMY -> Titan Two (touche G pour ON/OFF)
    std::atomic<double> trackingGain_{1.0}; // Multiplicateur vitesse en direct (Flèche Haut/Bas ou +/-)
    std::atomic<bool> proportionalAim_{false}; // point visé en % de la hauteur du corps détecté
    bool proportionalBeforeRandom_ = false;    // mémorise proportionalAim_ avant activation du tir aléatoire
    std::atomic<int> aimBodyPct_{8};           // 0 = haut du corps, 100 = bas
    std::atomic<Demarrage> demarrage_{Demarrage::EnCours};
    QPushButton *saveFavBtn_ = nullptr;
    QPushButton *loadFavBtn_ = nullptr;
    std::thread weaponNameThread_;
    std::mutex weaponNameMutex_;
    QString weaponName_; // dernier nom lu à l'écran
    std::atomic<int> ammoSeen_{-1}; // munitions lues à l'écran, -1 si illisible
    // Suivi du message RELOAD (thread UI)
    QString reloadWeapon_, ammoCandidateWeapon_;
    int ammoCandidate_ = -1, ammoStable_ = -1;
    std::chrono::steady_clock::time_point ammoSince_{};
    std::map<QString, int> magSize_;
    WeaponStore magStore_{QString::fromStdString((getExecutableDir() / "recoil" / "armes.json").u8string())};
    QTimer *reloadOffTimer_ = nullptr;
    bool reloadActive_ = false; // chargeur sous le seuil au passage précédent
    std::chrono::steady_clock::time_point weaponSince_{}, belowSince_{};
    bool autoReloadWasLow_ = false;
    std::atomic<bool> autoReloadSignal_{false}; // 1.0 envoyé au GPC quand auto-reload actif et seuil atteint
    std::chrono::steady_clock::time_point reloadLowSince_{};
    bool noticeLoaded_ = false;
    std::atomic<int> latencyMs_{60};           // retard compensé par la visée (0 = désactivé)
    std::atomic<bool> autoFire_{false};        // tire quand la cible est accrochée (L2 maintenu)
    std::atomic<int> autoFireRadiusPx_{25};    // écart maximal entre le viseur et le point visé
    std::atomic<int> autoFireBurstMs_{350};    // une fois lancé, le tir dure au moins ce temps
    std::atomic<bool> chaseBoostEnabled_{true}; // Boost de poursuite + plafond 100 % sur cibles proches rapides
    std::atomic<bool> bodyFallbackAim_{true};   // Accroche soldats confirmés (hors alliés) dans tout le ROI avant tag jaune
    std::atomic<bool> autoMeleeEnabled_{false}; // Coup de couteau automatique (R3) sur ennemi très proche
    std::atomic<int> autoMeleeHeightPct_{42};   // Hauteur mini de l'ennemi en % de l'écran (25..75%)
    std::atomic<bool> autoSwitch_{false};       // Changement d'arme en duel quand le chargeur est presque vide
    std::atomic<int> switchAmmo_{3};            // Balles restantes qui déclenchent le changement (0..10)
    std::atomic<int> ammoConfirmed_{-1};        // Dernier compte de balles fiable, -1 si inconnu
    std::atomic<int> duelPose_{0};              // Posture en duel : 0 = aucune, 1 = accroupi, 2 = allongé
    std::atomic<int> dropMinPct_{30};           // Hauteur mini de l'ennemi pour s'allonger (% écran, 0 = toujours)
    std::atomic<int> dropMaxPct_{70};           // Au-delà, l'ennemi est trop près pour s'allonger (100 = sans limite)
    std::atomic<bool> stickyLock_{false};       // La cible accrochée garde la priorité
    std::atomic<int> stickyForce_{60};          // 20..90 % : avantage donné à la cible accrochée
    gps::Navigateur gps_;                       // analyse de la mini-carte dans son propre fil
    gps::Resultat gpsAffiche_;
    std::atomic<int> gpsX_{0}, gpsY_{150};      // position des flèches
    GpsConfig gpsCfg_;
    QColor gpsCouleur_{0, 255, 130};            // protégée par hudMutex_ (lue par le rendu)
    bool gpsRedessiner_ = false, gpsPret_ = false;
    std::chrono::steady_clock::time_point gpsEssaiJusqua_{};
    QImage gpsImg_;
    std::atomic<bool> gpsDirty_{false}, gpsVisible_{false};
    bool temoinsOn_ = true;                     // Pictogrammes des fonctions sur la vidéo
    std::atomic<int> temoinsPosition_{3};       // 0=Haut-Gauche ... 5=Bas-Droite
    std::array<std::atomic<int64_t>, temoins::Nombre> temoinVu_{}; // dernier déclenchement (ms)
    QImage temoinsImg_;
    QString temoinsKey_;
    std::atomic<bool> temoinsDirty_{false}, temoinsVisible_{false};
    std::atomic<bool> autoPing_{false};         // Ping automatique de l'ennemi sous le viseur
    std::atomic<int> pingDelai_{4};             // Secondes entre deux pings (2..10)
    std::atomic<bool> autoStrafe_{false};       // Auto-strafe pendant le tir quand un ennemi est vu
    std::atomic<int> strafeForce_{70};          // Amplitude du stick gauche (30..100 %)
    std::atomic<int> strafeMs_{300};            // Durée de chaque côté (150..800 ms)
    std::atomic<bool> autoMeleeRequireAds_{false}; // Si vrai, R3 uniquement lorsque L2 est maintenu
    std::atomic<double> recoilXPct_{0.0}; // compensation horizontale (- = gauche)
    std::atomic<bool> rapidFire_{false};  // tir rapide de l'arme active
    std::atomic<double> recoilPct_{0.0}; // % de stick envoyé au script Titan Two
    WeaponOcr weaponOcr_;
    RecoilPanel *recoilPanel_ = nullptr;
    NoticeConfig noticeCfg_;
    QImage noticeImg_; // protégé par hudMutex_
    QTimer *noticeTimer_ = nullptr;
    std::atomic<bool> noticeDirty_{false}, noticeVisible_{false}, showZone_{false};
    QImage reloadImg_; // protégé par hudMutex_
    std::atomic<bool> reloadDirty_{false}, reloadVisible_{false};
    std::atomic<int> reloadPosition_{4};
    std::atomic<int> noticePosition_{1}, zoneX_{1620}, zoneY_{990}, zoneW_{162};
    RecoilRecorder recoilRecorder_;
    StickCalibrator stickCalibrator_;
    std::atomic<double> tagOffsetXPx_{kTagAimOffsetXPx}; // Décalage horizontal par rapport au centre du tag en pixels
    std::atomic<double> tagOffsetYPx_{kTagAimOffsetPx}; // Décalage sous le bas du tag en pixels (Flèche Gauche/Droite)
    std::atomic<bool> randomAimEnabled_{false};                // Mode tir aléatoire (oscillation fluide dans une zone)
    std::atomic<int> randomAimMode_{0};                        // 0=Rond centré, 1=Ovale vertical, 2=Zone libre, 3=Zone rectangulaire
    std::atomic<int> randomAimRadiusPx_{kDefaultRandRadPx};    // Rayon de la zone aléatoire en pixels (4..60 px)
    std::atomic<int> randomRectWidthPx_{kDefaultRandRectWPx};  // Largeur de la zone rectangulaire (8..160 px)
    std::atomic<int> randomRectHeightPx_{kDefaultRandRectHPx}; // Hauteur de la zone rectangulaire (8..200 px)
    std::atomic<double> randomOffsetXPx_{0.0};                 // Position X indépendante (modes Zone libre / Rectangle)
    std::atomic<double> randomOffsetYPx_{42.0};                // Position Y indépendante (modes Zone libre / Rectangle)
    std::atomic<int64_t> testRotateUntilMs_{0}; // Fin du test rotation droite touche T (steady_clock ms)

    // Partagé worker -> D3D11 (overlays légers)
    std::mutex mutex_;
    cv::Rect roiRectRecu_;
    std::vector<cv::Rect> personnesRecues_;
    std::vector<cv::Rect> corpsAlliesRecus_;
    std::vector<cv::Rect> corpsEnnemisRecus_;
    std::vector<cv::Rect> tagsAlliesRecus_;
    std::vector<cv::Rect> tagsRecus_;
    std::vector<Cible> ciblesRecues_;
    bool randomZoneActiveRecu_ = false;
    bool hasPredRecu_ = false;
    double predXRecu_ = 0.0;
    double predYRecu_ = 0.0;
    QString statusRecu_;
    std::atomic<bool> continuer_{true};
    std::thread renderThread_;
    std::thread captureThread_;
    std::thread lecteur_;
};

int main(int argc, char *argv[]) {
#ifdef _WIN32
    timeBeginPeriod(1); // Précision timer Windows 1 ms au lieu de 15.6 ms
    _putenv_s("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0");

    // Configuration autonome au démarrage (lancement direct de VectorAim.exe sans lancer.bat)
    const std::filesystem::path exeDir = getExecutableDir();
    std::error_code ec;
    if (std::filesystem::exists(exeDir / "platforms", ec)) {
        const std::string exeDirUtf8 = exeDir.u8string();
        const std::string platUtf8 = (exeDir / "platforms").u8string();
        _putenv_s("QT_PLUGIN_PATH", exeDirUtf8.c_str());
        _putenv_s("QT_QPA_PLATFORM_PLUGIN_PATH", platUtf8.c_str());
    }

    // Ajoute automatiquement les dossiers TensorRT / CUDA / cuDNN (du dossier exe ou de venv312) au PATH du processus
    {
        const std::filesystem::path rootDir = exeDir / ".." / "..";
        const std::array<std::filesystem::path, 5> extraDirs = {
            exeDir,
            exeDir / ".." / "third_party" / "onnxruntime" / "lib",
            rootDir / "venv312" / "Lib" / "site-packages" / "tensorrt_libs",
            rootDir / "venv312" / "Lib" / "site-packages" / "torch" / "lib",
            rootDir / "venv312" / "Lib" / "site-packages" / "nvidia" / "cuda_runtime" / "bin",
        };
        std::wstring newPath;
        for (const auto &d : extraDirs) {
            std::error_code dec;
            const auto canon = std::filesystem::weakly_canonical(d, dec);
            const auto &chosen = dec ? d : canon;
            if (std::filesystem::exists(chosen, dec)) {
                if (!newPath.empty()) newPath += L';';
                newPath += chosen.wstring();
            }
        }
        const DWORD curLen = GetEnvironmentVariableW(L"PATH", nullptr, 0);
        if (curLen > 0) {
            std::wstring curPath(curLen, L'\0');
            GetEnvironmentVariableW(L"PATH", curPath.data(), curLen);
            if (!curPath.empty() && curPath.back() == L'\0') curPath.pop_back();
            if (!curPath.empty()) {
                if (!newPath.empty()) newPath += L';';
                newPath += curPath;
            }
        }
        if (!newPath.empty()) {
            SetEnvironmentVariableW(L"PATH", newPath.c_str());
        }
    }
#endif
    QApplication app(argc, argv);
    new CursorHider(&app);
    app.setApplicationName("VectorAim");

    int camIndex = 0;
    int titanIndex = kTitanIndex;
    int gpuIndex = -1;
    for (int i = 1; i + 1 < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--cam") {
            camIndex = std::atoi(argv[++i]);
        } else if (arg == "--titan") {
            titanIndex = std::atoi(argv[++i]);
        } else if (arg == "--gpu") {
            gpuIndex = std::atoi(argv[++i]);
        }
    }

    int rc = 0;
    { // la fenêtre est détruite (et ses réglages enregistrés) à la fin de ce bloc
    SplashScreen splash;
    splash.show();
    app.processEvents();

    Fenetre fenetre(camIndex, titanIndex, gpuIndex);
#ifdef _WIN32
    applyDarkTitleBar(&fenetre);
#endif
    // La fenêtre principale ne s'ouvre qu'une fois les modèles prêts (en cas d'échec aussi, pour lire le journal)
    QTimer attente;
    QObject::connect(&attente, &QTimer::timeout, &app, [&]() {
        splash.setEtat(fenetre.etatDemarrage(), Yolo::compilationNecessaire());
        if (fenetre.demarrage() == Fenetre::Demarrage::EnCours) return;
        attente.stop();
        fenetre.showMaximized(); // fenêtre Windows agrandie, panneaux visibles
        splash.close();
    });
    attente.start(100);
    rc = app.exec();
    }
    if (favorites::loadRequested()) {
        const QString dir = QCoreApplication::applicationDirPath();
        if (!favorites::apply(dir)) {
            QMessageBox::warning(nullptr, "VectorAim", "Impossible de charger les meilleurs réglages.");
        }
        QProcess::startDetached(QCoreApplication::applicationFilePath(), app.arguments().mid(1));
    }
#ifdef _WIN32
    timeEndPeriod(1);
#endif
    return rc;
}
