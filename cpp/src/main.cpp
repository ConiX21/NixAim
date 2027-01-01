#include <QApplication>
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
#include "yolo.hpp"
#ifdef _WIN32
#include "d3d11_renderer.hpp"
#include "elgato_mf.hpp"
#include <mmsystem.h>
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
    bool showGenericBody = true; // Cadre gris générique des personnes
    int roiShape = 0;            // 0 = Carré, 1 = Rond (impacte aussi la détection/tracking)
    int roiRadiusPx = 320;       // Rayon du ROI en pixels (défaut = 320 px -> zone 640x640)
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
};

constexpr int kModelSize       = 640; // ROI centrale 640x640 (zéro resize)
constexpr int kTitanIndex      = 0;

// Paramètres calibrés pour détection plein écran 1080p->640 (échelle exacte d'entraînement de best.onnx)
constexpr float kConfBody      = 0.30f;
constexpr float kConfNametag   = 0.25f;
constexpr int kTagHoldMs       = 160; // Persistance visuelle anti-clignotement des tags/boîtes (ms)
constexpr int kTrackHoldMs     = 80;  // Persistance courte pour le tracking (évite de tirer dans le vide)
constexpr int kAssocMaxDx      = 200;
constexpr int kAssocMaxDy      = 300;
constexpr double kRatioViseeY  = 0.42;

// Calcul stick C++ -> Titan Two sur le tag ENEMY le plus proche du curseur (dans la zone verte centrale)
constexpr double kTrackRadiusPx  = 320.0; // Demi-largeur de la zone de tracking (carré 640x640)
constexpr double kGainScalePx    = 180.0; // Distance en pixels pour atteindre kMaxStick (plus petit = plus nerveux)
constexpr double kAimDeadzonePx  = 6.0;   // Zone morte en pixels autour du curseur (évite les oscillations)
constexpr double kMinStick       = 18.0;  // Valeur stick minimale hors zone morte (franchit la deadzone manette)
constexpr double kMaxStick       = 85.0;  // Vitesse max envoyée au stick droit (-100..100)
constexpr double kStickGamma     = 0.65;  // Courbe de réponse (<1 = plus réactif près du centre)
constexpr double kSmoothStick     = 0.20;  // Lissage léger (réactif sans retard)
constexpr double kTagAimOffsetXPx    = 0.0;   // Décalage horizontal en pixels par rapport au centre du tag ENEMY
constexpr double kTagAimOffsetPx     = 40.0;  // Décalage vertical en pixels sous le bas du tag ENEMY (vise la tête)
constexpr int    kDefaultRandRadPx   = 16;    // Rayon par défaut du rond de tir aléatoire (px)
constexpr double kTestTagOriginX     = 110.0; // Centre horizontal du tag QQQ_123 dans l'image de test (228x341)
constexpr double kTestTagOriginY     = 113.0; // Bas du texte QQQ_123 dans l'image de test (à Y=+40 -> tête à y=153)

// Oscillateur fluide et borné dans un disque de rayon R (comportement organique humain)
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

    void pickNewGoal(double radiusPx) {
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        std::uniform_real_distribution<double> uDur(0.18, 0.42);
        constexpr double kTwoPi = 6.283185307179586;
        const double ang = u01(rng) * kTwoPi;
        const double r = radiusPx * (0.25 + 0.75 * std::sqrt(u01(rng)));
        goalX = std::cos(ang) * r;
        goalY = std::sin(ang) * r;
        timeLeftSec = uDur(rng);
    }

    void step(double dtSec, double radiusPx) {
        if (radiusPx <= 0.5) {
            reset();
            return;
        }
        dtSec = std::clamp(dtSec, 0.001, 0.1);
        timeLeftSec -= dtSec;
        const double distToGoal = std::hypot(goalX - curX, goalY - curY);
        if (timeLeftSec <= 0.0 || distToGoal < std::max(1.5, radiusPx * 0.12)) {
            pickNewGoal(radiusPx);
        }
        const double alpha = 1.0 - std::exp(-dtSec * 6.5);
        curX += (goalX - curX) * alpha;
        curY += (goalY - curY) * alpha;

        phase += dtSec * 7.5;
        const double micro = std::min(1.8, radiusPx * 0.08);
        curX += std::cos(phase) * micro * dtSec * 4.0;
        curY += std::sin(phase * 1.37) * micro * dtSec * 4.0;

        const double mag = std::hypot(curX, curY);
        if (mag > radiusPx) {
            const double s = radiusPx / mag;
            curX *= s;
            curY *= s;
        }
    }
};
constexpr double kDeltaT         = 0.040;
constexpr double kVelLissage     = 0.60;
constexpr double kVelMaxPxS      = 1000.0;
constexpr double kVelDeadzone    = 60.0;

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
                         float a) {
    if (imgW <= 0 || imgH <= 0 || rc.width <= 0 || rc.height <= 0) return;
    const float x1 = (2.0f * float(rc.x) / float(imgW)) - 1.0f;
    const float x2 = (2.0f * float(rc.x + rc.width) / float(imgW)) - 1.0f;
    const float y1 = 1.0f - (2.0f * float(rc.y) / float(imgH));
    const float y2 = 1.0f - (2.0f * float(rc.y + rc.height) / float(imgH));
    out.push_back({x1, y1, r, g, b, a}); out.push_back({x2, y1, r, g, b, a});
    out.push_back({x2, y1, r, g, b, a}); out.push_back({x2, y2, r, g, b, a});
    out.push_back({x2, y2, r, g, b, a}); out.push_back({x1, y2, r, g, b, a});
    out.push_back({x1, y2, r, g, b, a}); out.push_back({x1, y1, r, g, b, a});
}

inline void addThickRectLines(std::vector<D3DLineVertex> &out,
                              const cv::Rect &rc,
                              int imgW,
                              int imgH,
                              float r,
                              float g,
                              float b,
                              float a) {
    addRectLines(out, rc, imgW, imgH, r, g, b, a);
    if (rc.width > 4 && rc.height > 4) {
        addRectLines(out, cv::Rect(rc.x - 1, rc.y - 1, rc.width + 2, rc.height + 2), imgW, imgH, r, g, b, a * 0.9f);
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
    if (imgW <= 0 || imgH <= 0) return;
    const int kSegs = std::max(12, segs);
    constexpr double kTwoPi = 6.283185307179586;
    for (int i = 0; i < kSegs; ++i) {
        const double a0 = kTwoPi * i / kSegs;
        const double a1 = kTwoPi * (i + 1) / kSegs;
        const float px0 = float(cx + std::cos(a0) * radiusPx);
        const float py0 = float(cy + std::sin(a0) * radiusPx);
        const float px1 = float(cx + std::cos(a1) * radiusPx);
        const float py1 = float(cy + std::sin(a1) * radiusPx);
        const float x0 = (2.0f * px0 / float(imgW)) - 1.0f;
        const float y0 = 1.0f - (2.0f * py0 / float(imgH));
        const float x1 = (2.0f * px1 / float(imgW)) - 1.0f;
        const float y1 = 1.0f - (2.0f * py1 / float(imgH));
        out.push_back({x0, y0, r, g, b, a});
        out.push_back({x1, y1, r, g, b, a});
    }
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
class CollapsibleSection : public QFrame {
public:
    CollapsibleSection(const QString &title,
                       const QString &accentHex,
                       bool expandedByDefault = true,
                       QWidget *parent = nullptr)
        : QFrame(parent), title_(title), expanded_(expandedByDefault) {
        setObjectName("collapsibleSection");
        setStyleSheet(QString(R"(
            QFrame#collapsibleSection {
                background-color: #1b202c;
                border: 1px solid #2a3140;
                border-left: 3px solid %1;
                border-radius: 7px;
            }
            QPushButton#sectionHeader {
                text-align: left;
                background-color: #202736;
                color: #f0f6fc;
                border: none;
                border-top-right-radius: 6px;
                padding: 9px 10px;
                font-size: 12px;
                font-weight: 700;
                letter-spacing: 0.5px;
            }
            QPushButton#sectionHeader:hover {
                background-color: #283144;
            }
        )").arg(accentHex));

        auto *outer = new QVBoxLayout(this);
        outer->setContentsMargins(0, 0, 0, 0);
        outer->setSpacing(0);

        headerBtn_ = new QPushButton(this);
        headerBtn_->setObjectName("sectionHeader");
        headerBtn_->setFocusPolicy(Qt::NoFocus);
        headerBtn_->setCursor(Qt::PointingHandCursor);
        outer->addWidget(headerBtn_);

        body_ = new QWidget(this);
        body_->setStyleSheet("background: transparent;");
        bodyLayout_ = new QVBoxLayout(body_);
        bodyLayout_->setContentsMargins(12, 10, 12, 12);
        bodyLayout_->setSpacing(9);
        outer->addWidget(body_);

        QObject::connect(headerBtn_, &QPushButton::clicked, this, [this]() {
            setExpanded(!expanded_);
        });
        setExpanded(expandedByDefault);
    }

    QVBoxLayout *contentLayout() const { return bodyLayout_; }

    void setExpanded(bool expanded) {
        expanded_ = expanded;
        body_->setVisible(expanded_);
        headerBtn_->setText(QString("%1  %2").arg(expanded_ ? QString::fromUtf8("▾") : QString::fromUtf8("▸"), title_));
    }

private:
    QString title_;
    bool expanded_ = true;
    QPushButton *headerBtn_ = nullptr;
    QWidget *body_ = nullptr;
    QVBoxLayout *bodyLayout_ = nullptr;
};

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

    explicit AimTestPreviewWidget(QWidget *parent = nullptr) : QWidget(parent) {
        setMinimumSize(640, 360);
        setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Expanding);
        setCursor(Qt::CrossCursor);
        loadEmbeddedImage();

        animTimer_ = new QTimer(this);
        animTimer_->setInterval(33); // ~30 FPS pour visualiser l'oscillation fluide en temps réel
        QObject::connect(animTimer_, &QTimer::timeout, this, [this]() {
            if (!isVisible() || !randomEnabled_) return;
            osc_.step(0.033, double(randomRadiusPx_));
            update();
        });
    }

    void setOffset(int xPx, int yPx) {
        if (offsetX_ == xPx && offsetY_ == yPx) return;
        offsetX_ = xPx;
        offsetY_ = yPx;
        update();
    }

    void setRandomZone(bool enabled, int radiusPx) {
        randomEnabled_ = enabled;
        randomRadiusPx_ = std::clamp(radiusPx, 4, 60);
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
        const QString randStr = randomEnabled_
                                    ? QString("    |    Tir aleatoire : ON (R=%1 px)").arg(randomRadiusPx_)
                                    : QString("    |    Tir aleatoire : OFF");
        p.drawText(topBar.adjusted(14, 0, -14, 0),
                   Qt::AlignVCenter | Qt::AlignLeft,
                   QString("MODE TEST ACCROCHE — Call Of Duty - MW4    |    X : %1    Y : %2%3").arg(xStr, yStr, randStr));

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

        const double scale = imgRect.width() / double(img_.width());

        // Repère discret du tag QQQ_123 (origine 0, 0)
        const QRectF tagBox(
            imgRect.left() + 72.0 * scale,
            imgRect.top() + 94.0 * scale,
            67.0 * scale,
            19.0 * scale);
        QPen tagPen(QColor(250, 204, 21, 180), 1.5, Qt::DashLine);
        p.setPen(tagPen);
        p.setBrush(Qt::NoBrush);
        p.drawRect(tagBox);

        const QPointF originPt(
            imgRect.left() + kTestTagOriginX * scale,
            imgRect.top() + kTestTagOriginY * scale);
        const QPointF anchorPt(
            imgRect.left() + (kTestTagOriginX + offsetX_) * scale,
            imgRect.top() + (kTestTagOriginY + offsetY_) * scale);

        // Ligne pointillée reliant l'origine du tag au point d'accroche
        QPen linkPen(QColor(255, 255, 255, 160), 1.4, Qt::DashLine);
        p.setPen(linkPen);
        p.drawLine(originPt, anchorPt);

        // Petit point jaune discret sur l'origine (0, 0)
        p.setPen(Qt::NoPen);
        p.setBrush(QColor(250, 204, 21, 220));
        p.drawEllipse(originPt, 3.0, 3.0);

        // Si le mode tir aléatoire est activé : affiche le rond de dispersion variable + point oscillant
        if (randomEnabled_) {
            const double zoneRad = std::max(6.0, double(randomRadiusPx_) * scale);
            p.setPen(QPen(QColor(239, 68, 68, 225), 2.0));
            p.setBrush(QColor(239, 68, 68, 60));
            p.drawEllipse(anchorPt, zoneRad, zoneRad);

            // Repère central discret (croix blanche au centre du rond)
            p.setPen(QPen(QColor(255, 255, 255, 170), 1.2));
            p.drawLine(QPointF(anchorPt.x() - 4.0, anchorPt.y()), QPointF(anchorPt.x() + 4.0, anchorPt.y()));
            p.drawLine(QPointF(anchorPt.x(), anchorPt.y() - 4.0), QPointF(anchorPt.x(), anchorPt.y() + 4.0));

            // Rond plein rouge en mouvement fluide dans la zone aléatoire
            const QPointF oscPt(
                anchorPt.x() + osc_.curX * scale,
                anchorPt.y() + osc_.curY * scale);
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
        p.drawText(QRect(12, height() - 30, width() - 24, 24),
                   Qt::AlignCenter,
                   "Ajustez X / Y et le rayon aleatoire a droite ou cliquez / glissez directement sur l'image");
    }

    void mousePressEvent(QMouseEvent *e) override {
        if (e->button() == Qt::LeftButton) {
            dragging_ = true;
            pickAt(e->position());
        }
        QWidget::mousePressEvent(e);
    }

    void mouseMoveEvent(QMouseEvent *e) override {
        if (dragging_ && (e->buttons() & Qt::LeftButton)) {
            pickAt(e->position());
        }
        QWidget::mouseMoveEvent(e);
    }

    void mouseReleaseEvent(QMouseEvent *e) override {
        if (e->button() == Qt::LeftButton) {
            dragging_ = false;
        }
        QWidget::mouseReleaseEvent(e);
    }

private:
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

    void pickAt(const QPointF &pos) {
        if (img_.isNull() || lastImgRect_.width() <= 1.0) return;
        const double scale = lastImgRect_.width() / double(img_.width());
        const double imgX = (pos.x() - lastImgRect_.left()) / scale;
        const double imgY = (pos.y() - lastImgRect_.top()) / scale;
        const int newX = std::clamp(int(std::round(imgX - kTestTagOriginX)), -100, 100);
        const int newY = std::clamp(int(std::round(imgY - kTestTagOriginY)), -50, 150);
        offsetX_ = newX;
        offsetY_ = newY;
        update();
        if (onOffsetPicked) onOffsetPicked(newX, newY);
    }

    QImage img_;
    QRectF lastImgRect_;
    int offsetX_ = 0;
    int offsetY_ = 40;
    bool randomEnabled_ = false;
    int randomRadiusPx_ = kDefaultRandRadPx;
    SmoothDiskOscillator osc_;
    QTimer *animTimer_ = nullptr;
    bool dragging_ = false;
};

class Fenetre : public QWidget {
public:
    Fenetre(int camIndex, int titanIndex, int gpuIndex)
        : camIndex_(camIndex), titanIndex_(titanIndex), gpuIndex_(gpuIndex) {
        setWindowTitle("VectorAim");
        resize(1480, 860);
        setStyleSheet(R"(
            QWidget {
                background-color: #0f1218;
                color: #e6edf3;
                font-family: "Segoe UI", sans-serif;
                font-size: 13px;
            }
            QSplitter::handle {
                background-color: #212632;
            }
            QSplitter::handle:horizontal {
                width: 3px;
            }
            QSplitter::handle:vertical {
                height: 3px;
            }
            QFrame#configPanel {
                background-color: #151922;
                border-left: 1px solid #262c38;
            }
            QFrame#logPanel {
                background-color: #12161e;
                border-top: 1px solid #262c38;
            }
            QFrame#card {
                background-color: #1b202c;
                border: 1px solid #2a3140;
                border-radius: 8px;
            }
            QLabel#appTitle {
                font-size: 18px;
                font-weight: 700;
                color: #ffffff;
                background: transparent;
            }
            QLabel#sectionTitle {
                font-size: 12px;
                font-weight: 600;
                color: #8b949e;
                text-transform: uppercase;
                background: transparent;
            }
            QLabel#statusPill {
                background-color: #11151d;
                border: 1px solid #2a3140;
                border-radius: 6px;
                padding: 5px 8px;
                font-family: "Consolas", monospace;
                font-size: 12px;
            }
            QCheckBox {
                spacing: 10px;
                font-size: 14px;
                font-weight: 600;
                color: #f0f6fc;
                background: transparent;
                padding: 4px 2px;
            }
            QCheckBox::indicator {
                width: 18px;
                height: 18px;
                border-radius: 4px;
                border: 2px solid #4b5563;
                background-color: #0f1218;
            }
            QCheckBox::indicator:checked {
                background-color: #22c55e;
                border-color: #22c55e;
            }
            QPlainTextEdit#logView {
                background-color: #0b0e14;
                color: #c9d1d9;
                border: 1px solid #212632;
                border-radius: 6px;
                font-family: "Consolas", monospace;
                font-size: 11px;
                padding: 4px;
            }
            QPushButton#clearBtn {
                background-color: #1f2633;
                color: #c9d1d9;
                border: 1px solid #30363d;
                border-radius: 5px;
                padding: 3px 10px;
                font-size: 11px;
            }
            QPushButton#clearBtn:hover {
                background-color: #2b3344;
                color: #ffffff;
            }
            QComboBox {
                background-color: #11151d;
                color: #f0f6fc;
                border: 1px solid #303848;
                border-radius: 5px;
                padding: 5px 8px;
                font-size: 12px;
            }
            QComboBox::drop-down {
                border: none;
                width: 20px;
            }
            QComboBox QAbstractItemView {
                background-color: #151922;
                color: #f0f6fc;
                selection-background-color: #2563eb;
                border: 1px solid #303848;
            }
            QSlider::groove:horizontal {
                height: 5px;
                background: #0f1218;
                border: 1px solid #2a3140;
                border-radius: 3px;
            }
            QSlider::sub-page:horizontal {
                background: #38bdf8;
                border-radius: 3px;
            }
            QSlider::handle:horizontal {
                background: #f0f6fc;
                border: 1px solid #38bdf8;
                width: 14px;
                margin: -5px 0;
                border-radius: 7px;
            }
            QScrollArea {
                border: none;
                background: transparent;
            }
            QScrollBar:vertical {
                background: #11151d;
                width: 8px;
                margin: 0px;
                border-radius: 4px;
            }
            QScrollBar::handle:vertical {
                background: #303848;
                min-height: 24px;
                border-radius: 4px;
            }
            QScrollBar::handle:vertical:hover {
                background: #475569;
            }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
                height: 0px;
            }
            QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {
                background: none;
            }
        )");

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

        aimPreview_ = new AimTestPreviewWidget(this);
        aimPreview_->setOffset(int(std::round(tagOffsetXPx_.load())), int(std::round(tagOffsetYPx_.load())));
        aimPreview_->setRandomZone(randomAimEnabled_.load(), randomAimRadiusPx_.load());
        aimPreview_->onOffsetPicked = [this](int xPx, int yPx) {
            setTagOffsets(xPx, yPx, false);
        };

        leftStack_ = new QStackedWidget(this);
        leftStack_->setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Expanding);
        leftStack_->addWidget(viewport_);   // index 0 : flux jeu Elgato D3D11
        leftStack_->addWidget(aimPreview_); // index 1 : image de test d'accroche
        leftStack_->setCurrentIndex(0);

        configPanel_ = new QFrame(this);
        configPanel_->setObjectName("configPanel");
        configPanel_->setFixedWidth(320);
        auto *cfgRootLayout = new QVBoxLayout(configPanel_);
        cfgRootLayout->setContentsMargins(12, 12, 12, 10);
        cfgRootLayout->setSpacing(10);

        auto *titleLbl = new QLabel("VectorAim", configPanel_);
        titleLbl->setObjectName("appTitle");
        cfgRootLayout->addWidget(titleLbl);

        // Bloc fixe en haut : Statut matériel + Sélection Carte d'acquisition + Sélection Jeu
        auto *topCard = new QFrame(configPanel_);
        topCard->setObjectName("card");
        auto *topCardLay = new QVBoxLayout(topCard);
        topCardLay->setContentsMargins(10, 10, 10, 10);
        topCardLay->setSpacing(7);

        t2StatusLbl_ = new QLabel("Titan Two : Initialisation...", topCard);
        t2StatusLbl_->setObjectName("statusPill");
        topCardLay->addWidget(t2StatusLbl_);

        capStatusLbl_ = new QLabel("Capture : Initialisation...", topCard);
        capStatusLbl_->setObjectName("statusPill");
        topCardLay->addWidget(capStatusLbl_);

        // Juste en dessous du statut capture : liste directe des cartes d'acquisition compatibles (Elgato)
        auto *acqHdr = new QHBoxLayout();
        acqHdr->setContentsMargins(0, 4, 0, 0);
        auto *acqLbl = new QLabel("Carte d'acquisition", topCard);
        acqLbl->setStyleSheet("color: #9aa4b2; font-size: 11px; font-weight: 600; background: transparent;");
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
        gameLbl->setStyleSheet("color: #9aa4b2; font-size: 11px; font-weight: 600; margin-top: 2px; background: transparent;");
        topCardLay->addWidget(gameLbl);

        gameCombo_ = new QComboBox(topCard);
        gameCombo_->setFocusPolicy(Qt::NoFocus);
        for (const auto &g : games_) {
            gameCombo_->addItem(g.displayName, g.id);
        }
        const int initGameIdx = std::clamp(activeGameIdx_.load(), 0, std::max(0, static_cast<int>(games_.size()) - 1));
        gameCombo_->setCurrentIndex(initGameIdx);
        topCardLay->addWidget(gameCombo_);

        cfgRootLayout->addWidget(topCard);

        // Zone scrollable VERTICALE UNIQUEMENT contenant la configuration propre au jeu sélectionné
        auto *scroll = new QScrollArea(configPanel_);
        scroll->setWidgetResizable(true);
        scroll->setFrameShape(QFrame::NoFrame);
        scroll->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
        scroll->setVerticalScrollBarPolicy(Qt::ScrollBarAsNeeded);

        gameConfigStack_ = new QStackedWidget(scroll);
        gameConfigStack_->setStyleSheet("background: transparent;");

        // ══════ PAGE 0 : Call Of Duty - MW4 ══════
        auto *codPage = new QWidget(gameConfigStack_);
        codPage->setStyleSheet("background: transparent;");
        auto *sectionsLayout = new QVBoxLayout(codPage);
        sectionsLayout->setContentsMargins(0, 2, 4, 4);
        sectionsLayout->setSpacing(10);

        auto *codHdr = new QLabel("CONFIGURATION — CALL OF DUTY - MW4", codPage);
        codHdr->setObjectName("sectionTitle");
        sectionsLayout->addWidget(codHdr);

        // ── Section 1 (CoD MW4 — prioritaire) : AIM CONFIGURATION ──
        auto *aimSec = new CollapsibleSection("AIM CONFIGURATION", "#22c55e", false, codPage);
        auto *aimLay = aimSec->contentLayout();

        aimCheckBox_ = new QCheckBox("Activer l'Aim Assist", aimSec);
        aimCheckBox_->setChecked(trackingActif_.load());
        aimCheckBox_->setFocusPolicy(Qt::NoFocus);
        QObject::connect(aimCheckBox_, &QCheckBox::toggled, this, [this](bool checked) {
            trackingActif_.store(checked);
            logMessage(QString("[Aim] Aim Assist : %1").arg(checked ? "ACTIVE" : "DESACTIVE"));
        });
        aimLay->addWidget(aimCheckBox_);

        overlayCheckBox_ = new QCheckBox("Activer l'overlay", aimSec);
        overlayCheckBox_->setChecked(showOverlays_.load());
        overlayCheckBox_->setFocusPolicy(Qt::NoFocus);
        QObject::connect(overlayCheckBox_, &QCheckBox::toggled, this, [this](bool checked) {
            showOverlays_.store(checked);
            overlayDirty_ = true;
            dispCv_.notify_one();
            logMessage(QString("[Aim] Overlay : %1").arg(checked ? "ON" : "OFF"));
        });
        aimLay->addWidget(overlayCheckBox_);

        auto *genericBodyCheck = new QCheckBox("Cadre detection personne", aimSec);
        genericBodyCheck->setChecked(aimOverlayCfg_.showGenericBody);
        genericBodyCheck->setFocusPolicy(Qt::NoFocus);
        QObject::connect(genericBodyCheck, &QCheckBox::toggled, this, [this](bool checked) {
            {
                std::lock_guard<std::mutex> lk(aimOverlayMutex_);
                aimOverlayCfg_.showGenericBody = checked;
            }
            overlayDirty_ = true;
            dispCv_.notify_one();
            logMessage(QString("[Aim] Cadre generique personne : %1").arg(checked ? "ON" : "OFF"));
        });
        aimLay->addWidget(genericBodyCheck);

        // Position d'accroche du tracking (X / Y) + bouton image de test
        auto *anchorSep = new QFrame(aimSec);
        anchorSep->setFrameShape(QFrame::HLine);
        anchorSep->setStyleSheet("background-color: #2a3140; max-height: 1px; margin-top: 2px; margin-bottom: 2px;");
        aimLay->addWidget(anchorSep);

        auto *anchorTitleLbl = new QLabel("Point d'accroche du tracking", aimSec);
        anchorTitleLbl->setStyleSheet("color: #f0f6fc; font-size: 11px; font-weight: 700; background: transparent;");
        aimLay->addWidget(anchorTitleLbl);

        const int initOffX = int(std::round(tagOffsetXPx_.load()));
        const int initOffY = int(std::round(tagOffsetYPx_.load()));

        // Décalage X
        auto *offXHdr = new QHBoxLayout();
        auto *offXLbl = new QLabel("Position X", aimSec);
        offXLbl->setStyleSheet("color: #9aa4b2; font-size: 11px; font-weight: 600; background: transparent;");
        offsetXValLbl_ = new QLabel(QString("%1%2 px").arg(initOffX >= 0 ? "+" : "").arg(initOffX), aimSec);
        offsetXValLbl_->setStyleSheet("color: #e6edf3; font-family: Consolas; font-size: 11px; background: transparent;");
        offXHdr->addWidget(offXLbl);
        offXHdr->addStretch(1);
        offXHdr->addWidget(offsetXValLbl_);
        aimLay->addLayout(offXHdr);

        offsetXSlider_ = new QSlider(Qt::Horizontal, aimSec);
        offsetXSlider_->setRange(-100, 100);
        offsetXSlider_->setValue(initOffX);
        offsetXSlider_->setFocusPolicy(Qt::NoFocus);
        aimLay->addWidget(offsetXSlider_);

        // Décalage Y
        auto *offYHdr = new QHBoxLayout();
        auto *offYLbl = new QLabel("Position Y", aimSec);
        offYLbl->setStyleSheet("color: #9aa4b2; font-size: 11px; font-weight: 600; background: transparent;");
        offsetYValLbl_ = new QLabel(QString("%1%2 px").arg(initOffY >= 0 ? "+" : "").arg(initOffY), aimSec);
        offsetYValLbl_->setStyleSheet("color: #e6edf3; font-family: Consolas; font-size: 11px; background: transparent;");
        offYHdr->addWidget(offYLbl);
        offYHdr->addStretch(1);
        offYHdr->addWidget(offsetYValLbl_);
        aimLay->addLayout(offYHdr);

        offsetYSlider_ = new QSlider(Qt::Horizontal, aimSec);
        offsetYSlider_->setRange(-50, 150);
        offsetYSlider_->setValue(initOffY);
        offsetYSlider_->setFocusPolicy(Qt::NoFocus);
        aimLay->addWidget(offsetYSlider_);

        QObject::connect(offsetXSlider_, &QSlider::valueChanged, this, [this](int val) {
            setTagOffsets(val, int(std::round(tagOffsetYPx_.load())), false);
        });
        QObject::connect(offsetXSlider_, &QSlider::sliderReleased, this, [this]() {
            logMessage(QString("[Aim] Accroche : X=%1 px, Y=%2 px")
                           .arg(int(std::round(tagOffsetXPx_.load())))
                           .arg(int(std::round(tagOffsetYPx_.load()))));
        });
        QObject::connect(offsetYSlider_, &QSlider::valueChanged, this, [this](int val) {
            setTagOffsets(int(std::round(tagOffsetXPx_.load())), val, false);
        });
        QObject::connect(offsetYSlider_, &QSlider::sliderReleased, this, [this]() {
            logMessage(QString("[Aim] Accroche : X=%1 px, Y=%2 px")
                           .arg(int(std::round(tagOffsetXPx_.load())))
                           .arg(int(std::round(tagOffsetYPx_.load()))));
        });

        auto *anchorPresetRow = new QHBoxLayout();
        anchorPresetRow->setSpacing(6);
        auto *headPresetBtn = new QPushButton("Tete (0, +40)", aimSec);
        headPresetBtn->setObjectName("clearBtn");
        headPresetBtn->setFocusPolicy(Qt::NoFocus);
        headPresetBtn->setCursor(Qt::PointingHandCursor);
        QObject::connect(headPresetBtn, &QPushButton::clicked, this, [this]() {
            setTagOffsets(0, 40, true);
        });
        auto *chestPresetBtn = new QPushButton("Torse (0, +75)", aimSec);
        chestPresetBtn->setObjectName("clearBtn");
        chestPresetBtn->setFocusPolicy(Qt::NoFocus);
        chestPresetBtn->setCursor(Qt::PointingHandCursor);
        QObject::connect(chestPresetBtn, &QPushButton::clicked, this, [this]() {
            setTagOffsets(0, 75, true);
        });
        anchorPresetRow->addWidget(headPresetBtn);
        anchorPresetRow->addWidget(chestPresetBtn);
        aimLay->addLayout(anchorPresetRow);

        // Bouton image de test d'accroche (remplace la fenêtre de jeu par l'image + rond plein rouge)
        testPreviewBtn_ = new QPushButton("Image de test d'accroche", aimSec);
        testPreviewBtn_->setCheckable(true);
        testPreviewBtn_->setFocusPolicy(Qt::NoFocus);
        testPreviewBtn_->setCursor(Qt::PointingHandCursor);
        testPreviewBtn_->setStyleSheet(R"(
            QPushButton {
                background-color: #1e293b;
                color: #f0f6fc;
                border: 1px solid #3b82f6;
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
        )");
        QObject::connect(testPreviewBtn_, &QPushButton::toggled, this, [this](bool checked) {
            setTestPreviewMode(checked);
        });
        aimLay->addWidget(testPreviewBtn_);

        // Mode tir aléatoire (oscillation fluide dans un rond de taille variable autour du point d'accroche)
        auto *randSep = new QFrame(aimSec);
        randSep->setFrameShape(QFrame::HLine);
        randSep->setStyleSheet("background-color: #2a3140; max-height: 1px; margin-top: 2px; margin-bottom: 2px;");
        aimLay->addWidget(randSep);

        auto *randAimCheck = new QCheckBox("Tir aleatoire (humain)", aimSec);
        randAimCheck->setChecked(randomAimEnabled_.load());
        randAimCheck->setFocusPolicy(Qt::NoFocus);
        aimLay->addWidget(randAimCheck);

        auto *randRadHdr = new QHBoxLayout();
        auto *randRadLbl = new QLabel("Rayon du rond aleatoire", aimSec);
        randRadLbl->setStyleSheet("color: #9aa4b2; font-size: 11px; font-weight: 600; background: transparent;");
        auto *randRadValLbl = new QLabel(QString("%1 px").arg(randomAimRadiusPx_.load()), aimSec);
        randRadValLbl->setStyleSheet("color: #e6edf3; font-family: Consolas; font-size: 11px; background: transparent;");
        randRadHdr->addWidget(randRadLbl);
        randRadHdr->addStretch(1);
        randRadHdr->addWidget(randRadValLbl);
        aimLay->addLayout(randRadHdr);

        auto *randRadSlider = new QSlider(Qt::Horizontal, aimSec);
        randRadSlider->setRange(4, 60);
        randRadSlider->setValue(randomAimRadiusPx_.load());
        randRadSlider->setFocusPolicy(Qt::NoFocus);
        randRadSlider->setEnabled(randomAimEnabled_.load());
        aimLay->addWidget(randRadSlider);

        QObject::connect(randAimCheck, &QCheckBox::toggled, this, [this, randRadSlider](bool checked) {
            randomAimEnabled_.store(checked);
            randRadSlider->setEnabled(checked);
            if (aimPreview_) {
                aimPreview_->setRandomZone(checked, randomAimRadiusPx_.load());
            }
            overlayDirty_ = true;
            dispCv_.notify_one();
            logMessage(QString("[Aim] Tir aleatoire (humain) : %1 (rayon %2 px)")
                           .arg(checked ? "ACTIVE" : "DESACTIVE")
                           .arg(randomAimRadiusPx_.load()));
        });
        QObject::connect(randRadSlider, &QSlider::valueChanged, this, [this, randRadValLbl](int val) {
            const int r = std::clamp(val, 4, 60);
            randomAimRadiusPx_.store(r);
            randRadValLbl->setText(QString("%1 px").arg(r));
            if (aimPreview_) {
                aimPreview_->setRandomZone(randomAimEnabled_.load(), r);
            }
            overlayDirty_ = true;
            dispCv_.notify_one();
        });
        QObject::connect(randRadSlider, &QSlider::sliderReleased, this, [this]() {
            logMessage(QString("[Aim] Rayon tir aleatoire : %1 px").arg(randomAimRadiusPx_.load()));
        });

        auto *roiSep = new QFrame(aimSec);
        roiSep->setFrameShape(QFrame::HLine);
        roiSep->setStyleSheet("background-color: #2a3140; max-height: 1px; margin-top: 2px; margin-bottom: 2px;");
        aimLay->addWidget(roiSep);

        // Forme du ROI (Carré / Rond — impacte le rendu ET la détection/tracking)
        auto *roiShapeLbl = new QLabel("Forme du ROI", aimSec);
        roiShapeLbl->setStyleSheet("color: #9aa4b2; font-size: 11px; font-weight: 600; background: transparent;");
        aimLay->addWidget(roiShapeLbl);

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
        aimLay->addWidget(roiShapeCombo);

        // Couleur du ROI
        auto *roiColHdr = new QHBoxLayout();
        auto *roiColLbl = new QLabel("Couleur du ROI", aimSec);
        roiColLbl->setStyleSheet("color: #9aa4b2; font-size: 11px; font-weight: 600; background: transparent;");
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
        aimLay->addLayout(roiColHdr);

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
                "QPushButton { background-color: %1; border: 1px solid #475569; border-radius: 4px; }"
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
        aimLay->addLayout(roiSwatchRow);

        // Taille du ROI (rayon 80..500 px, défaut = 320 px -> zone 640x640)
        auto *roiSizeHdr = new QHBoxLayout();
        auto *roiSizeLbl = new QLabel("Taille du ROI (rayon)", aimSec);
        roiSizeLbl->setStyleSheet("color: #9aa4b2; font-size: 11px; font-weight: 600; background: transparent;");
        auto *roiSizeValLbl = new QLabel(QString("%1 px (%2x%2)")
                                             .arg(aimOverlayCfg_.roiRadiusPx)
                                             .arg(aimOverlayCfg_.roiRadiusPx * 2),
                                         aimSec);
        roiSizeValLbl->setStyleSheet("color: #e6edf3; font-family: Consolas; font-size: 11px; background: transparent;");
        roiSizeHdr->addWidget(roiSizeLbl);
        roiSizeHdr->addStretch(1);
        roiSizeHdr->addWidget(roiSizeValLbl);
        aimLay->addLayout(roiSizeHdr);

        auto *roiSizeSlider = new QSlider(Qt::Horizontal, aimSec);
        roiSizeSlider->setRange(80, 500);
        roiSizeSlider->setValue(aimOverlayCfg_.roiRadiusPx);
        roiSizeSlider->setFocusPolicy(Qt::NoFocus);
        aimLay->addWidget(roiSizeSlider);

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
            {"Defaut 320", 320},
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
        aimLay->addLayout(roiPresetRow);

        sectionsLayout->addWidget(aimSec);

        // ── Section 2 (CoD MW4) : CROSSHAIR CONFIGURATION ──
        auto *crossSec = new CollapsibleSection("CROSSHAIR CONFIGURATION", "#38bdf8", false, codPage);
        auto *crossLay = crossSec->contentLayout();

        auto *crossCheck = new QCheckBox("Activer le crosshair", crossSec);
        crossCheck->setChecked(crosshairCfg_.enabled);
        crossCheck->setFocusPolicy(Qt::NoFocus);
        crossLay->addWidget(crossCheck);

        // Style de crosshair
        auto *styleLbl = new QLabel("Style", crossSec);
        styleLbl->setStyleSheet("color: #9aa4b2; font-size: 11px; font-weight: 600; background: transparent;");
        crossLay->addWidget(styleLbl);

        auto *styleCombo = new QComboBox(crossSec);
        styleCombo->setFocusPolicy(Qt::NoFocus);
        styleCombo->addItems({"Croix (+)", "Croix ouverte", "Point", "Cercle", "Croix + Cercle"});
        styleCombo->setCurrentIndex(crosshairCfg_.style);
        crossLay->addWidget(styleCombo);

        // Couleur du crosshair (palette rapide + sélecteur libre)
        auto *colorHdr = new QHBoxLayout();
        auto *colorLbl = new QLabel("Couleur", crossSec);
        colorLbl->setStyleSheet("color: #9aa4b2; font-size: 11px; font-weight: 600; background: transparent;");
        auto *colorPreview = new QLabel(crossSec);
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
            auto *sw = new QPushButton(crossSec);
            sw->setFixedSize(22, 22);
            sw->setFocusPolicy(Qt::NoFocus);
            sw->setCursor(Qt::PointingHandCursor);
            sw->setStyleSheet(QString(
                "QPushButton { background-color: %1; border: 1px solid #475569; border-radius: 4px; }"
                "QPushButton:hover { border: 2px solid #ffffff; }").arg(pc.name()));
            QObject::connect(sw, &QPushButton::clicked, this, [applyCrosshairColor, pc]() {
                applyCrosshairColor(pc);
            });
            swatchRow->addWidget(sw);
        }
        auto *pickColorBtn = new QPushButton("...", crossSec);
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
        auto *sizeLbl = new QLabel("Taille", crossSec);
        sizeLbl->setStyleSheet("color: #9aa4b2; font-size: 11px; font-weight: 600; background: transparent;");
        auto *sizeValLbl = new QLabel(QString("%1 px").arg(crosshairCfg_.sizePx), crossSec);
        sizeValLbl->setStyleSheet("color: #e6edf3; font-family: Consolas; font-size: 11px; background: transparent;");
        sizeHdr->addWidget(sizeLbl);
        sizeHdr->addStretch(1);
        sizeHdr->addWidget(sizeValLbl);
        crossLay->addLayout(sizeHdr);

        auto *sizeSlider = new QSlider(Qt::Horizontal, crossSec);
        sizeSlider->setRange(4, 40);
        sizeSlider->setValue(crosshairCfg_.sizePx);
        sizeSlider->setFocusPolicy(Qt::NoFocus);
        crossLay->addWidget(sizeSlider);

        // Épaisseur du trait
        auto *thickHdr = new QHBoxLayout();
        auto *thickLbl = new QLabel("Epaisseur du trait", crossSec);
        thickLbl->setStyleSheet("color: #9aa4b2; font-size: 11px; font-weight: 600; background: transparent;");
        auto *thickValLbl = new QLabel(QString("%1 px").arg(crosshairCfg_.thicknessPx), crossSec);
        thickValLbl->setStyleSheet("color: #e6edf3; font-family: Consolas; font-size: 11px; background: transparent;");
        thickHdr->addWidget(thickLbl);
        thickHdr->addStretch(1);
        thickHdr->addWidget(thickValLbl);
        crossLay->addLayout(thickHdr);

        auto *thickSlider = new QSlider(Qt::Horizontal, crossSec);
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

        sectionsLayout->addWidget(crossSec);

        // ── Section 3 (CoD MW4) : AFFICHAGE (FPS / vitesse cam / couleur / taille / position) ──
        auto *dispSec = new CollapsibleSection("AFFICHAGE", "#f59e0b", false, codPage);
        auto *dispLay = dispSec->contentLayout();

        auto *fpsCheck = new QCheckBox("Afficher les FPS", dispSec);
        fpsCheck->setChecked(displayCfg_.showFps);
        fpsCheck->setFocusPolicy(Qt::NoFocus);
        dispLay->addWidget(fpsCheck);

        auto *camCheck = new QCheckBox("Afficher la vitesse cam", dispSec);
        camCheck->setChecked(displayCfg_.showCamFps);
        camCheck->setFocusPolicy(Qt::NoFocus);
        dispLay->addWidget(camCheck);

        // Position à l'écran
        auto *posLbl = new QLabel("Position a l'ecran", dispSec);
        posLbl->setStyleSheet("color: #9aa4b2; font-size: 11px; font-weight: 600; background: transparent;");
        dispLay->addWidget(posLbl);

        auto *posCombo = new QComboBox(dispSec);
        posCombo->setFocusPolicy(Qt::NoFocus);
        posCombo->addItems({"Haut-Gauche", "Haut-Centre", "Haut-Droite", "Bas-Gauche", "Bas-Centre", "Bas-Droite"});
        posCombo->setCurrentIndex(displayCfg_.position);
        dispLay->addWidget(posCombo);

        // Couleur du texte Affichage
        auto *dispColHdr = new QHBoxLayout();
        auto *dispColLbl = new QLabel("Couleur", dispSec);
        dispColLbl->setStyleSheet("color: #9aa4b2; font-size: 11px; font-weight: 600; background: transparent;");
        auto *dispColPreview = new QLabel(dispSec);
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
            auto *sw = new QPushButton(dispSec);
            sw->setFixedSize(22, 22);
            sw->setFocusPolicy(Qt::NoFocus);
            sw->setCursor(Qt::PointingHandCursor);
            sw->setStyleSheet(QString(
                "QPushButton { background-color: %1; border: 1px solid #475569; border-radius: 4px; }"
                "QPushButton:hover { border: 2px solid #ffffff; }").arg(pc.name()));
            QObject::connect(sw, &QPushButton::clicked, this, [applyDispColor, pc]() {
                applyDispColor(pc);
            });
            dispSwatchRow->addWidget(sw);
        }
        auto *dispPickBtn = new QPushButton("...", dispSec);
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
        auto *dispSizeLbl = new QLabel("Taille du texte", dispSec);
        dispSizeLbl->setStyleSheet("color: #9aa4b2; font-size: 11px; font-weight: 600; background: transparent;");
        auto *dispSizeValLbl = new QLabel(QString("%1 px").arg(displayCfg_.fontSizePx), dispSec);
        dispSizeValLbl->setStyleSheet("color: #e6edf3; font-family: Consolas; font-size: 11px; background: transparent;");
        dispSizeHdr->addWidget(dispSizeLbl);
        dispSizeHdr->addStretch(1);
        dispSizeHdr->addWidget(dispSizeValLbl);
        dispLay->addLayout(dispSizeHdr);

        auto *dispSizeSlider = new QSlider(Qt::Horizontal, dispSec);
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

        sectionsLayout->addWidget(dispSec);
        sectionsLayout->addStretch(1);
        gameConfigStack_->addWidget(codPage);

        // ══════ PAGE 1 : Fortnite (configuration dédiée indépendante de CoD) ══════
        auto *fnPage = new QWidget(gameConfigStack_);
        fnPage->setStyleSheet("background: transparent;");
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

        gameConfigStack_->setCurrentIndex(initGameIdx);
        QObject::connect(gameCombo_, qOverload<int>(&QComboBox::currentIndexChanged), this, [this](int idx) {
            if (idx < 0 || idx >= static_cast<int>(games_.size())) return;
            if (idx != 0 && testPreviewActive_.load()) {
                setTestPreviewMode(false);
            }
            activeGameIdx_.store(idx);
            gameReloadRequested_.store(true);
            if (gameConfigStack_ && idx < gameConfigStack_->count()) {
                gameConfigStack_->setCurrentIndex(idx);
            }
            overlayDirty_ = true;
            dispCv_.notify_one();
            capCv_.notify_one();
            logMessage(QString("[Jeu] Profil selectionne : %1").arg(games_[idx].displayName));
        });

        scroll->setWidget(gameConfigStack_);
        cfgRootLayout->addWidget(scroll, 1);

        auto *hintLbl = new QLabel(
            "1-4: Profils vue | F: Plein ecran | R: Overlays | G: Aim | Q: Quitter",
            configPanel_);
        hintLbl->setWordWrap(true);
        hintLbl->setStyleSheet("color: #6e7681; font-size: 10px; background: transparent;");
        cfgRootLayout->addWidget(hintLbl);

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
        });
        hudTimer->start(100);

        lecteur_ = std::thread([this] { workerLoop(); });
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
        if (captureThread_.joinable()) {
            captureThread_.join();
        }
    }

protected:
    void keyPressEvent(QKeyEvent *e) override {
        // Touches 1, 2, 3, 4 de la rangée alphanumérique (compatible AZERTY sans Shift via nativeVirtualKey + QWERTY)
        if (!(e->modifiers() & Qt::KeypadModifier)) {
            const quint32 vk = e->nativeVirtualKey();
            if (vk == '1' || e->key() == Qt::Key_1 || e->key() == Qt::Key_Ampersand) {
                applyViewProfile(1);
                return;
            }
            if (vk == '2' || e->key() == Qt::Key_2 || e->key() == Qt::Key_Eacute) {
                applyViewProfile(2);
                return;
            }
            if (vk == '3' || e->key() == Qt::Key_3 || e->key() == Qt::Key_QuoteDbl) {
                applyViewProfile(3);
                return;
            }
            if (vk == '4' || e->key() == Qt::Key_4 || e->key() == Qt::Key_Apostrophe) {
                applyViewProfile(4);
                return;
            }
        }

        switch (e->key()) {
        case Qt::Key_Q:
            close();
            break;
        case Qt::Key_Escape:
            if (testPreviewActive_.load()) {
                setTestPreviewMode(false);
            } else {
                close();
            }
            break;
        case Qt::Key_F:
            if (isFullScreen()) {
                applyViewProfile(lastWindowedProfile_);
            } else {
                applyViewProfile(4);
            }
            break;
        case Qt::Key_H:
            showHud_ = !showHud_;
            refreshHudTexture();
            dispCv_.notify_one();
            break;
        case Qt::Key_V:
            vsync_ = !vsync_;
            dispCv_.notify_one();
            logMessage(QString("[Display] VSync: %1").arg(vsync_.load() ? "ON" : "OFF (DirectFlip/VRR)"));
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
            logMessage(QString("[Aim] Overlay (touche R) : %1").arg(next ? "ON" : "OFF"));
            break;
        }
        case Qt::Key_Z:
            roiActif_ = !roiActif_;
            logMessage(QString("[IA] Mode capture : %1").arg(roiActif_.load() ? "ROI 640" : "FULL"));
            break;
        case Qt::Key_G: {
            const bool next = !trackingActif_.load();
            trackingActif_.store(next);
            if (aimCheckBox_) {
                aimCheckBox_->blockSignals(true);
                aimCheckBox_->setChecked(next);
                aimCheckBox_->blockSignals(false);
            }
            logMessage(QString("[IHM] Aim Assist (touche G) : %1").arg(next ? "ACTIVE" : "DESACTIVE"));
            break;
        }
        case Qt::Key_Up:
        case Qt::Key_Plus:
            trackingGain_.store(std::min(2.50, trackingGain_.load() + 0.15));
            logMessage(QString("[Tracking] Vitesse = %1x").arg(trackingGain_.load(), 0, 'f', 2));
            break;
        case Qt::Key_Down:
        case Qt::Key_Minus:
            trackingGain_.store(std::max(0.25, trackingGain_.load() - 0.15));
            logMessage(QString("[Tracking] Vitesse = %1x").arg(trackingGain_.load(), 0, 'f', 2));
            break;
        case Qt::Key_Right:
            setTagOffsets(int(std::round(tagOffsetXPx_.load())),
                          int(std::round(tagOffsetYPx_.load())) + 5,
                          true);
            break;
        case Qt::Key_Left:
            setTagOffsets(int(std::round(tagOffsetXPx_.load())),
                          int(std::round(tagOffsetYPx_.load())) - 5,
                          true);
            break;
        case Qt::Key_B:
            bodyAsync_ = !bodyAsync_;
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
                logMessage(QString("[Test HID] Touche T : rotation droite (+%1) pendant %2 s")
                               .arg(kTestRotateStick, 0, 'f', 0)
                               .arg(kTestRotateDurationMs / 1000.0, 0, 'f', 1));
            }
            break;
        default:
            QWidget::keyPressEvent(e);
        }
    }

private:
    QString settingsFilePath() const {
        const auto p = getExecutableDir() / "VectorAim.ini";
        return QString::fromStdString(p.u8string());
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
        aimOverlayCfg_.showGenericBody = s.value("aim/showGenericBody", aimOverlayCfg_.showGenericBody).toBool();
        aimOverlayCfg_.roiShape        = std::clamp(s.value("aim/roiShape", aimOverlayCfg_.roiShape).toInt(), 0, 1);
        aimOverlayCfg_.roiRadiusPx     = std::clamp(s.value("aim/roiRadiusPx", aimOverlayCfg_.roiRadiusPx).toInt(), 80, 500);
        roiShapeAtomic_.store(aimOverlayCfg_.roiShape);
        roiRadiusAtomic_.store(aimOverlayCfg_.roiRadiusPx);
        {
            const QColor c(s.value("aim/roiColor", aimOverlayCfg_.roiColor.name()).toString());
            if (c.isValid()) aimOverlayCfg_.roiColor = c;
        }
        trackingGain_.store(std::clamp(s.value("aim/gain", trackingGain_.load()).toDouble(), 0.25, 2.50));
        tagOffsetXPx_.store(std::clamp(s.value("aim/offsetXPx", tagOffsetXPx_.load()).toDouble(), -100.0, 100.0));
        tagOffsetYPx_.store(std::clamp(s.value("aim/offsetYPx", tagOffsetYPx_.load()).toDouble(), -50.0, 150.0));
        randomAimEnabled_.store(s.value("aim/randomEnabled", randomAimEnabled_.load()).toBool());
        randomAimRadiusPx_.store(std::clamp(s.value("aim/randomRadiusPx", randomAimRadiusPx_.load()).toInt(), 4, 60));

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
            s.setValue("aim/showGenericBody", aimOverlayCfg_.showGenericBody);
            s.setValue("aim/roiShape", aimOverlayCfg_.roiShape);
            s.setValue("aim/roiRadiusPx", aimOverlayCfg_.roiRadiusPx);
            s.setValue("aim/roiColor", aimOverlayCfg_.roiColor.name());
        }
        s.setValue("aim/enabled", trackingActif_.load());
        s.setValue("aim/showOverlay", showOverlays_.load());
        s.setValue("aim/gain", trackingGain_.load());
        s.setValue("aim/offsetXPx", tagOffsetXPx_.load());
        s.setValue("aim/offsetYPx", tagOffsetYPx_.load());
        s.setValue("aim/randomEnabled", randomAimEnabled_.load());
        s.setValue("aim/randomRadiusPx", randomAimRadiusPx_.load());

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
            logMessage(QString("[Aim] Accroche : X=%1%2 px, Y=%3%4 px")
                           .arg(cx >= 0 ? "+" : "").arg(cx)
                           .arg(cy >= 0 ? "+" : "").arg(cy));
        }
    }

    void setTestPreviewMode(bool enabled) {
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
            testPreviewBtn_->setText(enabled ? "Retour a la fenetre de jeu" : "Image de test d'accroche");
        }
        if (enabled && aimPreview_) {
            aimPreview_->setOffset(int(std::round(tagOffsetXPx_.load())), int(std::round(tagOffsetYPx_.load())));
            aimPreview_->setRandomZone(randomAimEnabled_.load(), randomAimRadiusPx_.load());
            aimPreview_->update();
        } else {
            overlayDirty_ = true;
            dispCv_.notify_one();
        }
        logMessage(enabled ? "[Aim] Mode image de test d'accroche ACTIVE"
                           : "[Aim] Retour a la fenetre de jeu");
    }

    void applyViewProfile(int profile) {
        if (profile >= 1 && profile <= 3) {
            lastWindowedProfile_ = profile;
        }
        switch (profile) {
        case 1:
            if (isFullScreen()) showNormal();
            if (configPanel_) {
                configPanel_->setFixedWidth(320);
                configPanel_->show();
            }
            if (logPanel_) {
                logPanel_->setFixedHeight(160);
                logPanel_->show();
            }
            logMessage("[IHM] Profil 1 : Tous les panels");
            break;
        case 2:
            if (isFullScreen()) showNormal();
            if (configPanel_) {
                configPanel_->setFixedWidth(320);
                configPanel_->show();
            }
            if (logPanel_) logPanel_->hide();
            logMessage("[IHM] Profil 2 : Jeu + Configuration (sans logs)");
            break;
        case 3:
            if (isFullScreen()) showNormal();
            if (configPanel_) configPanel_->hide();
            if (logPanel_) logPanel_->hide();
            logMessage("[IHM] Profil 3 : Fenetre de jeu seule");
            break;
        case 4:
            if (configPanel_) configPanel_->hide();
            if (logPanel_) logPanel_->hide();
            if (!isFullScreen()) showFullScreen();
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
            t2StatusLbl_->setText(t2Ok ? "Titan Two : CONNECTE" : "Titan Two : HORS LIGNE");
            t2StatusLbl_->setStyleSheet(
                t2Ok
                    ? "QLabel#statusPill { color: #4ade80; border-color: #22c55e; background-color: #0e1f16; border-radius: 6px; padding: 5px 8px; font-family: Consolas; font-size: 12px; }"
                    : "QLabel#statusPill { color: #f87171; border-color: #ef4444; background-color: #261216; border-radius: 6px; padding: 5px 8px; font-family: Consolas; font-size: 12px; }");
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
            if (capOk) {
                const QString display = capName.isEmpty() ? "Elgato" : capName;
                capStatusLbl_->setText(QString("Capture : %1").arg(display));
                capStatusLbl_->setStyleSheet(
                    "QLabel#statusPill { color: #4ade80; border-color: #22c55e; background-color: #0e1f16; border-radius: 6px; padding: 5px 8px; font-family: Consolas; font-size: 12px; }");
            } else {
                capStatusLbl_->setText("Capture : NON CONNECTEE");
                capStatusLbl_->setStyleSheet(
                    "QLabel#statusPill { color: #f87171; border-color: #ef4444; background-color: #261216; border-radius: 6px; padding: 5px 8px; font-family: Consolas; font-size: 12px; }");
            }
        }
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

            if (!needRedraw || testPreviewActive_.load()) continue;

            // Construit les lignes GPU (ROI carré/rond + boîtes + cibles) et les badges ALLY / ENEMY si activés
            lineVerts.clear();
            overlayLabels.clear();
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

                std::lock_guard<std::mutex> verrou(mutex_);
                if (roiRectRecu_.width > 0 && roiRectRecu_.height > 0) {
                    if (aimCfg.roiShape == 1) {
                        const double rcx = roiRectRecu_.x + roiRectRecu_.width * 0.5;
                        const double rcy = roiRectRecu_.y + roiRectRecu_.height * 0.5;
                        const double rad = std::min(roiRectRecu_.width, roiRectRecu_.height) * 0.5;
                        addCircleLines(lineVerts, rcx, rcy, rad, vidW, vidH, rr, rg, rb, ra, 64);
                    } else {
                        addRectLines(lineVerts, roiRectRecu_, vidW, vidH, rr, rg, rb, ra);
                    }
                }
                if (aimCfg.showGenericBody) {
                    for (const auto &r : personnesRecues_) {
                        addRectLines(lineVerts, r, vidW, vidH, 0.45f, 0.45f, 0.45f, 0.75f);
                    }
                }
                for (const auto &b : corpsAlliesRecus_) {
                    addThickRectLines(lineVerts, b, vidW, vidH, 0.0f, 0.75f, 1.0f, 0.95f);
                }
                for (const auto &b : corpsEnnemisRecus_) {
                    addThickRectLines(lineVerts, b, vidW, vidH, 1.0f, 0.15f, 0.15f, 0.95f);
                }
                for (const auto &a : tagsAlliesRecus_) {
                    addThickRectLines(lineVerts, a, vidW, vidH, 0.0f, 0.75f, 1.0f, 1.0f);
                    overlayLabels.push_back({static_cast<float>(a.x), static_cast<float>(a.y), 0});
                }
                for (const auto &t : tagsRecus_) {
                    addThickRectLines(lineVerts, t, vidW, vidH, 1.0f, 0.12f, 0.12f, 1.0f);
                    overlayLabels.push_back({static_cast<float>(t.x), static_cast<float>(t.y), 1});
                }
                for (const auto &c : ciblesRecues_) {
                    if (randomAimEnabled_.load()) {
                        const double rrPx = static_cast<double>(std::clamp(randomAimRadiusPx_.load(), 4, 60));
                        addCircleLines(lineVerts, c.x, c.y, rrPx, vidW, vidH, 1.0f, 0.30f, 0.25f, 0.90f, 36);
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
                    if (randomAimEnabled_.load()) {
                        addFilledDot(lineVerts, predXRecu_, predYRecu_, 4.5, vidW, vidH, 1.0f, 0.18f, 0.18f, 1.0f);
                    } else {
                        addCircleLines(lineVerts, predXRecu_, predYRecu_, 5.0, vidW, vidH, 0.0f, 1.0f, 1.0f, 1.0f);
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
            renderer.renderAndPresent(lineVerts, overlayLabels, hudVisibleAtomic_.load(), hudPositionAtomic_.load(), vsync_.load());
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

                auto newBody = std::make_unique<Yolo>(bodyModelPath, kModelSize);
                newBody->seuil = activeProfile.confBody;
                newBody->classePersonne = 0;
                newBody->classeTagAllie = -1;
                newBody->classeTagEnnemi = -1;

                auto newTag = std::make_unique<Yolo>(tagModelPath, kModelSize);
                newTag->seuil = activeProfile.confTag;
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
            return;
        }

        titan::TitanTwoHid t2(titanIndex_);
        t2ConnectedAtomic_.store(t2.isOpen());
        logMessage(QString("[Init] Moteur=%1 | HID=%2 | T2:%3")
                       .arg(yoloBody ? QString::fromStdString(yoloBody->providerName()) : QString("En attente"))
                       .arg(titan::TitanTwoHid::backendName())
                       .arg(t2.isOpen() ? "OK" : "OFF"));

        annonce("Ouverture Elgato 1080p120 (Media Foundation)...");
        captureThread_ = std::thread([this] { captureLoop(); });
        bool firstInfer = true;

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
        std::vector<cv::Rect> latestPersonnes;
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

                std::vector<cv::Rect> rects;
                rects.reserve(objs.size());
                for (const auto &o : objs) {
                    if (o.type == KindObjet::Personne) {
                        cv::Rect r(
                            int(std::round(o.rectangle.x * msx)) + roiOff.x,
                            int(std::round(o.rectangle.y * msy)) + roiOff.y,
                            int(std::round(o.rectangle.width * msx)),
                            int(std::round(o.rectangle.height * msy))
                        );
                        rects.push_back(r);
                    }
                }

                lk.lock();
                latestPersonnes = std::move(rects);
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

        // Anti-clignotement visuel pour les tags ALLY / ENEMY (maintien kTagHoldMs ms en cas de miss isolé)
        struct HeldTag {
            cv::Rect rect;
            std::chrono::steady_clock::time_point lastSeen;
        };
        std::vector<HeldTag> heldEnemyTags;
        std::vector<HeldTag> heldAllyTags;

        uint64_t lastSeq = 0;
        double camFps = 0.0;
        auto yoloT0 = std::chrono::steady_clock::now();
        int yoloCount = 0;
        auto lastT2Retry = yoloT0;
        double fps = 0.0;

        // État feedforward & lissage stick (identique à test_model_on_elgato.py)
        bool hasPrevCible = false;
        double prevCibleX = 0.0;
        double prevCibleY = 0.0;
        std::chrono::steady_clock::time_point prevCibleTime{};
        double vx = 0.0;
        double vy = 0.0;
        double smoothRx = 0.0;
        double smoothRy = 0.0;
        bool testRotateWasActive = false;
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
                hasPrevCible = false;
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

            if (firstInfer) {
                firstInfer = false;
                annonce("Compilation moteur GPU (1er frame)...");
            }

            const auto t0 = std::chrono::steady_clock::now();
            double echelle = 1.0;
            int padX = 0;
            int padY = 0;
            std::vector<cv::Rect> personnes;
            std::vector<Objet> objetsTag;
            double bodyMs = 0.0;
            double tagMs = 0.0;
            const bool asyncMode = bodyAsync_.load();

#ifdef HAVE_ONNXRUNTIME
            Yolo::prepareBlob(frameInfer, kModelSize, sharedBlobMat, scratchRedim, scratchCarre, echelle, padX, padY);
            const float *blobPtr = sharedBlobMat.ptr<float>();
            const size_t blobElems = sharedBlobMat.total();

            if (!asyncMode) {
                const auto tb0 = std::chrono::steady_clock::now();
                const auto objsB = yoloBody->detecteBlob(blobPtr, blobElems,
                                                         frameInfer.cols, frameInfer.rows, echelle, padX, padY);
                const auto tb1 = std::chrono::steady_clock::now();
                objetsTag = yoloTag->detecteBlob(blobPtr, blobElems,
                                                 frameInfer.cols, frameInfer.rows, echelle, padX, padY);
                const auto tb2 = std::chrono::steady_clock::now();

                bodyMs = std::chrono::duration<double, std::milli>(tb1 - tb0).count();
                tagMs  = std::chrono::duration<double, std::milli>(tb2 - tb1).count();
                personnes.reserve(objsB.size());
                for (const auto &o : objsB) {
                    if (o.type == KindObjet::Personne) {
                        cv::Rect r(
                            int(std::round(o.rectangle.x * mapScaleX)) + roiRect.x,
                            int(std::round(o.rectangle.y * mapScaleY)) + roiRect.y,
                            int(std::round(o.rectangle.width * mapScaleX)),
                            int(std::round(o.rectangle.height * mapScaleY))
                        );
                        personnes.push_back(r);
                    }
                }
            } else {
                bool launchedBody = false;
                {
                    std::unique_lock<std::mutex> lk(bodyMtx);
                    if (!bodyBusy) {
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
                        launchedBody = true;
                    }
                }
                if (launchedBody) {
                    bodyCv.notify_one();
                }

                const auto tt0 = std::chrono::steady_clock::now();
                objetsTag = yoloTag->detecteBlob(blobPtr, blobElems,
                                                 frameInfer.cols, frameInfer.rows, echelle, padX, padY);
                const auto tt1 = std::chrono::steady_clock::now();
                tagMs = std::chrono::duration<double, std::milli>(tt1 - tt0).count();

                {
                    std::lock_guard<std::mutex> lk(bodyMtx);
                    personnes = latestPersonnes;
                    bodyMs = latestBodyMs;
                }
            }
#else
            const auto tb0 = std::chrono::steady_clock::now();
            const auto objetsBody = yoloBody->detecte(frameInfer);
            const auto tb1 = std::chrono::steady_clock::now();
            objetsTag = yoloTag->detecte(frameInfer);
            const auto tb2 = std::chrono::steady_clock::now();
            bodyMs = std::chrono::duration<double, std::milli>(tb1 - tb0).count();
            tagMs = std::chrono::duration<double, std::milli>(tb2 - tb1).count();
            for (const auto &obj : objetsBody) {
                if (obj.type == KindObjet::Personne) {
                    cv::Rect r(
                        int(std::round(obj.rectangle.x * mapScaleX)) + roiRect.x,
                        int(std::round(obj.rectangle.y * mapScaleY)) + roiRect.y,
                        int(std::round(obj.rectangle.width * mapScaleX)),
                        int(std::round(obj.rectangle.height * mapScaleY))
                    );
                    personnes.push_back(r);
                }
            }
#endif
            const auto tEnd = std::chrono::steady_clock::now();
            const double totalMs = std::chrono::duration<double, std::milli>(tEnd - t0).count();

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

            // Filtre les détections génériques de personnes selon la forme du ROI (Carré / Rond)
            personnes.erase(
                std::remove_if(personnes.begin(), personnes.end(), [&](const cv::Rect &p) {
                    return !isInsideRoi(p.x + p.width * 0.5, p.y + p.height * 0.5);
                }),
                personnes.end());

            std::vector<cv::Rect> tagsAlliesRects;
            std::vector<cv::Rect> tagsRects;
            std::vector<Objet> tagsEnnemis;
            tagsAlliesRects.reserve(objetsTag.size());
            tagsRects.reserve(objetsTag.size());
            tagsEnnemis.reserve(objetsTag.size());

            for (auto obj : objetsTag) {
                obj.rectangle = cv::Rect(
                    int(std::round(obj.rectangle.x * mapScaleX)) + roiRect.x,
                    int(std::round(obj.rectangle.y * mapScaleY)) + roiRect.y,
                    int(std::round(obj.rectangle.width * mapScaleX)),
                    int(std::round(obj.rectangle.height * mapScaleY))
                );
                const double tcx = obj.rectangle.x + obj.rectangle.width * 0.5;
                const double tcy = obj.rectangle.y + obj.rectangle.height * 0.5;
                if (!isInsideRoi(tcx, tcy)) continue;

                if (obj.type == KindObjet::TagEnnemi) {
                    tagsRects.push_back(obj.rectangle);
                    tagsEnnemis.push_back(obj);
                } else if (obj.type == KindObjet::TagAllie) {
                    tagsAlliesRects.push_back(obj.rectangle);
                }
            }

            // Met à jour la persistance anti-clignotement (kTagHoldMs ms) pour des badges ALLY/ENEMY stables
            auto updateHeld = [&](std::vector<HeldTag> &held, const std::vector<cv::Rect> &fresh) {
                for (const auto &r : fresh) {
                    const double rcx = r.x + r.width * 0.5;
                    const double rcy = r.y + r.height * 0.5;
                    HeldTag *best = nullptr;
                    double bestD = 90.0;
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
                        best->rect = r;
                        best->lastSeen = tEnd;
                    } else {
                        held.push_back({r, tEnd});
                    }
                }
                held.erase(std::remove_if(held.begin(), held.end(), [&](const HeldTag &h) {
                               return std::chrono::duration_cast<std::chrono::milliseconds>(tEnd - h.lastSeen).count() > kTagHoldMs;
                           }),
                           held.end());
            };
            updateHeld(heldEnemyTags, tagsRects);
            updateHeld(heldAllyTags, tagsAlliesRects);

            std::vector<cv::Rect> displayEnemyTags;
            displayEnemyTags.reserve(heldEnemyTags.size());
            for (const auto &h : heldEnemyTags) displayEnemyTags.push_back(h.rect);

            std::vector<cv::Rect> displayAllyTags;
            displayAllyTags.reserve(heldAllyTags.size());
            for (const auto &h : heldAllyTags) displayAllyTags.push_back(h.rect);

            // Association visuelle corps <-> tags (rouge = ennemi, bleu = allié)
            std::vector<cv::Rect> corpsEnnemis;
            std::vector<cv::Rect> corpsAllies;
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

            // Sélection directe du tag ENEMY le plus proche du centre du curseur (dans la zone ROI Carré/Rond)
            bool found = false;
            double bestDist2 = 1e18;
            Cible bestCible{0.0, 0.0, false};
            std::vector<Cible> cibles;

            const double offsetXPx = tagOffsetXPx_.load();
            const double offsetYPx = tagOffsetYPx_.load();
            for (const auto &h : heldEnemyTags) {
                const auto ageMs = std::chrono::duration_cast<std::chrono::milliseconds>(tEnd - h.lastSeen).count();
                if (ageMs > kTrackHoldMs) continue;

                const double tx = h.rect.x + h.rect.width * 0.5 + offsetXPx;
                const double ty = h.rect.y + h.rect.height + offsetYPx;
                if (!isInsideRoi(h.rect.x + h.rect.width * 0.5, h.rect.y + h.rect.height * 0.5)) continue;

                const double dx = tx - cx0;
                const double dy = ty - cy0;
                const double d2 = dx * dx + dy * dy;
                if (d2 < bestDist2) {
                    bestDist2 = d2;
                    bestCible = {tx, ty, true};
                    found = true;
                }
            }
            if (found) {
                cibles.push_back(bestCible);
            }

            // Calcul côté C++ : erreur pixels -> prédiction vitesse -> commande stick (-100..100) avec deadzone + min stick
            double rx = 0.0;
            double ry = 0.0;
            double errDx = 0.0;
            double errDy = 0.0;
            bool hasPred = false;
            double predX = 0.0;
            double predY = 0.0;

            const double gainMult = trackingGain_.load();
            const double effGainScale = std::min(kGainScalePx, roiRad);
            auto axisToStick = [gainMult, effGainScale](double errPx) -> double {
                const double a = std::abs(errPx);
                if (a <= kAimDeadzonePx) return 0.0;
                const double norm = std::clamp((a - kAimDeadzonePx) / std::max(1.0, effGainScale - kAimDeadzonePx), 0.0, 1.0);
                const double mag = (kMinStick + (kMaxStick - kMinStick) * std::pow(norm, kStickGamma)) * gainMult;
                return titan::clampStick((errPx >= 0.0 ? 1.0 : -1.0) * mag);
            };

            if (found && trackingActif_.load()) {
                const auto nowFf = std::chrono::steady_clock::now();
                if (hasPrevCible) {
                    const double dtFf = std::chrono::duration<double>(nowFf - prevCibleTime).count();
                    if (dtFf > 1e-4) {
                        double rawVx = (bestCible.x - prevCibleX) / dtFf;
                        double rawVy = (bestCible.y - prevCibleY) / dtFf;
                        if (std::abs(rawVx) < kVelDeadzone) rawVx = 0.0;
                        if (std::abs(rawVy) < kVelDeadzone) rawVy = 0.0;
                        rawVx = std::clamp(rawVx, -kVelMaxPxS, kVelMaxPxS);
                        rawVy = std::clamp(rawVy, -kVelMaxPxS, kVelMaxPxS);
                        vx = kVelLissage * vx + (1.0 - kVelLissage) * rawVx;
                        vy = kVelLissage * vy + (1.0 - kVelLissage) * rawVy;
                    }
                }
                prevCibleX = bestCible.x;
                prevCibleY = bestCible.y;
                prevCibleTime = nowFf;
                hasPrevCible = true;

                predX = bestCible.x + vx * kDeltaT;
                predY = bestCible.y + vy * kDeltaT;
                if (randomAimEnabled_.load()) {
                    const double dtRand = std::chrono::duration<double>(nowFf - lastRandTime).count();
                    lastRandTime = nowFf;
                    randOsc.step(dtRand, static_cast<double>(std::clamp(randomAimRadiusPx_.load(), 4, 60)));
                    predX += randOsc.curX;
                    predY += randOsc.curY;
                } else {
                    randOsc.reset();
                    lastRandTime = nowFf;
                }
                hasPred = true;

                errDx = predX - cx0;
                errDy = predY - cy0;
                rx = axisToStick(errDx);
                ry = axisToStick(errDy);
            } else {
                hasPrevCible = false;
                vx = 0.0;
                vy = 0.0;
                randOsc.reset();
                lastRandTime = std::chrono::steady_clock::now();
            }

            if (found && trackingActif_.load()) {
                smoothRx = kSmoothStick * smoothRx + (1.0 - kSmoothStick) * rx;
                smoothRy = kSmoothStick * smoothRy + (1.0 - kSmoothStick) * ry;
            } else {
                // Arrêt net dès qu'aucun tag ennemi n'est verrouillé (pas de traîne)
                smoothRx = 0.0;
                smoothRy = 0.0;
            }

            const auto [testActive, testRemSec] = getTestRotate();
            int written = 0;
            double sentRx = smoothRx;
            double sentRy = smoothRy;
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
                written = t2.send({1.0, sentRx, sentRy});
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
    QCheckBox *overlayCheckBox_ = nullptr;
    QSlider *offsetXSlider_ = nullptr;
    QSlider *offsetYSlider_ = nullptr;
    QLabel *offsetXValLbl_ = nullptr;
    QLabel *offsetYValLbl_ = nullptr;
    QPushButton *testPreviewBtn_ = nullptr;
    QComboBox *captureCombo_ = nullptr;
    QComboBox *gameCombo_ = nullptr;
    QLabel *t2StatusLbl_ = nullptr;
    QLabel *capStatusLbl_ = nullptr;
    QPlainTextEdit *logView_ = nullptr;
    std::atomic<bool> testPreviewActive_{false};
    int lastUiT2State_ = -1;
    int lastWindowedProfile_ = 1;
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
    std::atomic<double> tagOffsetXPx_{kTagAimOffsetXPx}; // Décalage horizontal par rapport au centre du tag en pixels
    std::atomic<double> tagOffsetYPx_{kTagAimOffsetPx}; // Décalage sous le bas du tag en pixels (Flèche Gauche/Droite)
    std::atomic<bool> randomAimEnabled_{false};         // Mode tir aléatoire (oscillation fluide dans un rond)
    std::atomic<int> randomAimRadiusPx_{kDefaultRandRadPx}; // Rayon du rond aléatoire en pixels (4..60 px)
    std::atomic<bool> bodyAsync_{false}; // SEQ par défaut : évite la sérialisation Stream 0 entre 2 threads CUDA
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

    Fenetre fenetre(camIndex, titanIndex, gpuIndex);
    fenetre.show();
    const int rc = app.exec();
#ifdef _WIN32
    timeEndPeriod(1);
#endif
    return rc;
}
