#include <QApplication>
#include <QElapsedTimer>
#include <QFont>
#include <QFontMetrics>
#include <QGuiApplication>
#include <QImage>
#include <QKeyEvent>
#include <QPainter>
#include <QPen>
#include <QResizeEvent>
#include <QScreen>
#include <QShowEvent>
#include <QString>
#include <QTimer>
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
#include <iostream>
#include <memory>
#include <mutex>
#include <opencv2/opencv.hpp>
#include <string>
#include <thread>
#include <vector>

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
constexpr double kSmoothStick    = 0.20;  // Lissage léger (réactif sans retard)
constexpr double kTagAimOffsetPx = 40.0;  // Décalage en pixels sous le bas du tag ENEMY (vise la tête)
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
                           float a) {
    if (imgW <= 0 || imgH <= 0) return;
    constexpr int kSegs = 20;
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
#endif

} // namespace

class Fenetre : public QWidget {
public:
    Fenetre(int camIndex, int titanIndex, int gpuIndex)
        : camIndex_(camIndex), titanIndex_(titanIndex), gpuIndex_(gpuIndex) {
        setWindowTitle("VectorAim - C++ D3D11 DirectFlip 1080p120 (F=plein ecran, H=HUD, R=overlay, G=tracking, Haut/Bas=vitesse, Gauche/Droite=offsetY, Q=quitter)");
        resize(1280, 720);

#ifdef _WIN32
        setAttribute(Qt::WA_PaintOnScreen, true);
        setAttribute(Qt::WA_NativeWindow, true);
        setAttribute(Qt::WA_NoSystemBackground, true);
        setAttribute(Qt::WA_OpaquePaintEvent, true);
#endif

        statusRecu_ = "Initialisation TensorRT FP16 / CUDA...";
        badgeAllyImg_  = makeBadgeImage("ALLY",  QColor(0, 145, 235, 230));
        badgeEnemyImg_ = makeBadgeImage("ENEMY", QColor(220, 25, 25, 235));

        if (QScreen *scr = QGuiApplication::primaryScreen()) {
            std::cerr << "[Display] Ecran principal: " << scr->size().width() << "x"
                      << scr->size().height() << " @ " << scr->refreshRate() << " Hz\n";
        }

        // Rafraîchit la texture HUD (1280x28) sur le thread Qt à 10 Hz seulement (zéro coût CPU/GPU)
        auto *hudTimer = new QTimer(this);
        QObject::connect(hudTimer, &QTimer::timeout, this, [this]() { refreshHudTexture(); });
        hudTimer->start(100);

        lecteur_ = std::thread([this] { workerLoop(); });
    }

    ~Fenetre() override {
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

#ifdef _WIN32
    QPaintEngine *paintEngine() const override { return nullptr; }
#endif

protected:
    void showEvent(QShowEvent *e) override {
        QWidget::showEvent(e);
#ifdef _WIN32
        if (!renderStarted_) {
            renderStarted_ = true;
            hwnd_ = reinterpret_cast<HWND>(winId());
            const qreal dpr = devicePixelRatioF();
            pendingW_ = std::max(1, int(std::round(width() * dpr)));
            pendingH_ = std::max(1, int(std::round(height() * dpr)));
            refreshHudTexture();
            renderThread_ = std::thread([this] { renderLoop(); });
        }
#endif
    }

    void resizeEvent(QResizeEvent *e) override {
        QWidget::resizeEvent(e);
        const qreal dpr = devicePixelRatioF();
        pendingW_ = std::max(1, int(std::round(width() * dpr)));
        pendingH_ = std::max(1, int(std::round(height() * dpr)));
        resizeDirty_ = true;
        dispCv_.notify_one();
    }

    void paintEvent(QPaintEvent *) override {
        // Tout le rendu est géré par renderThread_ en Direct3D 11 natif
        dispCv_.notify_one();
    }

    void keyPressEvent(QKeyEvent *e) override {
        switch (e->key()) {
        case Qt::Key_Q:
        case Qt::Key_Escape:
            close();
            break;
        case Qt::Key_F:
            isFullScreen() ? showNormal() : showFullScreen();
            break;
        case Qt::Key_H:
            showHud_ = !showHud_;
            dispCv_.notify_one();
            break;
        case Qt::Key_V:
            vsync_ = !vsync_;
            dispCv_.notify_one();
            break;
        case Qt::Key_R:
            showOverlays_ = !showOverlays_;
            overlayDirty_ = true;
            dispCv_.notify_one();
            break;
        case Qt::Key_Z:
            roiActif_ = !roiActif_;
            break;
        case Qt::Key_G:
            trackingActif_ = !trackingActif_;
            std::cerr << "[Tracking] " << (trackingActif_.load() ? "ON" : "OFF") << "\n";
            break;
        case Qt::Key_Up:
        case Qt::Key_Plus:
            trackingGain_.store(std::min(2.50, trackingGain_.load() + 0.15));
            std::cerr << "[Tracking] Gain=" << trackingGain_.load() << "x\n";
            break;
        case Qt::Key_Down:
        case Qt::Key_Minus:
            trackingGain_.store(std::max(0.25, trackingGain_.load() - 0.15));
            std::cerr << "[Tracking] Gain=" << trackingGain_.load() << "x\n";
            break;
        case Qt::Key_Right:
            tagOffsetYPx_.store(std::min(150.0, tagOffsetYPx_.load() + 5.0));
            std::cerr << "[Tracking] OffsetY=+" << tagOffsetYPx_.load() << "px sous le tag\n";
            break;
        case Qt::Key_Left:
            tagOffsetYPx_.store(std::max(-50.0, tagOffsetYPx_.load() - 5.0));
            std::cerr << "[Tracking] OffsetY=" << tagOffsetYPx_.load() << "px sous le tag\n";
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
                std::cerr << "[Test HID] Touche T: rotation droite (+" << kTestRotateStick
                          << ") pendant " << (kTestRotateDurationMs / 1000.0) << " s\n";
            }
            break;
        default:
            QWidget::keyPressEvent(e);
        }
    }

private:
    void refreshHudTexture() {
        QString text;
        {
            std::lock_guard<std::mutex> verrou(mutex_);
            text = statusRecu_;
        }
        const QString full = text + (vsync_.load() ? " | VSync" : " | DirectFlip/VRR");
        if (full == lastHudText_) return;
        lastHudText_ = full;

        const int w = 1280;
        const int h = 28;
        QImage img(w, h, QImage::Format_ARGB32);
        img.fill(QColor(12, 12, 12, 185));
        QPainter p(&img);
        p.setPen(Qt::white);
        QFont font("Consolas");
        font.setPixelSize(13);
        p.setFont(font);
        p.drawText(QRect(10, 0, w - 20, h), Qt::AlignVCenter | Qt::AlignLeft, full);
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
            std::cerr << "[D3D11] Echec initialisation Direct3D 11.\n";
            return;
        }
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

            if (!needRedraw) continue;

            // Construit les lignes GPU (ROI + boîtes + cibles) et les badges ALLY / ENEMY si activés (touche R)
            lineVerts.clear();
            overlayLabels.clear();
            if (showOverlays_.load() && vidW > 0 && vidH > 0) {
                std::lock_guard<std::mutex> verrou(mutex_);
                if (roiRectRecu_.width > 0 && roiRectRecu_.height > 0) {
                    addRectLines(lineVerts, roiRectRecu_, vidW, vidH, 0.0f, 0.85f, 0.0f, 0.7f);
                }
                // Petit réticule central (position du curseur)
                {
                    const float chX = 2.0f * 10.0f / float(vidW);
                    const float chY = 2.0f * 10.0f / float(vidH);
                    lineVerts.push_back({-chX, 0.0f, 1.0f, 1.0f, 1.0f, 0.75f});
                    lineVerts.push_back({ chX, 0.0f, 1.0f, 1.0f, 1.0f, 0.75f});
                    lineVerts.push_back({0.0f, -chY, 1.0f, 1.0f, 1.0f, 0.75f});
                    lineVerts.push_back({0.0f,  chY, 1.0f, 1.0f, 1.0f, 0.75f});
                }
                for (const auto &r : personnesRecues_) {
                    addRectLines(lineVerts, r, vidW, vidH, 0.45f, 0.45f, 0.45f, 0.75f);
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
                    addCircleLines(lineVerts, c.x, c.y, 8.0, vidW, vidH, 0.0f, 1.0f, 0.0f, 1.0f);
                    // Ligne de visée du centre vers la cible (comme test_model_on_elgato.py)
                    const float x0 = 0.0f;
                    const float y0 = 0.0f;
                    const float x1 = (2.0f * float(c.x) / float(vidW)) - 1.0f;
                    const float y1 = 1.0f - (2.0f * float(c.y) / float(vidH));
                    lineVerts.push_back({x0, y0, 0.0f, 1.0f, 0.0f, 0.75f});
                    lineVerts.push_back({x1, y1, 0.0f, 1.0f, 0.0f, 0.75f});
                }
                if (hasPredRecu_) {
                    addCircleLines(lineVerts, predXRecu_, predYRecu_, 5.0, vidW, vidH, 0.0f, 1.0f, 1.0f, 1.0f);
                }
            }

            const auto r0 = std::chrono::steady_clock::now();
            renderer.renderAndPresent(lineVerts, overlayLabels, showHud_.load(), vsync_.load());
            const auto r1 = std::chrono::steady_clock::now();
            lastRenderMs = std::chrono::duration<double, std::milli>(r1 - r0).count();

            if (newVideo) ++dispCount;
            const double logDt = std::chrono::duration<double>(r1 - lastLog).count();
            if (logDt >= 1.0) {
                const double exactDispFps = dispCount / logDt;
                dispCount = 0;
                lastLog = r1;
                dispFps_.store(exactDispFps);
                std::cerr << "[Perf] cam=" << int(std::round(capFpsAtomic_.load()))
                          << " | disp=" << int(std::round(exactDispFps))
                          << " (present=" << lastRenderMs << "ms)"
                          << " | yolo=" << int(std::round(yoloFpsAtomic_.load()))
                          << " | vsync=" << (vsync_.load() ? "ON" : "OFF") << "\n";
            }
        }

        renderer.shutdown();
    }
#endif

    // Thread dédié à la capture Elgato 4K S : MF ASYNC (IMFSourceReaderCallback -> 120.0 FPS constants !)
    void captureLoop() {
#ifdef _WIN32
        ElgatoMfCapture mfCap;
        auto camT0 = std::chrono::steady_clock::now();
        int camCount = 0;
        double camFps = 0.0;
        bool firstLogged = false;

        auto onSample = [&](const uint8_t *data, size_t sizeBytes, int w, int h, int stride, bool isNv12, const GUID &sub) {
            if (!continuer_) return;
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
                std::cerr << "[Capture] Premiere image MF ASYNC recue (" << slot.width << "x"
                          << slot.height << ", " << (slot.isNv12 ? "NV12 brut GPU" : "BGR") << ")\n";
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

        if (mfCap.startAsync(camIndex_, 1920, 1080, 120, onSample)) {
            while (continuer_) {
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
            mfCap.close();
            return;
        }
        std::cerr << "[Capture] MF ASYNC indisponible, bascule sur DSHOW...\n";
#endif

        cv::VideoCapture cap;
        if (!cap.open(camIndex_, cv::CAP_DSHOW)) {
            capError_ = true;
            return;
        }
        cap.set(cv::CAP_PROP_FRAME_WIDTH, 1920);
        cap.set(cv::CAP_PROP_FRAME_HEIGHT, 1080);
        cap.set(cv::CAP_PROP_FPS, 60);
        cap.set(cv::CAP_PROP_BUFFERSIZE, 1);

        QElapsedTimer camTimer;
        camTimer.start();
        double dshowFps = 0.0;

        while (continuer_) {
            int writeIdx = 0;
            {
                std::lock_guard<std::mutex> lk(capMutex_);
                writeIdx = pickFreeSlot();
            }
            if (!cap.read(ring_[writeIdx].data) || ring_[writeIdx].data.empty()) {
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
                continue;
            }
            ring_[writeIdx].width = ring_[writeIdx].data.cols;
            ring_[writeIdx].height = ring_[writeIdx].data.rows;
            ring_[writeIdx].isNv12 = false;
            const double dt = camTimer.restart() / 1000.0;
            if (dt > 0.0) {
                dshowFps = (dshowFps == 0.0) ? (1.0 / dt) : (0.9 * dshowFps + 0.1 / dt);
            }
            uint64_t newSeq = 0;
            {
                std::lock_guard<std::mutex> lk(capMutex_);
                newSeq = ++capSeq_;
                ring_[writeIdx].seq = newSeq;
                latestIdx_ = writeIdx;
                capFps_ = dshowFps;
            }
            capFpsAtomic_.store(dshowFps);
            dispNotifySeq_ = newSeq;
            dispCv_.notify_one();
            capCv_.notify_one();
        }
        cap.release();
    }

    // Thread dédié : inférence GPU (TensorRT FP16 sur RTX 3070) + envoi Titan Two HID
    void workerLoop() {
        annonce("Chargement / compilation TensorRT FP16 (patiente au 1er lancement)...");

        std::unique_ptr<Yolo> yoloBody;
        std::unique_ptr<Yolo> yoloTag;
        try {
            const std::string bodyModelPath = resolveModelPath("body.vam", "yolo26n.onnx", "yolo26n.onnx", MODEL_BODY);
            const std::string tagModelPath  = resolveModelPath("tag.vam", "best.onnx", "runs/detect/train-2/weights/best.onnx", MODEL_TAG);

            yoloBody = std::make_unique<Yolo>(bodyModelPath, kModelSize);
            yoloBody->seuil = kConfBody;
            yoloBody->classePersonne = 0;
            yoloBody->classeTagAllie = -1;
            yoloBody->classeTagEnnemi = -1;

            yoloTag = std::make_unique<Yolo>(tagModelPath, kModelSize);
            yoloTag->seuil = kConfNametag;
            yoloTag->classePersonne = -1;
            yoloTag->classeTagAllie = 0;
            yoloTag->classeTagEnnemi = 1;
        } catch (const std::exception &e) {
            const QString err = QString("Erreur chargement ONNX: %1").arg(e.what());
            std::cerr << err.toStdString() << "\n";
            annonce(err);
            return;
        }

        titan::TitanTwoHid t2(titanIndex_);
        std::cerr << "[Init] OpenCV " << CV_VERSION
                  << " | YOLO=" << yoloBody->providerName() << "/" << yoloTag->providerName()
                  << " | HID backend=" << titan::TitanTwoHid::backendName()
                  << " | T2:" << (t2.isOpen() ? "OK" : "OFF") << "\n";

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
            const auto nowRetry = std::chrono::steady_clock::now();
            if (!t2.isOpen() && std::chrono::duration<double>(nowRetry - lastT2Retry).count() >= 2.0) {
                lastT2Retry = nowRetry;
                t2.reconnect();
            }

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
                            .arg(camIndex_)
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

            cv::Rect roiRect(0, 0, frameW, frameH);
            cv::Rect overlayZoneRect(0, 0, frameW, frameH);
            if (frameW >= kModelSize && frameH >= kModelSize) {
                overlayZoneRect = cv::Rect((frameW - kModelSize) / 2, (frameH - kModelSize) / 2, kModelSize, kModelSize);
            }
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

            // Sélection directe du tag ENEMY le plus proche du centre du curseur (dans la zone verte)
            const double cx0 = frameW * 0.5;
            const double cy0 = frameH * 0.5;

            bool found = false;
            double bestDist2 = 1e18;
            Cible bestCible{0.0, 0.0, false};
            std::vector<Cible> cibles;

            const double offsetYPx = tagOffsetYPx_.load();
            for (const auto &h : heldEnemyTags) {
                const auto ageMs = std::chrono::duration_cast<std::chrono::milliseconds>(tEnd - h.lastSeen).count();
                if (ageMs > kTrackHoldMs) continue;

                const double tx = h.rect.x + h.rect.width * 0.5;
                const double ty = h.rect.y + h.rect.height + offsetYPx;
                const double dx = tx - cx0;
                const double dy = ty - cy0;
                if (std::abs(dx) > kTrackRadiusPx || std::abs(dy) > kTrackRadiusPx) continue;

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
            auto axisToStick = [gainMult](double errPx) -> double {
                const double a = std::abs(errPx);
                if (a <= kAimDeadzonePx) return 0.0;
                const double norm = std::clamp((a - kAimDeadzonePx) / std::max(1.0, kGainScalePx - kAimDeadzonePx), 0.0, 1.0);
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
                hasPred = true;

                errDx = predX - cx0;
                errDy = predY - cy0;
                rx = axisToStick(errDx);
                ry = axisToStick(errDy);
            } else {
                hasPrevCible = false;
                vx = 0.0;
                vy = 0.0;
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
                "T2:%1(%2) TRK:%3(%4x Y:+%5px) | YOLO:%6 DISP:%7 | E:%8 A:%9 | d:%10,%11 | rx:%12 ry:%13%14")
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

    int camIndex_ = 0;
    int titanIndex_ = 0;
    int gpuIndex_ = -1;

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
    std::atomic<double> tagOffsetYPx_{kTagAimOffsetPx}; // Décalage sous le bas du tag en pixels (Flèche Gauche/Droite)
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
