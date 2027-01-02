#pragma once
#include <QElapsedTimer>
#include <QGuiApplication>
#include <QLabel>
#include <QPainter>
#include <QPixmap>
#include <QProgressBar>
#include <QScreen>
#include <QVBoxLayout>
#include <QWidget>

// Fenêtre d'attente affichée pendant le chargement des modèles IA.
class SplashScreen : public QWidget {
public:
    SplashScreen() : QWidget(nullptr, Qt::FramelessWindowHint) {
        setObjectName("splash");
        setWindowTitle("VectorAim");
        setFixedSize(840, 473); // même rapport 16:9 que splash.png
        setStyleSheet(
            "QLabel { color: #dfe6ee; background: transparent; font-size: 14px; }"
            "#aide { color: #7f93a3; font-size: 11px; }"
            "QProgressBar { background: #10232b; border: none; border-radius: 2px; }"
            "QProgressBar::chunk { background: #00f0ff; border-radius: 2px; }");

        etat_ = new QLabel("Démarrage...", this);
        etat_->setAlignment(Qt::AlignCenter);

        auto *barre = new QProgressBar(this);
        barre->setRange(0, 0); // durée inconnue : barre animée
        barre->setTextVisible(false);
        barre->setFixedHeight(4);

        aide_ = new QLabel(this);
        aide_->setObjectName("aide");
        aide_->setAlignment(Qt::AlignCenter);
        aide_->setWordWrap(true);

        auto *layout = new QVBoxLayout(this);
        layout->setContentsMargins(170, 0, 170, 28); // textes dans la zone vide sous le logo
        layout->setSpacing(10);
        layout->addStretch();
        layout->addWidget(etat_);
        layout->addWidget(barre);
        layout->addWidget(aide_);

        if (const QScreen *ecran = QGuiApplication::primaryScreen()) {
            move(ecran->availableGeometry().center() - rect().center());
        }
        chrono_.start();
    }

    void setEtat(const QString &texte, bool premiereCompilation) {
        if (!texte.isEmpty()) etat_->setText(texte);
        const qint64 secondes = chrono_.elapsed() / 1000;
        QString aide = QString("%1 s").arg(secondes);
        if (premiereCompilation) {
            aide += " - première installation, environ 3 minutes (une seule fois). Ne fermez pas l'application.";
        }
        aide_->setText(aide);
    }

protected:
    void paintEvent(QPaintEvent *) override {
        QPainter p(this);
        p.setRenderHint(QPainter::SmoothPixmapTransform);
        p.fillRect(rect(), QColor(3, 10, 16)); // fond de secours si l'image manque
        p.drawPixmap(rect(), fond_);
    }

private:
    QPixmap fond_{":/splash.png"}; // embarquée dans l'exe (voir CMakeLists.txt)
    QLabel *etat_ = nullptr;
    QLabel *aide_ = nullptr;
    QElapsedTimer chrono_;
};
