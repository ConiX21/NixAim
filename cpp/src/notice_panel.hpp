#pragma once
// Réglages "arme détectée" (section Affichage) : message à l'écran et zone de lecture du nom.

#include <QCheckBox>
#include <QColorDialog>
#include <QCoreApplication>
#include <QDir>
#include <QFontDatabase>
#include <QComboBox>
#include "ui_kit.hpp"
#include <QHBoxLayout>
#include <QLabel>
#include <QPushButton>
#include <QSettings>
#include <QSlider>
#include <QTimer>
#include <QVBoxLayout>
#include <functional>

struct NoticeConfig {
    bool enabled = true;
    int position = 1;          // 0=Haut-Gauche ... 5=Bas-Droite
    int opacity = 90;          // %
    QColor color = QColor(0, 255, 130);
    bool showZone = false;     // cadre de la zone lue, dessiné sur la vidéo
    QString font = "Segoe UI"; // police des messages sur la vidéo
    int reloadSize = 34;       // taille du texte RELOAD (px)
    int reloadY = 990;         // hauteur du RELOAD depuis le haut (px, repère 1080p)
    bool reloadHold = true;    // reste affiché tant que les balles sont sous le seuil (sinon 3 s)
    bool reloadBlink = false;  // clignotement
    int reloadBlinkMs = 400;   // durée allumé, puis éteint (ms)
    bool reload = true;        // message « RELOAD » quand le chargeur est presque vide
    int reloadPct = 25;        // seuil, en % du chargeur
    int zoneX = 1620, zoneY = 990, zoneW = 162; // repère 1920x1080, hauteur fixe 32
};

class NoticePanel : public QWidget {
public:
    using Changed = std::function<void(const NoticeConfig &)>;

    NoticePanel(const QString &iniPath, Changed changed, std::function<void()> preview,
                std::function<QString()> readName, QWidget *parent = nullptr)
        : QWidget(parent), iniPath_(iniPath), changed_(std::move(changed)) {
        load();
        auto *lay = new QVBoxLayout(this);
        lay->setContentsMargins(0, 0, 0, 0);
        lay->setSpacing(6);

        auto *enable = check("Afficher le message", cfg_.enabled, lay);
        connect(enable, &QCheckBox::toggled, this, [this](bool v) { cfg_.enabled = v; apply(); });

        auto *pos = new QComboBox(this);
        pos->setFocusPolicy(Qt::NoFocus);
        pos->addItems({"Haut-Gauche", "Haut-Centre", "Haut-Droite", "Bas-Gauche", "Bas-Centre", "Bas-Droite"});
        pos->setCurrentIndex(cfg_.position);
        lay->addWidget(pos);
        connect(pos, qOverload<int>(&QComboBox::currentIndexChanged), this, [this](int v) { cfg_.position = v; apply(); });

        slider("Opacité", " %", 10, 100, cfg_.opacity, lay);

        auto *fontLbl = new QLabel("Police du message", this);
        fontLbl->setObjectName("muted");
        lay->addWidget(fontLbl);
        auto *font = new QComboBox(this);
        font->setFocusPolicy(Qt::NoFocus);
        font->setSizeAdjustPolicy(QComboBox::AdjustToMinimumContentsLengthWithIcon);
        font->addItems(availableFonts());
        font->setCurrentIndex(std::max(0, font->findText(cfg_.font)));
        font->setToolTip("Police des messages. Pour en ajouter, déposez des fichiers .ttf ou .otf dans le "
                         "dossier « fonts » à côté de VectorAim.exe, puis relancez.");
        lay->addWidget(font);
        connect(font, &QComboBox::currentTextChanged, this, [this](const QString &v) { cfg_.font = v; apply(); });

        auto *reload = check("Message RELOAD", cfg_.reload, lay);
        reload->setToolTip("Affiché quand le chargeur est presque vide.");
        connect(reload, &QCheckBox::toggled, this, [this](bool v) { cfg_.reload = v; apply(); });
        slider("Seuil", " % du chargeur", 5, 80, cfg_.reloadPct, lay);
        slider("Taille du RELOAD", " px", 16, 96, cfg_.reloadSize, lay);
        slider("Hauteur du RELOAD", " px depuis le haut", 0, 1040, cfg_.reloadY, lay);
        auto *hold = check("Tant que sous le seuil", cfg_.reloadHold, lay);
        hold->setToolTip("Coché : affiché tant que les balles restent sous le seuil. Décoché : affiché 3 s.");
        connect(hold, &QCheckBox::toggled, this, [this](bool v) { cfg_.reloadHold = v; apply(); });
        auto *blink = check("Faire clignoter", cfg_.reloadBlink, lay);
        connect(blink, &QCheckBox::toggled, this, [this](bool v) { cfg_.reloadBlink = v; apply(); });
        slider("Rythme du clignotement", " ms", 100, 1000, cfg_.reloadBlinkMs, lay);

        auto *row = new QHBoxLayout();
        auto *color = button("Couleur...", row);
        auto *test = button("Tester le message", row);
        lay->addLayout(row);
        const auto paint = [this, color]() {
            color->setStyleSheet(QString("border-left: 14px solid %1;").arg(cfg_.color.name()));
        };
        paint();
        connect(color, &QPushButton::clicked, this, [this, paint]() {
            const QColor c = QColorDialog::getColor(cfg_.color, this, "Couleur du message");
            if (!c.isValid()) return;
            cfg_.color = c;
            paint();
            apply();
        });
        connect(test, &QPushButton::clicked, this, [preview = std::move(preview)]() { preview(); });

        // Bloc séparé : la zone de lecture se range avec les armes
        zoneBox_ = new QWidget(this);
        auto *zoneLay = new QVBoxLayout(zoneBox_);
        zoneLay->setContentsMargins(0, 0, 0, 0);
        zoneLay->setSpacing(6);
        auto *seen = new QLabel(zoneBox_);
        seen->setObjectName("muted");
        zoneLay->addWidget(seen);

        auto *show = check("Montrer la zone sur la vidéo", cfg_.showZone, zoneLay);
        auto *fineLay = ui::fold("Ajuster la zone", zoneLay);
        connect(show, &QCheckBox::toggled, this, [this](bool v) { cfg_.showZone = v; apply(); });

        auto *x = slider("Position horizontale", "", 0, 1900, cfg_.zoneX, fineLay);
        auto *y = slider("Position verticale", "", 0, 1048, cfg_.zoneY, fineLay);
        auto *w = slider("Largeur", "", 60, 600, cfg_.zoneW, fineLay);

        auto *reset = button("Zone par défaut", nullptr);
        fineLay->addWidget(reset);
        connect(reset, &QPushButton::clicked, this, [x, y, w]() {
            const NoticeConfig d;
            x->setValue(d.zoneX);
            y->setValue(d.zoneY);
            w->setValue(d.zoneW);
        });

        auto *timer = new QTimer(this);
        connect(timer, &QTimer::timeout, this, [seen, readName = std::move(readName)]() {
            if (!seen->isVisible()) return;
            const QString name = readName();
            seen->setText("Texte lu : " + (name.isEmpty() ? QString("(rien)") : name));
        });
        timer->start(600);

        changed_(cfg_);
    }

    const NoticeConfig &config() const { return cfg_; }
    QWidget *zoneBox() const { return zoneBox_; }

private:
    // Polices ajoutées par l'utilisateur (dossier « fonts »), puis polices Windows au style « jeu »
    static QStringList availableFonts() {
        QStringList out;
        const QDir dir(QCoreApplication::applicationDirPath() + "/fonts");
        for (const QString &file : dir.entryList({"*.ttf", "*.otf"}, QDir::Files)) {
            const int id = QFontDatabase::addApplicationFont(dir.filePath(file));
            if (id >= 0) out << QFontDatabase::applicationFontFamilies(id);
        }
        const QStringList installed = QFontDatabase::families();
        for (const char *name : {"Segoe UI", "Bahnschrift", "Impact", "Agency FB", "OCR A Extended", "Consolas",
                                 "Arial Black", "Stencil"}) {
            if (installed.contains(name)) out << name;
        }
        out.removeDuplicates();
        return out;
    }

    QCheckBox *check(const QString &text, bool value, QVBoxLayout *lay) {
        auto *c = new ToggleSwitch(text, this);
        c->setChecked(value);
        c->setFocusPolicy(Qt::NoFocus);
        lay->addWidget(c);
        return c;
    }

    QPushButton *button(const QString &text, QHBoxLayout *row) {
        auto *b = new QPushButton(text, this);
        b->setFocusPolicy(Qt::NoFocus);
        if (row) row->addWidget(b);
        return b;
    }

    QSlider *slider(const QString &name, const QString &unit, int min, int max, int &value, QVBoxLayout *lay) {
        auto *label = new QLabel(this);
        label->setObjectName("muted");
        auto *s = new QSlider(Qt::Horizontal, this);
        s->setRange(min, max);
        s->setValue(value);
        label->setText(QString("%1 : %2%3").arg(name).arg(s->value()).arg(unit));
        lay->addWidget(label);
        lay->addWidget(s);
        connect(s, &QSlider::valueChanged, this, [this, label, name, unit, &value](int v) {
            value = v;
            label->setText(QString("%1 : %2%3").arg(name).arg(v).arg(unit));
            apply();
        });
        return s;
    }

    void load() {
        QSettings s(iniPath_, QSettings::IniFormat);
        cfg_.enabled = s.value("notice/enabled", cfg_.enabled).toBool();
        cfg_.position = std::clamp(s.value("notice/position", cfg_.position).toInt(), 0, 5);
        cfg_.opacity = std::clamp(s.value("notice/opacity", cfg_.opacity).toInt(), 10, 100);
        const QColor c(s.value("notice/color", cfg_.color.name()).toString());
        if (c.isValid()) cfg_.color = c;
        cfg_.font = s.value("notice/font", cfg_.font).toString();
        cfg_.reload = s.value("notice/reload", cfg_.reload).toBool();
        cfg_.reloadHold = s.value("notice/reloadHold", cfg_.reloadHold).toBool();
        cfg_.reloadBlink = s.value("notice/reloadBlink", cfg_.reloadBlink).toBool();
        cfg_.reloadBlinkMs = std::clamp(s.value("notice/reloadBlinkMs", cfg_.reloadBlinkMs).toInt(), 100, 1000);
        cfg_.reloadSize = std::clamp(s.value("notice/reloadSize", cfg_.reloadSize).toInt(), 16, 96);
        cfg_.reloadY = std::clamp(s.value("notice/reloadY", cfg_.reloadY).toInt(), 0, 1040);
        cfg_.reloadPct = std::clamp(s.value("notice/reloadPct", cfg_.reloadPct).toInt(), 5, 80);
        cfg_.zoneX = s.value("ocr/x", cfg_.zoneX).toInt();
        cfg_.zoneY = s.value("ocr/y", cfg_.zoneY).toInt();
        cfg_.zoneW = s.value("ocr/w", cfg_.zoneW).toInt();
    }

    void apply() {
        QSettings s(iniPath_, QSettings::IniFormat);
        s.setValue("notice/enabled", cfg_.enabled);
        s.setValue("notice/position", cfg_.position);
        s.setValue("notice/opacity", cfg_.opacity);
        s.setValue("notice/color", cfg_.color.name());
        s.setValue("notice/font", cfg_.font);
        s.setValue("notice/reload", cfg_.reload);
        s.setValue("notice/reloadHold", cfg_.reloadHold);
        s.setValue("notice/reloadBlink", cfg_.reloadBlink);
        s.setValue("notice/reloadBlinkMs", cfg_.reloadBlinkMs);
        s.setValue("notice/reloadSize", cfg_.reloadSize);
        s.setValue("notice/reloadY", cfg_.reloadY);
        s.setValue("notice/reloadPct", cfg_.reloadPct);
        s.setValue("ocr/x", cfg_.zoneX);
        s.setValue("ocr/y", cfg_.zoneY);
        s.setValue("ocr/w", cfg_.zoneW);
        changed_(cfg_);
    }

    QString iniPath_;
    Changed changed_;
    NoticeConfig cfg_;
    QWidget *zoneBox_ = nullptr;
};
