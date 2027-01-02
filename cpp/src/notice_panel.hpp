#pragma once
// Réglages "arme détectée" (section Affichage) : message à l'écran et zone de lecture du nom.

#include <QCheckBox>
#include <QColorDialog>
#include <QCoreApplication>
#include <QDir>
#include <QFontDatabase>
#include <QComboBox>
#include "ui_kit.hpp"
#include "sound_alert.hpp"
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
    bool autoReload = false;   // déclenche automatiquement le rechargement via le Titan Two au seuil
    bool reloadSound = false;  // signal sonore quand le seuil est atteint
    int soundKind = 1;         // 0=bip, 1=double bip, 2=alarme
    int soundVolume = 50;      // %
    int reloadPct = 25;        // seuil, en % du chargeur
    int zoneX = 1620, zoneY = 990, zoneW = 162; // repère 1920x1080, hauteur fixe 32
    bool range = false; // mode Stand de tir : la zone ci-dessus est alors celle du stand
};

class NoticePanel : public QWidget {
public:
    using Changed = std::function<void(const NoticeConfig &)>;

    NoticePanel(const QString &iniPath, Changed changed, std::function<void()> preview,
                std::function<QString()> readName, std::function<int()> readAmmo, std::function<void()> forgetMags,
                QWidget *parent = nullptr)
        : QWidget(parent), iniPath_(iniPath), changed_(std::move(changed)) {
        load();
        auto *lay = new QVBoxLayout(this);
        lay->setContentsMargins(0, 0, 0, 0);
        lay->setSpacing(6);

        // « Style des messages » : commun au message d'arme, aux consignes et au RELOAD
        auto *fontLbl = new QLabel("Police", this);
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
        slider("Opacité", " %", 10, 100, cfg_.opacity, lay);
        auto *row = new QHBoxLayout();
        auto *color = button("Couleur...", row);
        auto *test = button("Tester", row);
        lay->addLayout(row);
        const auto paint = [this, color]() {
            color->setStyleSheet(QString("border-left: 14px solid %1;").arg(cfg_.color.name()));
        };
        paint();
        connect(color, &QPushButton::clicked, this, [this, paint]() {
            const QColor c = QColorDialog::getColor(cfg_.color, this, "Couleur des messages");
            if (!c.isValid()) return;
            cfg_.color = c;
            paint();
            apply();
        });
        connect(test, &QPushButton::clicked, this, [preview = std::move(preview)]() { preview(); });

        // « Message d'arme » : interrupteur dans le titre de la carte, position dessous
        messageBox_ = new QWidget(this);
        auto *messageLay = box(messageBox_);
        auto *pos = new QComboBox(messageBox_);
        pos->setFocusPolicy(Qt::NoFocus);
        pos->addItems({"Haut-Gauche", "Haut-Centre", "Haut-Droite", "Bas-Gauche", "Bas-Centre", "Bas-Droite"});
        pos->setCurrentIndex(cfg_.position);
        messageLay->addWidget(pos);
        connect(pos, qOverload<int>(&QComboBox::currentIndexChanged), this, [this](int v) { cfg_.position = v; apply(); });
        messageSwitch_ = titleSwitch(cfg_.enabled);
        connect(messageSwitch_, &QCheckBox::toggled, this, [this](bool v) {
            cfg_.enabled = v;
            refreshVisibility();
            apply();
        });

        // « RELOAD »
        reloadBox_ = new QWidget(this);
        auto *reloadLay = box(reloadBox_);
        auto *reloadHint = new QLabel("Seuil et rechargement automatique : onglet Armes.", reloadBox_);
        reloadHint->setObjectName("muted");
        reloadHint->setWordWrap(true);
        reloadLay->addWidget(reloadHint);

        // « Rechargement » : se range avec les armes, mais dépend de l'interrupteur de l'alerte RELOAD
        autoReloadBox_ = new QWidget(this);
        auto *autoLay = box(autoReloadBox_);
        autoReloadOffHint_ = new QLabel("Activez l'alerte RELOAD (onglet Affichage) pour utiliser ces réglages.", autoReloadBox_);
        autoReloadOffHint_->setObjectName("muted");
        autoReloadOffHint_->setWordWrap(true);
        autoLay->addWidget(autoReloadOffHint_);
        autoReloadControls_ = new QWidget(autoReloadBox_);
        auto *controlsLay = box(autoReloadControls_);
        autoLay->addWidget(autoReloadControls_);
        slider("Seuil", " % du chargeur", 5, 80, cfg_.reloadPct, controlsLay);
        auto *autoRel = check("Auto reload (Titan Two)", cfg_.autoReload, controlsLay);
        autoRel->setToolTip("Envoie automatiquement un appui court sur Recharger (Carré / X) au script GPC dès que le seuil est atteint.");
        connect(autoRel, &QCheckBox::toggled, this, [this](bool v) { cfg_.autoReload = v; apply(); });
        slider("Taille", " px", 16, 96, cfg_.reloadSize, reloadLay);
        slider("Hauteur", " px depuis le haut", 0, 1040, cfg_.reloadY, reloadLay);
        auto *hold = check("Tant que sous le seuil", cfg_.reloadHold, reloadLay);
        hold->setToolTip("Coché : affiché tant que les balles restent sous le seuil. Décoché : affiché 3 s.");
        connect(hold, &QCheckBox::toggled, this, [this](bool v) { cfg_.reloadHold = v; apply(); });
        auto *blink = check("Faire clignoter", cfg_.reloadBlink, reloadLay);
        rhythmBox_ = new QWidget(reloadBox_);
        slider("Rythme", " ms", 100, 1000, cfg_.reloadBlinkMs, box(rhythmBox_));
        reloadLay->addWidget(rhythmBox_);
        connect(blink, &QCheckBox::toggled, this, [this](bool v) {
            cfg_.reloadBlink = v;
            refreshVisibility();
            apply();
        });
        auto *bell = check("Signal sonore", cfg_.reloadSound, reloadLay);
        bell->setToolTip("Un son quand le seuil est atteint, sur la sortie audio du PC.");
        soundBox_ = new QWidget(reloadBox_);
        auto *soundLay = box(soundBox_);
        auto *kind = new QComboBox(soundBox_);
        kind->setFocusPolicy(Qt::NoFocus);
        kind->addItems({"Bip", "Double bip", "Alarme"});
        kind->setCurrentIndex(cfg_.soundKind);
        soundLay->addWidget(kind);
        slider("Volume", " %", 5, 100, cfg_.soundVolume, soundLay);
        auto *listen = button("Écouter", nullptr);
        soundLay->addWidget(listen);
        reloadLay->addWidget(soundBox_);
        connect(listen, &QPushButton::clicked, this, [this]() { sound::play(cfg_.soundKind, cfg_.soundVolume); });
        connect(kind, qOverload<int>(&QComboBox::currentIndexChanged), this, [this](int v) {
            cfg_.soundKind = v;
            apply();
            sound::play(cfg_.soundKind, cfg_.soundVolume);
        });
        connect(bell, &QCheckBox::toggled, this, [this](bool v) {
            cfg_.reloadSound = v;
            refreshVisibility();
            apply();
        });
        auto *forget = button("Oublier les tailles de chargeur", nullptr);
        forget->setToolTip("À utiliser si le RELOAD se déclenche au mauvais moment.");
        connect(forget, &QPushButton::clicked, this, [forgetMags = std::move(forgetMags)]() { forgetMags(); });
        reloadSwitch_ = titleSwitch(cfg_.reload);
        connect(reloadSwitch_, &QCheckBox::toggled, this, [this](bool v) {
            cfg_.reload = v;
            refreshVisibility();
            apply();
        });

        // Bloc séparé : la zone de lecture se range avec les armes
        zoneBox_ = new QWidget(this);
        auto *zoneLay = new QVBoxLayout(zoneBox_);
        zoneLay->setContentsMargins(0, 0, 0, 0);
        zoneLay->setSpacing(6);
        auto *seen = new QLabel(zoneBox_);
        seen->setObjectName("muted");
        seen->setWordWrap(true);
        zoneLay->addWidget(seen);

        auto *range = check("Mode Stand de tir", cfg_.range, zoneLay);
        range->setToolTip("Le stand de tir et le jeu normal gardent chacun leur zone de lecture.");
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

        connect(range, &QCheckBox::toggled, this, [this, x, y, w](bool on) {
            // Lire la zone de l'autre mode avant de toucher aux curseurs : chaque changement est enregistré
            const Zone target = on ? rangeZone_ : normalZone_;
            cfg_.range = on;
            cfg_.zoneX = target.x;
            cfg_.zoneY = target.y;
            cfg_.zoneW = target.w;
            x->setValue(target.x);
            y->setValue(target.y);
            w->setValue(target.w);
            apply();
        });

        zoneLay->addWidget(forget);

        auto *timer = new QTimer(this);
        connect(timer, &QTimer::timeout, this,
                [seen, readName = std::move(readName), readAmmo = std::move(readAmmo)]() {
            if (!seen->isVisible()) return;
            const QString name = readName();
            const int ammo = readAmmo();
            seen->setText("Nom lu : " + (name.isEmpty() ? QString("(rien)") : name) + "\nMunitions lues : " +
                          (ammo < 0 ? QString("(rien)") : QString::number(ammo)));
        });
        timer->start(600);

        changed_(cfg_);
    }

    const NoticeConfig &config() const { return cfg_; }
    QWidget *zoneBox() const { return zoneBox_; }
    QWidget *messageBox() const { return messageBox_; }
    QWidget *messageSwitch() const { return messageSwitch_; }
    QWidget *reloadBox() const { return reloadBox_; }
    QWidget *autoReloadBox() const { return autoReloadBox_; }
    QWidget *reloadSwitch() const { return reloadSwitch_; }

    // Les réglages d'une fonction désactivée sont masqués ; à appeler une fois les blocs placés dans leurs cartes
    void refreshVisibility() {
        messageBox_->setVisible(cfg_.enabled);
        reloadBox_->setVisible(cfg_.reload);
        autoReloadControls_->setEnabled(cfg_.reload);
        autoReloadOffHint_->setVisible(!cfg_.reload);
        rhythmBox_->setVisible(cfg_.reloadBlink);
        soundBox_->setVisible(cfg_.reloadSound);
    }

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

    static QVBoxLayout *box(QWidget *widget) {
        auto *l = new QVBoxLayout(widget);
        l->setContentsMargins(0, 0, 0, 0);
        l->setSpacing(6);
        return l;
    }

    QCheckBox *titleSwitch(bool value) {
        auto *c = new ToggleSwitch("", this);
        c->setChecked(value);
        c->setFocusPolicy(Qt::NoFocus);
        return c;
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
        cfg_.autoReload = s.value("notice/autoReload", cfg_.autoReload).toBool();
        cfg_.reloadHold = s.value("notice/reloadHold", cfg_.reloadHold).toBool();
        cfg_.reloadBlink = s.value("notice/reloadBlink", cfg_.reloadBlink).toBool();
        cfg_.reloadBlinkMs = std::clamp(s.value("notice/reloadBlinkMs", cfg_.reloadBlinkMs).toInt(), 100, 1000);
        cfg_.reloadSize = std::clamp(s.value("notice/reloadSize", cfg_.reloadSize).toInt(), 16, 96);
        cfg_.reloadY = std::clamp(s.value("notice/reloadY", cfg_.reloadY).toInt(), 0, 1040);
        cfg_.reloadSound = s.value("notice/reloadSound", cfg_.reloadSound).toBool();
        cfg_.soundKind = std::clamp(s.value("notice/soundKind", cfg_.soundKind).toInt(), 0, 2);
        cfg_.soundVolume = std::clamp(s.value("notice/soundVolume", cfg_.soundVolume).toInt(), 5, 100);
        cfg_.reloadPct = std::clamp(s.value("notice/reloadPct", cfg_.reloadPct).toInt(), 5, 80);
        normalZone_ = {s.value("ocr/x", cfg_.zoneX).toInt(), s.value("ocr/y", cfg_.zoneY).toInt(),
                       s.value("ocr/w", cfg_.zoneW).toInt()};
        // Au premier usage, le stand part de la zone du jeu normal
        rangeZone_ = {s.value("ocr/standX", normalZone_.x).toInt(), s.value("ocr/standY", normalZone_.y).toInt(),
                      s.value("ocr/standW", normalZone_.w).toInt()};
        cfg_.range = s.value("ocr/stand", cfg_.range).toBool();
        const Zone &active = cfg_.range ? rangeZone_ : normalZone_;
        cfg_.zoneX = active.x;
        cfg_.zoneY = active.y;
        cfg_.zoneW = active.w;
    }

    void apply() {
        QSettings s(iniPath_, QSettings::IniFormat);
        s.setValue("notice/enabled", cfg_.enabled);
        s.setValue("notice/position", cfg_.position);
        s.setValue("notice/opacity", cfg_.opacity);
        s.setValue("notice/color", cfg_.color.name());
        s.setValue("notice/font", cfg_.font);
        s.setValue("notice/reload", cfg_.reload);
        s.setValue("notice/autoReload", cfg_.autoReload);
        s.setValue("notice/reloadHold", cfg_.reloadHold);
        s.setValue("notice/reloadBlink", cfg_.reloadBlink);
        s.setValue("notice/reloadBlinkMs", cfg_.reloadBlinkMs);
        s.setValue("notice/reloadSize", cfg_.reloadSize);
        s.setValue("notice/reloadY", cfg_.reloadY);
        s.setValue("notice/reloadPct", cfg_.reloadPct);
        s.setValue("notice/reloadSound", cfg_.reloadSound);
        s.setValue("notice/soundKind", cfg_.soundKind);
        s.setValue("notice/soundVolume", cfg_.soundVolume);
        (cfg_.range ? rangeZone_ : normalZone_) = {cfg_.zoneX, cfg_.zoneY, cfg_.zoneW};
        s.setValue("ocr/stand", cfg_.range);
        s.setValue("ocr/x", normalZone_.x);
        s.setValue("ocr/y", normalZone_.y);
        s.setValue("ocr/w", normalZone_.w);
        s.setValue("ocr/standX", rangeZone_.x);
        s.setValue("ocr/standY", rangeZone_.y);
        s.setValue("ocr/standW", rangeZone_.w);
        changed_(cfg_);
    }

    struct Zone {
        int x, y, w;
    };
    Zone normalZone_{1620, 990, 162}, rangeZone_{1620, 990, 162};
    QString iniPath_;
    Changed changed_;
    NoticeConfig cfg_;
    QWidget *zoneBox_ = nullptr, *messageBox_ = nullptr, *reloadBox_ = nullptr, *rhythmBox_ = nullptr, *soundBox_ = nullptr;
    QCheckBox *messageSwitch_ = nullptr, *reloadSwitch_ = nullptr;
    QWidget *autoReloadBox_ = nullptr, *autoReloadControls_ = nullptr;
    QLabel *autoReloadOffHint_ = nullptr;
};
