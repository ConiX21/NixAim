#pragma once
// Réglages du GPS mini-carte (onglet Affichage) : cadre analysé, chemin, flèches 3D.

#include "gps.hpp"
#include "ui_kit.hpp"

#include <QCheckBox>
#include <QColorDialog>
#include <QHBoxLayout>
#include <QLabel>
#include <QPushButton>
#include <QSettings>
#include <QSlider>
#include <QVBoxLayout>
#include <functional>

struct GpsConfig {
    bool actif = false;
    bool trace = true;    // chemin dessiné sur la mini-carte
    bool fleches = true;  // flèches 3D
    bool cadre = false;   // cadre analysé montré sur la vidéo (aide au réglage, non enregistré)
    int x = gps::kZoneX, y = gps::kZoneY, taille = gps::kZoneTaille; // repère 1920 x 1080
    int echelle = 100;    // taille des flèches, en %
    QColor couleur = QColor(0, 255, 130);
    QColor branche = QColor(170, 178, 190); // rues à ne pas prendre
    int posX = 0;         // écart au centre de l'écran (repère 1920)
    int posY = 150;       // depuis le haut (repère 1080)
};

class GpsPanel : public QWidget {
public:
    using Changed = std::function<void(const GpsConfig &)>;

    GpsPanel(const QString &iniPath, Changed changed, std::function<void()> tester, QWidget *parent = nullptr)
        : QWidget(parent), iniPath_(iniPath), changed_(std::move(changed)) {
        load();
        auto *lay = new QVBoxLayout(this);
        lay->setContentsMargins(0, 0, 0, 0);
        lay->setSpacing(6);

        switch_ = new ToggleSwitch("", this);
        switch_->setChecked(cfg_.actif);
        switch_->setFocusPolicy(Qt::NoFocus);
        connect(switch_, &QCheckBox::toggled, this, [this](bool v) { cfg_.actif = v; apply(); });

        auto *aide = new QLabel("Chemin vers l'ennemi (losange jaune) placé devant vous. "
                                "Les marques collées au bord sont ignorées.", this);
        aide->setObjectName("muted");
        aide->setWordWrap(true);
        lay->addWidget(aide);
        etat_ = new QLabel(this);
        etat_->setWordWrap(true);
        lay->addWidget(etat_);
        check("Chemin sur la mini-carte", cfg_.trace, lay);
        check("Flèches 3D", cfg_.fleches, lay);

        auto *cadreLay = ui::fold("Cadre d'analyse de la mini-carte", lay);
        auto *cadreAide = new QLabel("Ajustez jusqu'à ce que le cadre entoure la mini-carte et que le rond "
                                     "tombe sur votre picto.", this);
        cadreAide->setObjectName("muted");
        cadreAide->setWordWrap(true);
        cadreLay->addWidget(cadreAide);
        check("Montrer le cadre sur la vidéo", cfg_.cadre, cadreLay);
        auto *x = slider("Position horizontale", " px", 0, 1700, cfg_.x, cadreLay);
        auto *y = slider("Position verticale", " px", 0, 860, cfg_.y, cadreLay);
        auto *t = slider("Taille", " px", 100, 500, cfg_.taille, cadreLay);
        auto *reset = button("Cadre par défaut");
        cadreLay->addWidget(reset);
        connect(reset, &QPushButton::clicked, this, [x, y, t]() {
            x->setValue(gps::kZoneX);
            y->setValue(gps::kZoneY);
            t->setValue(gps::kZoneTaille);
        });

        auto *flecheLay = ui::fold("Apparence des flèches", lay);
        slider("Taille", " %", 40, 200, cfg_.echelle, flecheLay);
        slider("Position horizontale", " px depuis le centre", -800, 800, cfg_.posX, flecheLay);
        slider("Position verticale", " px depuis le haut", 0, 800, cfg_.posY, flecheLay);
        couleur("Couleur du chemin", cfg_.couleur, flecheLay);
        couleur("Couleur des rues à éviter", cfg_.branche, flecheLay);
        auto *essai = button("Tester (3 s)");
        flecheLay->addWidget(essai);
        connect(essai, &QPushButton::clicked, this, [tester = std::move(tester)]() { tester(); });

        changed_(cfg_);
    }

    QWidget *titleSwitch() const { return switch_; }
    void montrerEtat(const QString &texte) { etat_->setText(texte); }
    const GpsConfig &config() const { return cfg_; }

private:
    QPushButton *button(const QString &text) {
        auto *b = new QPushButton(text, this);
        b->setFocusPolicy(Qt::NoFocus);
        return b;
    }

    void check(const QString &text, bool &value, QVBoxLayout *lay) {
        auto *c = new ToggleSwitch(text, this);
        c->setChecked(value);
        c->setFocusPolicy(Qt::NoFocus);
        lay->addWidget(c);
        connect(c, &QCheckBox::toggled, this, [this, &value](bool v) { value = v; apply(); });
    }

    QSlider *slider(const QString &name, const QString &unit, int min, int max, int &value, QVBoxLayout *lay) {
        auto *label = new QLabel(QString("%1 : %2%3").arg(name).arg(value).arg(unit), this);
        label->setObjectName("muted");
        auto *s = new QSlider(Qt::Horizontal, this);
        s->setRange(min, max);
        s->setValue(value);
        s->setFocusPolicy(Qt::NoFocus);
        lay->addWidget(label);
        lay->addWidget(s);
        connect(s, &QSlider::valueChanged, this, [this, label, name, unit, &value](int v) {
            value = v;
            label->setText(QString("%1 : %2%3").arg(name).arg(v).arg(unit));
            apply();
        });
        return s;
    }

    void couleur(const QString &titre, QColor &value, QVBoxLayout *lay) {
        auto *b = button(titre + "...");
        lay->addWidget(b);
        const auto peindre = [b, &value]() {
            b->setStyleSheet(QString("border-left: 14px solid %1;").arg(value.name()));
        };
        peindre();
        connect(b, &QPushButton::clicked, this, [this, titre, &value, peindre]() {
            const QColor c = QColorDialog::getColor(value, this, titre);
            if (!c.isValid()) return;
            value = c;
            peindre();
            apply();
        });
    }

    void load() {
        QSettings s(iniPath_, QSettings::IniFormat);
        const auto entier = [&s](const char *cle, int defaut, int min, int max) {
            return std::clamp(s.value(cle, defaut).toInt(), min, max);
        };
        cfg_.actif = s.value("gps/actif", cfg_.actif).toBool();
        cfg_.trace = s.value("gps/trace", cfg_.trace).toBool();
        cfg_.fleches = s.value("gps/fleches", cfg_.fleches).toBool();
        cfg_.x = entier("gps/x", cfg_.x, 0, 1700);
        cfg_.y = entier("gps/y", cfg_.y, 0, 860);
        cfg_.taille = entier("gps/taille", cfg_.taille, 100, 500);
        cfg_.echelle = entier("gps/echelle", cfg_.echelle, 40, 200);
        cfg_.posX = entier("gps/posX", cfg_.posX, -800, 800);
        cfg_.posY = entier("gps/hauteur", cfg_.posY, 0, 800);
        const QColor c(s.value("gps/couleur", cfg_.couleur.name()).toString());
        if (c.isValid()) cfg_.couleur = c;
        const QColor b(s.value("gps/branche", cfg_.branche.name()).toString());
        if (b.isValid()) cfg_.branche = b;
    }

    void apply() {
        QSettings s(iniPath_, QSettings::IniFormat);
        s.setValue("gps/actif", cfg_.actif);
        s.setValue("gps/trace", cfg_.trace);
        s.setValue("gps/fleches", cfg_.fleches);
        s.setValue("gps/x", cfg_.x);
        s.setValue("gps/y", cfg_.y);
        s.setValue("gps/taille", cfg_.taille);
        s.setValue("gps/echelle", cfg_.echelle);
        s.setValue("gps/posX", cfg_.posX);
        s.setValue("gps/hauteur", cfg_.posY);
        s.setValue("gps/couleur", cfg_.couleur.name());
        s.setValue("gps/branche", cfg_.branche.name());
        changed_(cfg_);
    }

    QString iniPath_;
    Changed changed_;
    GpsConfig cfg_;
    QCheckBox *switch_ = nullptr;
    QLabel *etat_ = nullptr;
};
