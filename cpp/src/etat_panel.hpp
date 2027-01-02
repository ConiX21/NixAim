#pragma once
// Onglet « État » : toutes les options et leur état, avec le pictogramme de celles qui en ont un
// (la liste sert aussi de légende aux témoins affichés sur la vidéo).

#include "temoins.hpp"
#include "ui_kit.hpp"

#include <QHBoxLayout>
#include <QLabel>
#include <QPixmap>
#include <QTimer>
#include <functional>
#include <vector>

namespace etat {

struct Ligne {
    int picto;                       // temoins::Fonction, ou -1 sans pictogramme
    QString nom;
    std::function<QString()> valeur; // vide = désactivée
};

class Carte : public QObject {
public:
    Carte(const QString &titre, QVBoxLayout *onglet, std::vector<Ligne> lignes,
          std::function<QColor()> couleur, QObject *parent)
        : QObject(parent), lignes_(std::move(lignes)), couleur_(std::move(couleur)) {
        auto *lay = ui::card(titre, onglet);
        QWidget *fond = onglet->parentWidget();
        for (const auto &l : lignes_) {
            auto *row = new QHBoxLayout();
            auto *icone = new QLabel(fond);
            icone->setFixedWidth(36);
            auto *nom = new QLabel(l.nom, fond);
            auto *valeur = new QLabel(fond);
            row->addWidget(icone);
            row->addWidget(nom, 1);
            row->addWidget(valeur);
            lay->addLayout(row);
            vues_.push_back({icone, nom, valeur, QString("?")});
        }
        auto *timer = new QTimer(this);
        connect(timer, &QTimer::timeout, this, [this]() { relire(); });
        timer->start(300);
        relire();
    }

private:
    void relire() {
        for (size_t i = 0; i < lignes_.size(); ++i) {
            const QString v = lignes_[i].valeur();
            Vue &vue = vues_[i];
            if (v == vue.dernier) continue;
            vue.dernier = v;
            const bool on = !v.isEmpty();
            const int f = lignes_[i].picto;
            if (f >= 0) {
                vue.icone->setPixmap(QPixmap::fromImage(
                    temoins::bande(1 << f, on ? 1 << f : 0, v.startsWith("Dropshot"), couleur_())));
            }
            vue.nom->setStyleSheet(on ? "" : "color: #6b7280;");
            vue.valeur->setText(on ? v : QString("non"));
            vue.valeur->setStyleSheet(on ? "color: #4ade80; font-weight: bold;" : "color: #6b7280;");
        }
    }

    struct Vue {
        QLabel *icone, *nom, *valeur;
        QString dernier;
    };
    std::vector<Ligne> lignes_;
    std::function<QColor()> couleur_;
    std::vector<Vue> vues_;
};

} // namespace etat
