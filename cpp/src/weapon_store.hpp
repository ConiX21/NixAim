#pragma once
// Armes enregistrées : recoil/armes.json  { "VEL_46": { "recul_y": 22.3, "px_s": 96, ... } }

#include <QDate>
#include <QFile>
#include <QJsonDocument>
#include <QJsonObject>
#include <QSaveFile>
#include <QString>
#include <QStringList>
#include <cmath>

class WeaponStore {
public:
    struct Weapon {
        double recoil = 0.0; // % de stick
        double speed = 0.0;  // px/s mesurés (0 = valeur non mesurée)
        int mags = 0;        // chargeurs retenus
        QString date;        // dernière modification
        double recoilX = 0.0; // % de stick horizontal (- = vers la gauche)
        double speedX = 0.0;  // dérive mesurée (px/s, + = droite)
        bool rapid = false;   // tir rapide : le Titan Two répète la gâchette
    };

    explicit WeaponStore(QString path) : path_(std::move(path)) {}

    QStringList names() const { return read().keys(); }
    bool contains(const QString &name) const { return read().contains(name); }

    Weapon get(const QString &name) const {
        const QJsonObject o = read().value(name).toObject();
        return {o.value("recul_y").toDouble(), o.value("px_s").toDouble(), o.value("chargeurs").toInt(),
                o.value("date").toString(), o.value("recul_x").toDouble(), o.value("px_s_x").toDouble(),
                o.value("tir_rapide").toBool()};
    }

    bool put(const QString &name, Weapon w) {
        QJsonObject all = read();
        all.insert(name, QJsonObject{{"recul_y", std::round(w.recoil * 10.0) / 10.0},
                                     {"recul_x", std::round(w.recoilX * 10.0) / 10.0},
                                     {"px_s_x", std::round(w.speedX)},
                                     {"px_s", std::round(w.speed)},
                                     {"chargeurs", w.mags},
                                     {"tir_rapide", w.rapid},
                                     {"date", QDate::currentDate().toString("yyyy-MM-dd")}});
        return write(all);
    }

    bool remove(const QString &name) {
        QJsonObject all = read();
        all.remove(name);
        return write(all);
    }

private:
    QJsonObject read() const {
        QFile f(path_);
        if (!f.open(QIODevice::ReadOnly)) return {};
        return QJsonDocument::fromJson(f.readAll()).object();
    }

    // Écriture atomique : le fichier n'est remplacé que s'il a été écrit en entier
    bool write(const QJsonObject &all) const {
        QSaveFile f(path_);
        if (!f.open(QIODevice::WriteOnly)) return false;
        f.write(QJsonDocument(all).toJson());
        return f.commit();
    }

    QString path_;
};
