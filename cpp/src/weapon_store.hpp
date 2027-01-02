#pragma once
// Armes enregistrées : recoil/armes.json  { "VEL_46": { "recul_y": 22.3, "px_s": 96, ... } }

#include <QDate>
#include <QDateTime>
#include <QFileInfo>
#include <QFile>
#include <QJsonDocument>
#include <QJsonObject>
#include <QSaveFile>
#include <QString>
#include <QStringList>
#include <cmath>

class WeaponStore {
public:
    // Réglages de visée propres à une arme (gain 0 = jamais réglés : les réglages généraux s'appliquent)
    struct Aim {
        double gain = 0.0;     // vitesse du tracking
        bool autoFire = false;
        int radius = 25;       // marge de tir (px)
        int burst = 350;       // durée minimale de la rafale (ms)
    };

    struct Weapon {
        double recoil = 0.0; // % de stick
        double speed = 0.0;  // px/s mesurés (0 = valeur non mesurée)
        int mags = 0;        // chargeurs retenus
        QString date;        // dernière modification
        double recoilX = 0.0; // % de stick horizontal (- = vers la gauche)
        double speedX = 0.0;  // dérive mesurée (px/s, + = droite)
        bool rapid = false;   // tir rapide : le Titan Two répète la gâchette
        QString type;         // "" = arme automatique, "pistolet" ou "sniper" (sans recul)
        Aim aim;
    };

    explicit WeaponStore(QString path) : path_(std::move(path)) {}

    QStringList names() const { return read().keys(); }
    bool contains(const QString &name) const { return read().contains(name); }

    Weapon get(const QString &name) const {
        const QJsonObject o = read().value(name).toObject();
        return {o.value("recul_y").toDouble(), o.value("px_s").toDouble(), o.value("chargeurs").toInt(),
                o.value("date").toString(), o.value("recul_x").toDouble(), o.value("px_s_x").toDouble(),
                o.value("tir_rapide").toBool(), o.value("type").toString(),
                {o.value("vitesse").toDouble(), o.value("tir_auto").toBool(false),
                 std::clamp(o.value("marge_tir").toInt(25), 5, 80),
                 std::clamp(o.value("rafale_ms").toInt(350), 0, 1500)}};
    }

    bool put(const QString &name, Weapon w) {
        QJsonObject all = read();
        QJsonObject o = all.value(name).toObject(); // les réglages de visée non fournis sont conservés
        o.insert("recul_y", std::round(w.recoil * 10.0) / 10.0);
        o.insert("recul_x", std::round(w.recoilX * 10.0) / 10.0);
        o.insert("px_s_x", std::round(w.speedX));
        o.insert("px_s", std::round(w.speed));
        o.insert("chargeurs", w.mags);
        o.insert("tir_rapide", w.rapid);
        o.insert("type", w.type);
        o.insert("date", QDate::currentDate().toString("yyyy-MM-dd"));
        if (w.aim.gain > 0.0) {
            o.insert("vitesse", std::round(w.aim.gain * 100.0) / 100.0);
        }
        o.insert("tir_auto", w.aim.autoFire);
        o.insert("marge_tir", std::clamp(w.aim.radius, 5, 80));
        o.insert("rafale_ms", std::clamp(w.aim.burst, 0, 1500));
        all.insert(name, o);
        return write(all);
    }

    bool remove(const QString &name) {
        QJsonObject all = read();
        all.remove(name);
        return write(all);
    }

private:
    // Le fichier n'est relu que s'il a changé (date et taille) : les noms sont consultés en continu
    QJsonObject read() const {
        const QFileInfo info(path_);
        const QDateTime stamp = info.exists() ? info.lastModified() : QDateTime();
        const qint64 size = info.exists() ? info.size() : -1;
        if (size != cacheSize_ || stamp != cacheStamp_) {
            QFile f(path_);
            if (!f.open(QIODevice::ReadOnly)) return {};
            cache_ = QJsonDocument::fromJson(f.readAll()).object();
            cacheStamp_ = stamp;
            cacheSize_ = size;
        }
        return cache_;
    }

    // Écriture atomique : le fichier n'est remplacé que s'il a été écrit en entier
    bool write(const QJsonObject &all) const {
        QSaveFile f(path_);
        if (!f.open(QIODevice::WriteOnly)) return false;
        f.write(QJsonDocument(all).toJson());
        cacheSize_ = -2; // relire après écriture
        return f.commit();
    }

    QString path_;
    mutable QJsonObject cache_;
    mutable QDateTime cacheStamp_;
    mutable qint64 cacheSize_ = -2;
};
