#pragma once
// « Meilleurs réglages » : copie de VectorAim.ini et recoil/armes.json dans le dossier favoris/, à côté de l'exe.

#include <QDateTime>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QJsonDocument>
#include <QJsonObject>
#include <QSaveFile>
#include <QSettings>
#include <QString>

namespace favorites {

// Vrai quand il faut charger les favoris après la fermeture de la fenêtre, puis relancer l'application
inline bool &loadRequested() {
    static bool requested = false;
    return requested;
}

inline QString iniFile(const QString &appDir) { return appDir + "/favoris/VectorAim.ini"; }

inline bool exists(const QString &appDir) { return QFile::exists(iniFile(appDir)); }

inline QString savedAt(const QString &appDir) {
    return exists(appDir) ? QFileInfo(iniFile(appDir)).lastModified().toString("dd/MM/yyyy 'à' HH:mm") : QString();
}

namespace detail {

inline bool replaceFile(const QString &from, const QString &to) {
    QFile in(from);
    if (!in.open(QIODevice::ReadOnly)) return false;
    QSaveFile out(to); // l'ancien fichier reste intact si l'écriture échoue
    if (!out.open(QIODevice::WriteOnly)) return false;
    out.write(in.readAll());
    return out.commit();
}

inline QJsonObject readJson(const QString &path) {
    QFile f(path);
    return f.open(QIODevice::ReadOnly) ? QJsonDocument::fromJson(f.readAll()).object() : QJsonObject();
}

// Copie les réglages et les armes actuels dans un sous-dossier, en gardant la date de la copie
inline bool copyCurrent(const QString &appDir, const QString &target) {
    if (!QDir().mkpath(target + "/recoil")) return false;
    const QString weapons = appDir + "/recoil/armes.json";
    if (QFile::exists(weapons) && !replaceFile(weapons, target + "/recoil/armes.json")) return false;
    return replaceFile(appDir + "/VectorAim.ini", target + "/VectorAim.ini");
}

} // namespace detail

// La sauvegarde précédente est gardée dans favoris/precedent/
inline bool save(const QString &appDir) {
    const QString dir = appDir + "/favoris";
    if (exists(appDir) && QDir().mkpath(dir + "/precedent/recoil")) {
        detail::replaceFile(iniFile(appDir), dir + "/precedent/VectorAim.ini");
        detail::replaceFile(dir + "/recoil/armes.json", dir + "/precedent/recoil/armes.json");
    }
    return detail::copyCurrent(appDir, dir);
}

// À appeler fenêtre fermée (sinon la sauvegarde de sortie écraserait le résultat).
// Les réglages remplacés sont gardés dans favoris/avant_chargement/.
inline bool apply(const QString &appDir) {
    if (!exists(appDir)) return false;
    detail::copyCurrent(appDir, appDir + "/favoris/avant_chargement");
    {
        const QSettings saved(iniFile(appDir), QSettings::IniFormat);
        QSettings current(appDir + "/VectorAim.ini", QSettings::IniFormat);
        for (const QString &key : saved.allKeys()) {
            if (!key.startsWith("chargeurs/")) current.setValue(key, saved.value(key)); // tailles apprises : gardées
        }
        current.sync();
        if (current.status() != QSettings::NoError) return false;
    }
    // Les armes sauvegardées retrouvent leurs réglages ; celles ajoutées depuis sont conservées
    const QJsonObject saved = detail::readJson(appDir + "/favoris/recoil/armes.json");
    if (saved.isEmpty()) return true;
    const QString path = appDir + "/recoil/armes.json";
    QJsonObject all = detail::readJson(path);
    for (auto it = saved.begin(); it != saved.end(); ++it) all.insert(it.key(), it.value());
    QDir().mkpath(appDir + "/recoil");
    QSaveFile out(path);
    if (!out.open(QIODevice::WriteOnly)) return false;
    out.write(QJsonDocument(all).toJson());
    return out.commit();
}

} // namespace favorites
