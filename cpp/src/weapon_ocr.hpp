#pragma once
// Lecture du nom de l'arme dans le HUD (bas droite) avec Tesseract.

#include <chrono>
#include <filesystem>
#include <memory>
#include <mutex>
#include <opencv2/core.hpp>
#include <string>

namespace tesseract {
class TessBaseAPI;
}

class WeaponOcr {
public:
    WeaponOcr();
    ~WeaponOcr();

    // Thread de traitement : garde une copie de la zone du nom (image native grise ou BGR).
    // `couleur` : plan UV d'une image NV12, dont `frame` est alors le plan Y.
    void offer(const cv::Mat &frame, const cv::Mat &couleur = {});

    // Zone lue, en repère 1920x1080 (hauteur fixe 32).
    void setZone(int x, int y, int w);

    // Thread UI : lit la dernière zone reçue. Vide si rien de récent ou de lisible.
    std::string read(const std::filesystem::path &tessdata);

    // Même thread que read() : munitions du chargeur (compteur au-dessus du nom), -1 si illisible.
    int readAmmo(const std::filesystem::path &tessdata);

    // Après readAmmo : 1 si le jeu affiche le compteur en rouge (chargeur bas), 0 s'il est blanc, -1 si illisible
    int alerte() const { return lastAlerte_; }

private:
    std::mutex mutex_;
    cv::Mat crop_, ammo_;
    int x_ = 1620, y_ = 990, w_ = 162;
    std::chrono::steady_clock::time_point stamp_{};
    // Dernière zone reconnue et son résultat : réutilisé tant que l'image n'a pas changé
    cv::Mat seenName_, seenAmmo_;
    std::string lastName_;
    int lastAmmo_ = -1, lastAlerte_ = -1;
    bool ensureApi(const std::filesystem::path &tessdata);
    std::unique_ptr<tesseract::TessBaseAPI> api_;
};
