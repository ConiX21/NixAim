#pragma once
// Détecteur généraliste réservé au coup de couteau : à bout portant, le modèle de corps ne reconnaît plus
// l'ennemi qui remplit l'écran. Il tourne dans son propre fil, la visée ne l'attend jamais.

#include "yolo.hpp"

#include <chrono>
#include <condition_variable>
#include <mutex>
#include <opencv2/imgproc.hpp>
#include <thread>

class DetecteurProche {
public:
    DetecteurProche() : fil_([this] { boucle(); }) {}
    ~DetecteurProche() {
        {
            std::lock_guard<std::mutex> lk(mutex_);
            fin_ = true;
        }
        cv_.notify_one();
        fil_.join();
    }

    // Lève une exception si le modèle est illisible
    void charger(const std::string &chemin) {
        auto modele = std::make_unique<Yolo>(chemin, 640);
        modele->seuil = 0.50f;
        modele->classePersonne = 0;
        modele->classeTagAllie = -1;
        modele->classeTagEnnemi = -1;
        std::lock_guard<std::mutex> lk(modeleMutex_);
        modele_ = std::move(modele);
    }

    // Inférence à blanc : le moteur GPU se compile au chargement, pas en pleine partie
    void preparer() {
        std::lock_guard<std::mutex> lk(modeleMutex_);
        if (modele_) modele_->detecte(cv::Mat::zeros(640, 640, CV_8UC3));
    }

    void decharger() {
        std::lock_guard<std::mutex> lk(modeleMutex_);
        modele_.reset();
    }

    // Image complète, BGR ou NV12. Ignorée si la précédente date de moins de 70 ms ou n'est pas encore traitée
    void offrir(const cv::Mat &image, bool nv12) {
        const auto now = std::chrono::steady_clock::now();
        {
            std::lock_guard<std::mutex> lk(mutex_);
            if (image.empty() || occupe_ || now - dernier_ < std::chrono::milliseconds(70)) return;
            dernier_ = now;
            image.copyTo(image_);
            nv12_ = nv12;
            occupe_ = true;
        }
        cv_.notify_one();
    }

    // Personnes vues, en coordonnées de l'image ; vide si le résultat date
    std::vector<Objet> lire() {
        std::lock_guard<std::mutex> lk(mutex_);
        if (std::chrono::steady_clock::now() - vu_ > std::chrono::milliseconds(250)) return {};
        return objets_;
    }

private:
    void boucle() {
        cv::Mat bgr;
        while (true) {
            {
                std::unique_lock<std::mutex> lk(mutex_);
                cv_.wait(lk, [this] { return fin_ || occupe_; });
                if (fin_) return;
            }
            // image_ n'est pas réécrite tant que occupe_ est vrai
            if (nv12_) cv::cvtColor(image_, bgr, cv::COLOR_YUV2BGR_NV12);
            else bgr = image_;
            std::vector<Objet> objets;
            {
                std::lock_guard<std::mutex> lk(modeleMutex_);
                if (modele_) {
                    try {
                        objets = modele_->detecte(bgr);
                    } catch (const std::exception &e) {
                        std::cerr << "[IA] Détecteur proche : " << e.what() << "\n";
                        modele_.reset();
                    }
                }
            }
            std::lock_guard<std::mutex> lk(mutex_);
            objets_ = std::move(objets);
            vu_ = std::chrono::steady_clock::now();
            occupe_ = false;
        }
    }

    std::mutex mutex_, modeleMutex_;
    std::condition_variable cv_;
    std::unique_ptr<Yolo> modele_;
    cv::Mat image_;
    std::vector<Objet> objets_;
    std::chrono::steady_clock::time_point dernier_{}, vu_{};
    bool nv12_ = false, occupe_ = false, fin_ = false;
    std::thread fil_; // en dernier : démarre quand tout le reste est prêt
};
