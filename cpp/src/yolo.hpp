#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <memory>
#include <opencv2/core/version.hpp>
#include <opencv2/dnn.hpp>
#include <opencv2/imgproc.hpp>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef HAVE_ONNXRUNTIME
#include <filesystem>
#include <onnxruntime_cxx_api.h>
#include "model_crypto.hpp"
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
#endif

enum class KindObjet {
    Personne = 0,
    TagAllie = 1,
    TagEnnemi = 2
};

struct Objet {
    int classe;         // 0 = personne, 1 = tag ennemi (ou selon ton export MW4)
    KindObjet type;
    float confiance;
    cv::Rect rectangle;
};

class Yolo {
public:
    int taille = 640;           // 640 pour MW4/YOLO, 416 si export YOLOX-nano
    float seuil = 0.20f;        // confiance minimale
    float seuilNms = 0.45f;
    bool nmsParClasse = true;   // évite qu'un tag soit supprimé par la boîte personne
    int classePersonne = 0;     // classe 0 = personne
    int classeTagAllie = -1;    // classe 0 sur best.onnx = tag allié
    int classeTagEnnemi = 1;    // classe 1 sur best.onnx = tag ennemi

    // Passe à vrai dès qu'un modèle n'a pas encore de moteur GPU en cache (compilation de plusieurs minutes)
    static std::atomic<bool> &compilationNecessaire() {
        static std::atomic<bool> necessaire{false};
        return necessaire;
    }

    explicit Yolo(const std::string &modele, int tailleEntree = 640)
        : taille(tailleEntree), nomModele_(modele) {
#ifdef HAVE_ONNXRUNTIME
        // Initialise Ort::Env AVANT AppendExecutionProvider_TensorRT (enregistre le DefaultLogger)
        Ort::Env &env = sharedEnv();

        Ort::SessionOptions opts;
        opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        opts.SetIntraOpNumThreads(1);

        bool hasTrt = false;
        try {
            std::filesystem::path cachePath;
#ifdef _WIN32
            wchar_t exeBuf[MAX_PATH]{};
            const DWORD exeLen = GetModuleFileNameW(nullptr, exeBuf, MAX_PATH);
            if (exeLen > 0 && exeLen < MAX_PATH) {
                cachePath = std::filesystem::path(exeBuf).parent_path() / "trt_cache";
            } else {
                cachePath = std::filesystem::current_path() / "trt_cache";
            }
#else
            cachePath = std::filesystem::current_path() / "build" / "trt_cache";
#endif
            std::error_code ec;
            // Un dossier de cache par modèle. Chargés depuis la RAM (.vam), deux modèles de même architecture
            // obtiennent la même clé de cache : l'un reprend le moteur de l'autre (plantage dans nvcuda64.dll).
            // Taille + date du fichier : un modèle ré-entraîné ne réutilise pas l'ancien moteur.
            const std::filesystem::path fichier = std::filesystem::u8path(modele);
            const auto octets = std::filesystem::file_size(fichier, ec);
            const auto date = std::filesystem::last_write_time(fichier, ec).time_since_epoch().count();
            cachePath /= fichier.stem().string() + "_" + std::to_string(octets) + "_" + std::to_string(date);
            std::filesystem::create_directories(cachePath, ec);
            bool dejaCompile = false;
            for (std::filesystem::directory_iterator it(cachePath, ec), fin; !ec && it != fin; it.increment(ec)) {
                if (it->path().extension() == ".engine") dejaCompile = true;
            }
            if (!dejaCompile) compilationNecessaire() = true;
            const std::string cacheDir = cachePath.string();

            const OrtApi &api = Ort::GetApi();
            OrtTensorRTProviderOptionsV2 *trtV2 = nullptr;
            Ort::ThrowOnError(api.CreateTensorRTProviderOptions(&trtV2));
            const char *keys[] = {
                "device_id",
                "trt_fp16_enable",
                "trt_engine_cache_enable",
                "trt_engine_cache_path",
                "trt_timing_cache_enable",
                "trt_timing_cache_path",
                "trt_builder_optimization_level",
                "trt_max_workspace_size",
            };
            const char *vals[] = {
                "0",
                "1",
                "1",
                cacheDir.c_str(),
                "1",
                cacheDir.c_str(),
                "1",
                "2147483648",
            };
            OrtStatus *updSt = api.UpdateTensorRTProviderOptions(trtV2, keys, vals, sizeof(keys) / sizeof(keys[0]));
            if (updSt) {
                api.ReleaseTensorRTProviderOptions(trtV2);
                Ort::ThrowOnError(updSt);
            }
            try {
                opts.AppendExecutionProvider_TensorRT_V2(*trtV2);
                hasTrt = true;
            } catch (...) {
                api.ReleaseTensorRTProviderOptions(trtV2);
                throw;
            }
            api.ReleaseTensorRTProviderOptions(trtV2);
        } catch (const Ort::Exception &e) {
            std::cerr << "[IA] TensorRT indisponible (" << e.what() << "), essai CUDA.\n";
        }

        try {
            OrtCUDAProviderOptions cudaOpts;
            cudaOpts.device_id = 0;
            cudaOpts.cudnn_conv_algo_search = OrtCudnnConvAlgoSearchHeuristic;
            opts.AppendExecutionProvider_CUDA(cudaOpts);
            provider_ = hasTrt ? "TRT-FP16" : "CUDA";
        } catch (const Ort::Exception &e) {
            std::cerr << "[IA] CUDA indisponible (" << e.what() << "), bascule sur CPU.\n";
            provider_ = hasTrt ? "TRT-FP16" : "CPU";
        }

#ifdef _WIN32
        const bool isEncrypted = model_crypto::isVamPath(modele);
        if (isEncrypted) {
            auto key = model_crypto::deriveLocalKey();
            std::vector<uint8_t> plainBytes;
            try {
                plainBytes = model_crypto::decryptVamToMemory(std::filesystem::u8path(modele), key);
                model_crypto::secureWipe(key.data(), key.size());
                session_ = std::make_unique<Ort::Session>(env, plainBytes.data(), plainBytes.size(), opts);
                model_crypto::secureWipe(plainBytes);
            } catch (...) {
                model_crypto::secureWipe(key.data(), key.size());
                model_crypto::secureWipe(plainBytes);
                throw;
            }
            nomModele_ = std::filesystem::u8path(modele).filename().u8string();
        } else {
            const std::wstring wPath = utf8ToWide(modele);
            session_ = std::make_unique<Ort::Session>(env, wPath.c_str(), opts);
        }
#else
        session_ = std::make_unique<Ort::Session>(env, modele.c_str(), opts);
#endif

        Ort::AllocatorWithDefaultOptions alloc;
        inputName_ = session_->GetInputNameAllocated(0, alloc).get();
        outputName_ = session_->GetOutputNameAllocated(0, alloc).get();
        inputShape_ = {1, 3, static_cast<int64_t>(taille), static_cast<int64_t>(taille)};
        inputBuffer_.resize(static_cast<size_t>(3 * taille * taille));
        memInfo_ = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

        // Pré-alloue le tenseur de sortie + Ort::IoBinding (fixe batch=1 si la dim 0 est dynamique, évite ~2 Mo d'alloc/frame)
        try {
            auto outShape = session_->GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
            if (!outShape.empty() && outShape[0] <= 0) {
                outShape[0] = 1;
            }
            bool isStatic = !outShape.empty();
            int64_t totalOut = 1;
            for (int64_t d : outShape) {
                if (d <= 0) { isStatic = false; break; }
                totalOut *= d;
            }
            if (isStatic && totalOut > 0) {
                outputShape_ = std::move(outShape);
                outputBuffer_.resize(static_cast<size_t>(totalOut));
                outputTensor_ = Ort::Value::CreateTensor<float>(
                    memInfo_,
                    outputBuffer_.data(),
                    outputBuffer_.size(),
                    outputShape_.data(),
                    outputShape_.size()
                );
                ioBinding_ = std::make_unique<Ort::IoBinding>(*session_);
                ioBinding_->BindOutput(outputName_.c_str(), outputTensor_);
                useIoBinding_ = true;
            }
        } catch (const Ort::Exception &) {
            useIoBinding_ = false;
        }

        std::cerr << "[IA] Charge " << nomModele_ << " via ONNX Runtime (" << provider_
                  << (useIoBinding_ ? ", IoBinding" : "") << ")\n";
#else
        reseau_ = cv::dnn::readNetFromONNX(modele);
        if (reseau_.empty()) {
            throw std::runtime_error("Impossible de charger le modele ONNX: " + modele);
        }
#if CV_VERSION_MAJOR < 5
        reseau_.setPreferableBackend(cv::dnn::DNN_BACKEND_DEFAULT);
        reseau_.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
#endif
        provider_ = "OpenCV-CPU";
#endif
    }

    const std::string &providerName() const { return provider_; }

    // Prépare un blob NCHW RGB float32 [0..1] avec letterbox centré identique à Ultralytics
    static void prepareBlob(const cv::Mat &image,
                            int taille,
                            cv::Mat &outBlobMat,
                            cv::Mat &scratchRedim,
                            cv::Mat &scratchCarre,
                            double &outEchelle,
                            int &outPadX,
                            int &outPadY) {
        outEchelle = 1.0;
        outPadX = 0;
        outPadY = 0;
        const cv::Mat *srcImg = &image;
        if (image.cols != taille || image.rows != taille) {
            outEchelle = double(taille) / std::max(image.cols, image.rows);
            const int newW = std::max(1, int(std::round(image.cols * outEchelle)));
            const int newH = std::max(1, int(std::round(image.rows * outEchelle)));
            outPadX = (taille - newW) / 2;
            outPadY = (taille - newH) / 2;

            if (scratchCarre.rows != taille || scratchCarre.cols != taille) {
                scratchCarre.create(taille, taille, CV_8UC3);
            }
            scratchCarre.setTo(cv::Scalar(114, 114, 114));
            if (newW == image.cols && newH == image.rows) {
                image.copyTo(scratchCarre(cv::Rect(outPadX, outPadY, newW, newH)));
            } else {
                cv::resize(image, scratchRedim, cv::Size(newW, newH));
                scratchRedim.copyTo(scratchCarre(cv::Rect(outPadX, outPadY, newW, newH)));
            }
            srcImg = &scratchCarre;
        }

        cv::dnn::blobFromImage(
            *srcImg,
            outBlobMat,
            1.0 / 255.0,
            cv::Size(taille, taille),
            cv::Scalar(),
            true,
            false,
            CV_32F
        );
    }

    std::vector<Objet> detecte(const cv::Mat &image) {
        if (image.empty()) return {};
#ifdef HAVE_ONNXRUNTIME
        double echelle = 1.0;
        int padX = 0, padY = 0;
        prepareBlob(image, taille, blobScratch_, redim_, carre_, echelle, padX, padY);
        return detecteBlob(blobScratch_.ptr<float>(), blobScratch_.total(), image.cols, image.rows, echelle, padX, padY);
#else
        double echelle = 1.0;
        int padX = 0, padY = 0;
        prepareBlob(image, taille, blob_, redim_, carre_, echelle, padX, padY);
        reseau_.setInput(blob_);
        cv::Mat sortie = reseau_.forward();
        std::vector<int64_t> outShape;
        outShape.reserve(sortie.dims);
        for (int d = 0; d < sortie.dims; ++d) outShape.push_back(sortie.size[d]);
        return postProcess(sortie.ptr<float>(), outShape, image.cols, image.rows, echelle, padX, padY);
#endif
    }

#ifdef HAVE_ONNXRUNTIME
    // Inférence thread-safe à partir d'un blob NCHW partagé (lecture seule, avec IoBinding pré-alloué)
    std::vector<Objet> detecteBlob(const float *nchwData, size_t nchwSize, int imgW, int imgH, double echelle, int padX = 0, int padY = 0) {
        if (!nchwData || nchwSize == 0) return {};

        Ort::Value inputTensor = Ort::Value::CreateTensor<float>(
            memInfo_,
            const_cast<float *>(nchwData),
            nchwSize,
            inputShape_.data(),
            inputShape_.size()
        );

        if (useIoBinding_) {
            try {
                ioBinding_->BindInput(inputName_.c_str(), inputTensor);
                session_->Run(Ort::RunOptions{nullptr}, *ioBinding_);
                return postProcess(outputBuffer_.data(), outputShape_, imgW, imgH, echelle, padX, padY);
            } catch (const Ort::Exception &) {
                useIoBinding_ = false;
            }
        }

        const char *inNames[] = {inputName_.c_str()};
        const char *outNames[] = {outputName_.c_str()};
        auto outputs = session_->Run(Ort::RunOptions{nullptr}, inNames, &inputTensor, 1, outNames, 1);

        const auto &outTensor = outputs[0];
        const auto outShape = outTensor.GetTensorTypeAndShapeInfo().GetShape();
        const float *outData = outTensor.GetTensorData<float>();
        return postProcess(outData, outShape, imgW, imgH, echelle, padX, padY);
    }
#endif

private:
    std::vector<Objet> postProcess(const float *outData,
                                   const std::vector<int64_t> &outShape,
                                   int imgW,
                                   int imgH,
                                   double echelle,
                                   int padX,
                                   int padY) {
        if (!shapeLogged_) {
            shapeLogged_ = true;
            std::cerr << "[IA] " << nomModele_ << " (" << provider_ << ") output shape: [";
            for (size_t d = 0; d < outShape.size(); ++d) {
                if (d > 0) std::cerr << ", ";
                std::cerr << outShape[d];
            }
            std::cerr << "]\n";
        }

        if (outShape.size() < 2 || !outData) return {};

        const cv::Rect imgBounds(0, 0, imgW, imgH);
        std::vector<cv::Rect> rectangles;
        std::vector<float> confiances;
        std::vector<int> classes;
        bool needNms = true;

        const int dims = static_cast<int>(outShape.size());
        const int dim1 = (dims >= 2) ? static_cast<int>(outShape[1]) : 0;
        const int dim2 = (dims >= 3) ? static_cast<int>(outShape[2]) : 0;

        if (dims == 3 && dim2 == 6 && dim1 <= 1000) {
            // Format end-to-end NMS-free (YOLO26 / YOLOv10): [1, max_det, 6] -> [x1, y1, x2, y2, score, class_id]
            needNms = false;
            const float *v = outData;
            for (int i = 0; i < dim1; ++i, v += 6) {
                const float score = v[4];
                if (score < seuil) continue;

                const int clsId = int(std::round(v[5]));
                if (clsId != classePersonne && clsId != classeTagAllie && clsId != classeTagEnnemi) continue;

                double x1 = v[0];
                double y1 = v[1];
                double x2 = v[2];
                double y2 = v[3];
                if (x2 <= 1.5 && y2 <= 1.5) {
                    x1 *= taille;
                    y1 *= taille;
                    x2 *= taille;
                    y2 *= taille;
                }

                const int rx = int(std::round((x1 - padX) / echelle));
                const int ry = int(std::round((y1 - padY) / echelle));
                const int rw = int(std::round((x2 - x1) / echelle));
                const int rh = int(std::round((y2 - y1) / echelle));
                const cv::Rect box = cv::Rect(rx, ry, rw, rh) & imgBounds;
                if (box.width <= 0 || box.height <= 0) continue;

                rectangles.push_back(box);
                confiances.push_back(score);
                classes.push_back(clsId);
            }
        } else if (dims == 3 && dim1 < dim2) {
            // Format Ultralytics YOLO ONNX (v8/v11/v26): [1, 4 + nb_classes, N]
            const int nbCanaux = dim1;
            const int nbBoxes  = dim2;
            const int nbClasses = nbCanaux - 4;
            if (nbClasses <= 0) return {};

            // Lecture directe sans cv::transpose : on ne lit que les classes utiles (personne / tagEnnemi)
            const float *xRow = outData + 0 * nbBoxes;
            const float *yRow = outData + 1 * nbBoxes;
            const float *wRow = outData + 2 * nbBoxes;
            const float *hRow = outData + 3 * nbBoxes;

            const bool checkPerson = (classePersonne >= 0 && classePersonne < nbClasses);
            const bool checkAlly   = (classeTagAllie >= 0 && classeTagAllie < nbClasses);
            const bool checkTag    = (classeTagEnnemi >= 0 && classeTagEnnemi < nbClasses);
            const float *pRow = checkPerson ? (outData + (4 + classePersonne) * nbBoxes) : nullptr;
            const float *aRow = checkAlly   ? (outData + (4 + classeTagAllie) * nbBoxes) : nullptr;
            const float *tRow = checkTag    ? (outData + (4 + classeTagEnnemi) * nbBoxes) : nullptr;

            for (int i = 0; i < nbBoxes; ++i) {
                int bestCls = -1;
                float bestScore = seuil;

                if (pRow && pRow[i] >= bestScore) {
                    bestScore = pRow[i];
                    bestCls = classePersonne;
                }
                if (aRow && aRow[i] >= bestScore) {
                    bestScore = aRow[i];
                    bestCls = classeTagAllie;
                }
                if (tRow && tRow[i] >= bestScore) {
                    bestScore = tRow[i];
                    bestCls = classeTagEnnemi;
                }
                if (bestCls < 0) continue;

                const double cx = (xRow[i] - padX) / echelle;
                const double cy = (yRow[i] - padY) / echelle;
                const double w  = wRow[i] / echelle;
                const double h  = hRow[i] / echelle;

                const cv::Rect box = cv::Rect(int(cx - w * 0.5), int(cy - h * 0.5), int(w), int(h)) & imgBounds;
                if (box.width <= 0 || box.height <= 0) continue;

                rectangles.push_back(box);
                confiances.push_back(bestScore);
                classes.push_back(bestCls);
            }
        } else {
            // Format YOLOX: [1, N, 5 + nb_classes]
            const int colonnes = static_cast<int>(outShape.back());
            const int nbClasses = colonnes - 5;
            if (nbClasses <= 0) return {};

            int64_t totalElems = 1;
            for (int64_t s : outShape) totalElems *= s;
            const int totalRows = static_cast<int>(totalElems / colonnes);
            const float *v = outData;

            for (int i = 0; i < totalRows; ++i, v += colonnes) {
                const float objConf = v[4];
                if (objConf < seuil) continue;

                const float *clsPtr = v + 5;
                const float *bestPtr = std::max_element(clsPtr, clsPtr + nbClasses);
                const float score = objConf * (*bestPtr);
                if (score < seuil) continue;

                const int clsId = int(bestPtr - clsPtr);
                if (clsId != classePersonne && clsId != classeTagAllie && clsId != classeTagEnnemi) continue;

                const double cx = (v[0] - padX) / echelle;
                const double cy = (v[1] - padY) / echelle;
                const double w  = v[2] / echelle;
                const double h  = v[3] / echelle;

                const cv::Rect box = cv::Rect(int(cx - w * 0.5), int(cy - h * 0.5), int(w), int(h)) & imgBounds;
                if (box.width <= 0 || box.height <= 0) continue;

                rectangles.push_back(box);
                confiances.push_back(score);
                classes.push_back(clsId);
            }
        }

        std::vector<int> gardes;
        if (needNms) {
            if (nmsParClasse) {
                cv::dnn::NMSBoxesBatched(rectangles, confiances, classes, seuil, seuilNms, gardes);
            } else {
                cv::dnn::NMSBoxes(rectangles, confiances, seuil, seuilNms, gardes);
            }
        } else {
            gardes.resize(rectangles.size());
            for (size_t i = 0; i < rectangles.size(); ++i) gardes[i] = static_cast<int>(i);
        }

        std::vector<Objet> objets;
        objets.reserve(gardes.size());
        for (int idx : gardes) {
            const int clsId = classes[idx];
            KindObjet kind = KindObjet::TagEnnemi;
            if (clsId == classePersonne) kind = KindObjet::Personne;
            else if (clsId == classeTagAllie) kind = KindObjet::TagAllie;
            objets.push_back({clsId, kind, confiances[idx], rectangles[idx]});
        }
        return objets;
    }

private:
#ifdef HAVE_ONNXRUNTIME
    static Ort::Env &sharedEnv() {
        static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "VectorAim");
        return env;
    }

#ifdef _WIN32
    static std::wstring utf8ToWide(const std::string &s) {
        return std::filesystem::u8path(s).wstring();
    }
#endif

    std::unique_ptr<Ort::Session> session_;
    Ort::MemoryInfo memInfo_{nullptr};
    std::string inputName_;
    std::string outputName_;
    std::array<int64_t, 4> inputShape_{};
    std::vector<float> inputBuffer_;
    cv::Mat blobScratch_;
    std::vector<int64_t> outputShape_;
    std::vector<float> outputBuffer_;
    Ort::Value outputTensor_{nullptr};
    std::unique_ptr<Ort::IoBinding> ioBinding_;
    bool useIoBinding_ = false;
#else
    cv::dnn::Net reseau_;
    cv::Mat blob_;
#endif

    std::string nomModele_;
    std::string provider_;
    cv::Mat redim_;
    cv::Mat carre_;
    bool shapeLogged_ = false;
};