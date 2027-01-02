# VectorAim

Pipeline C++17 / Qt6 / Direct3D 11 temps réel pour la vision par ordinateur (corps + nametags alliés/ennemis) et l'envoi HID Titan Two.

## Architecture
- **Capture vidéo** ([src/elgato_mf.hpp](src/elgato_mf.hpp)) : Windows Media Foundation asynchrone (`IMFSourceReaderCallback`) en **1080p @ 120 FPS (`NV12` non compressé)** sur Elgato 4K S, ring buffer 4 slots pré-alloués.
- **Rendu plein écran** ([src/d3d11_renderer.hpp](src/d3d11_renderer.hpp)) : Direct3D 11 Flip-Model (`DXGI_SWAP_EFFECT_FLIP_DISCARD`, VSync / DirectFlip VRR) avec shader HLSL `NV12 -> RGB` (BT.709) et overlays vectoriels GPU.
- **Inférence IA** ([src/yolo.hpp](src/yolo.hpp)) : ONNX Runtime GPU 1.22.0 (**TensorRT FP16** avec cache moteur dans `build/trt_cache/`, fallback CUDA / CPU) sur ROI centrale `640x640`.
- **Contrôle HID** ([src/titan_hid.hpp](src/titan_hid.hpp)) : protocole Titan Two (`0x2508:0x0032`) via `SDL2-hidapi` (ou `hidapi` natif) avec reconnexion automatique.
- **Suivi & visée** ([src/main.cpp](src/main.cpp)) : filtrage alliés (`cls == 0`), association corps/nametag ennemi (`cls == 1`), visée torse (`0.42`), prédiction vitesse (`vx/vy`) et lissage stick.

## Prérequis (Windows + MSYS2 UCRT64)
- MSYS2 UCRT64 : `Qt6` (Widgets), `OpenCV 5`, `SDL2`, `cmake`, `ninja`, `g++`
- ONNX Runtime GPU (`onnxruntime-win-x64-gpu-1.22.0`) extrait dans `third_party/onnxruntime/`
- DLLs CUDA 12 / cuDNN 9 / TensorRT 10 (référencées dans `lancer.bat`)
- Modèles ONNX : `yolo26n.onnx` (corps) et `best.onnx` (nametags)

## Compilation & lancement
```powershell
# Compilation + déploiement autonome :
powershell -ExecutionPolicy Bypass -File .\build.ps1
```
```bat
:: Lancement direct (autonome) :
.\build\VectorAim.exe
:: Ou via le lanceur :
.\lancer.bat
```

## Module Sekhmet (couteau à bout portant)
Facultatif : un modèle généraliste qui reconnaît un ennemi collé au joueur. Les modèles n'étant pas dans git,
il se crée une fois sur chaque installation :

1. exporter `yolo26m.pt` en ONNX 640 x 640 à taille fixe : `yolo export model=yolo26m.pt format=onnx imgsz=640` ;
2. le chiffrer : `build/pack_models.exe yolo26m.onnx build/models/melee.vam`.

Sans ce fichier, le couteau automatique utilise seulement le modèle de corps.

## Raccourcis clavier
- `1` à `4` : Profils de vue (tout, sans logs, jeu seul, plein écran)
- `H` : Afficher / masquer le HUD
- `R` : Afficher / masquer les overlays (carré ROI + boîtes + badges `ENEMY`/`ALLY`)
- `G` : Activer / désactiver le tracking Titan Two
- `Haut` / `Bas` (`+` / `-`) : Ajuster la vitesse de tracking
- `Droite` / `Gauche` : Ajuster l'offset vertical sous le tag (`±5 px`)
- `V` : Basculer `VSync` / `DirectFlip/VRR`
- `Z` : Basculer `FULL` / `ROI 640`
- `T` : Test HID rotation droite 2 s
- `Q` / `Échap` : Quitter (remet le stick Titan Two à `0`)
