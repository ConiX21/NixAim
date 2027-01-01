# VectorAim (NixAim)

Projet de vision par ordinateur temps réel (détection corps + nametags alliés/ennemis) et contrôle HID Titan Two.

## Structure du projet
- `cpp/` : Application **VectorAim** (`build/VectorAim.exe` autonome) — pipeline temps réel C++17 / Qt6 / Direct3D 11 / ONNX Runtime (TensorRT FP16) + HID Titan Two natif Win32 (voir [cpp/README.md](cpp/README.md)).
- `test_model_on_elgato.py` : Prototype Python de tracking double modèle (COCO + nametag) sur flux Elgato avec envoi HID Titan Two.
- `diag.py` : Script de diagnostic caméra / YOLO / Titan Two.
- `extractor.py` : Extraction de frames depuis les captures vidéo pour l'entraînement.
- `test_tagname.py` : Test rapide du modèle de détection de nametags.
- `runs/` : Configurations et métriques d'entraînement YOLO (les poids `.pt`/`.onnx`/`.engine` sont exclus via `.gitignore`).
- `Old BAckup/` : Anciennes versions et scripts GPC / Python / Arduino.

## Fichiers exclus du dépôt
Les vidéos brutes (`captures/videos/`, `*.mp4`), environnements virtuels (`venv312/`), artefacts de compilation (`cpp/build/`), SDK ONNX Runtime (`cpp/third_party/`) et poids IA (`*.pt`, `*.onnx`, `*.engine`) sont ignorés par `.gitignore`.
