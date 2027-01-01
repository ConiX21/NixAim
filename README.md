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

## Entraînement & Fine-tuning du modèle nametags (YOLO)

Depuis la racine du projet (`C:\projects\Robot IA Vision`) en PowerShell :

### Fine-tuning rapide depuis un modèle déjà entraîné (`best.pt`)
À privilégier pour corriger des faux positifs (Hard Negative Mining) sans repartir de zéro (learning rate réduit `lr0=0.002`) :

```powershell
.\venv312\Scripts\yolo.exe detect train model="C:\projects\Robot IA Vision\runs\detect\train-2\weights\best.pt" data="C:\projects\Robot IA Vision\captures\Yolo_export\Lannotex-export-24651737\data.yaml" epochs=20 patience=10 lr0=0.002 lrf=0.01 imgsz=640 batch=8 device=0 workers=4 cache=ram project="C:\projects\Robot IA Vision\runs\detect" name=train-3 exist_ok=True
```

### Entraînement complet depuis `yolo26m.pt` (30 epochs)

```powershell
.\venv312\Scripts\yolo.exe detect train model="C:\projects\Robot IA Vision\yolo26m.pt" data="C:\projects\Robot IA Vision\captures\Yolo_export\Lannotex-export-24651737\data.yaml" epochs=30 patience=15 imgsz=640 batch=8 device=0 workers=4 cache=ram project="C:\projects\Robot IA Vision\runs\detect" name=train-3 exist_ok=True
```

### Export ONNX statique 640×640 (optimisé TensorRT FP16 + IoBinding)

```powershell
.\venv312\Scripts\yolo.exe export model="C:\projects\Robot IA Vision\runs\detect\train-3\weights\best.pt" format=onnx imgsz=640 simplify=True dynamic=False opset=18
```

## Fichiers exclus du dépôt
Les vidéos brutes (`captures/videos/`, `*.mp4`), environnements virtuels (`venv312/`), artefacts de compilation (`cpp/build/`), SDK ONNX Runtime (`cpp/third_party/`) et poids IA (`*.pt`, `*.onnx`, `*.engine`) sont ignorés par `.gitignore`.
