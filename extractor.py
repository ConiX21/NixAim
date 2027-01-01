import cv2
from pathlib import Path

# ─── Config ───
VIDEO_PATH = r"C:\projects\Robot IA Vision\captures\videos\Bugs_false_positif_2.mp4"
OUT_DIR = Path(r"C:\projects\Robot IA Vision\captures\images")
MAP_NAME = "mw4_false_positif_2"     # préfixe DIFFÉRENT pour ne pas écraser les anciennes
STEP = 2
TARGET_SIZE = (1280, 720)

OUT_DIR.mkdir(parents=True, exist_ok=True)

cap = cv2.VideoCapture(VIDEO_PATH)
fps = cap.get(cv2.CAP_PROP_FPS)
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
print(f"Vidéo: {fps} fps, {total} frames (~{total/fps:.1f}s)")

saved = 0
i = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break
    if i % STEP == 0:
        if (frame.shape[1], frame.shape[0]) != TARGET_SIZE:
            frame = cv2.resize(frame, TARGET_SIZE, interpolation=cv2.INTER_AREA)
        filename = OUT_DIR / f"{MAP_NAME}_{saved:06d}.jpg"
        cv2.imwrite(str(filename), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        saved += 1
    i += 1

cap.release()
print(f"{saved} images extraites dans {OUT_DIR}")