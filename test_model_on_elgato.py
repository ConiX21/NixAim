"""Tracking 2 modèles (COCO + nametag) + association + ROI + feedforward + HID Titan Two."""
import time
import threading
import cv2
import hid
import torch
from ultralytics import YOLO

# ─── HID Titan Two ───
VENDOR_ID, PRODUCT_ID = 0x2508, 0x0032
MAX_VALUES = 12


def build_packet(values):
    if len(values) > MAX_VALUES:
        raise ValueError(f"{MAX_VALUES} valeurs maximum")
    padded = list(values) + [0.0] * (MAX_VALUES - len(values))
    header = bytes([0, 0x60, 0, 0x30, 0])
    data = b"".join(int(v * 65536).to_bytes(4, "big", signed=True) for v in padded)
    suffix = bytes([0, 0, 128, 231, 11, 55, 35, 1, 0, 0, 128, 0])
    return header + data + suffix


class TitanTwo:
    def __init__(self, index=0):
        found = hid.enumerate(VENDOR_ID, PRODUCT_ID)
        if index >= len(found):
            raise SystemExit(f"Interface {index} introuvable.")
        self.dev = hid.device()
        self.dev.open_path(found[index]["path"])

    def send(self, *values):
        if self.dev.write(build_packet(values)) < 0:
            raise OSError(f"Envoi refusé : {self.dev.error()}")

    def close(self):
        try:
            self.send(0.0, 0.0, 0.0)
            time.sleep(0.05)
        finally:
            self.dev.close()


# ─── Chemins des modèles ───
MODEL_BODY_PATH    = r"C:\projects\Robot IA Vision\yolo26m.pt"
MODEL_NAMETAG_PATH = r"C:\projects\Robot IA Vision\runs\detect\train-2\weights\best.engine"

# ─── Paramètres ───
AFFICHER = True             # True = fenêtre debug, False = mode jeu
CONF_BODY = 0.40
CONF_NAMETAG = 0.40
ROI_SIZE = 640
ROI_ACTIF = True

MAX_STICK = 60.0
SMOOTH_STICK = 0.55
DELTA_T = 0.050

VEL_LISSAGE = 0.60
VEL_MAX_PX_S = 1000.0
VEL_DEADZONE = 60.0

ASSOC_MAX_DX = 200
ASSOC_MAX_DY = 300

RATIO_VISEE_Y = 0.42

# ─── Init ───
print("Chargement des modèles...")
model_body = YOLO(MODEL_BODY_PATH, task="detect")
model_nametag = YOLO(MODEL_NAMETAG_PATH, task="detect")
device = 0 if torch.cuda.is_available() else "cpu"

cap = cv2.VideoCapture(0, cv2.CAP_MSMF)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
cap.set(cv2.CAP_PROP_FPS, 120)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
for _ in range(5):
    cap.read()

latest_frame = None
running = True
lock = threading.Lock()


def capture_thread():
    global latest_frame
    while running:
        ret, frame = cap.read()
        if ret:
            with lock:
                latest_frame = frame


threading.Thread(target=capture_thread, daemon=True).start()

if AFFICHER:
    cv2.namedWindow("tracking", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("tracking", 960, 540)

t2 = TitanTwo()
print("Titan Two connecté.")

prev_cible = None
prev_time = None
vx = 0.0
vy = 0.0
smooth_rx = 0.0
smooth_ry = 0.0
fps_t0 = time.perf_counter()
fps_count = 0
fps_actuel = 0.0
last_print = 0.0

print("Prêt.")

while True:
    with lock:
        if latest_frame is None:
            continue
        frame = latest_frame.copy()

    t0 = time.perf_counter()
    h, w = frame.shape[:2]
    cx0, cy0 = w // 2, h // 2

    # ─── ROI ───
    if ROI_ACTIF and w > ROI_SIZE and h > ROI_SIZE:
        rx1 = cx0 - ROI_SIZE // 2
        ry1 = cy0 - ROI_SIZE // 2
        rx2 = rx1 + ROI_SIZE
        ry2 = ry1 + ROI_SIZE
        frame_roi = frame[ry1:ry2, rx1:rx2]
    else:
        rx1, ry1 = 0, 0
        rx2, ry2 = w, h
        frame_roi = frame

    # ─── Inférence 1 : corps ───
    r_body = model_body(frame_roi, device=device, imgsz=640, classes=[0],
                        conf=CONF_BODY, verbose=False)[0]
    bodies = [[b[0] + rx1, b[1] + ry1, b[2] + rx1, b[3] + ry1]
              for b in r_body.boxes.xyxy.tolist()]

    # ─── Inférence 2 : nametags ───
    r_nt = model_nametag(frame_roi, device=device, imgsz=640,
                         conf=CONF_NAMETAG, verbose=False)[0]
    nt_boxes = [[b[0] + rx1, b[1] + ry1, b[2] + rx1, b[3] + ry1]
                for b in r_nt.boxes.xyxy.tolist()]
    nt_cls = r_nt.boxes.cls.tolist()
    nt_conf = r_nt.boxes.conf.tolist()

    # ─── Association ───
    cibles = []
    for nb, nc, nf in zip(nt_boxes, nt_cls, nt_conf):
        if int(nc) != 1:
            continue
        nt_cx = (nb[0] + nb[2]) / 2
        nt_y2 = nb[3]
        meilleur = None
        meilleure_dist = 1e9
        for b in bodies:
            b_cx = (b[0] + b[2]) / 2
            b_y1 = b[1]
            if b_y1 >= nt_y2 - 20 and abs(b_cx - nt_cx) < ASSOC_MAX_DX:
                d = abs(b_cx - nt_cx) + abs(b_y1 - nt_y2)
                if d < meilleure_dist and d < ASSOC_MAX_DY:
                    meilleure_dist = d
                    meilleur = b
        if meilleur:
            pcx = (meilleur[0] + meilleur[2]) / 2
            pcy = meilleur[1] + (meilleur[3] - meilleur[1]) * RATIO_VISEE_Y
            cibles.append((pcx, pcy))

    # ─── Feedforward ───
    found = 0.0
    rx = 0.0
    ry = 0.0
    cible_pred = None

    if cibles:
        cible = min(cibles, key=lambda c: (c[0] - cx0) ** 2 + (c[1] - cy0) ** 2)
        found = 1.0
        now = time.perf_counter()

        if prev_cible is not None and prev_time is not None:
            dt = now - prev_time
            if dt > 1e-4:
                raw_vx = (cible[0] - prev_cible[0]) / dt
                raw_vy = (cible[1] - prev_cible[1]) / dt
                if abs(raw_vx) < VEL_DEADZONE: raw_vx = 0.0
                if abs(raw_vy) < VEL_DEADZONE: raw_vy = 0.0
                raw_vx = max(-VEL_MAX_PX_S, min(VEL_MAX_PX_S, raw_vx))
                raw_vy = max(-VEL_MAX_PX_S, min(VEL_MAX_PX_S, raw_vy))
                vx = VEL_LISSAGE * vx + (1 - VEL_LISSAGE) * raw_vx
                vy = VEL_LISSAGE * vy + (1 - VEL_LISSAGE) * raw_vy

        prev_cible = cible
        prev_time = now

        cible_pred = (cible[0] + vx * DELTA_T, cible[1] + vy * DELTA_T)

        dx = (cible_pred[0] - cx0) / (w / 2)
        dy = (cible_pred[1] - cy0) / (h / 2)
        rx = max(-1.0, min(1.0, dx)) * MAX_STICK
        ry = max(-1.0, min(1.0, dy)) * MAX_STICK
    else:
        prev_cible = None
        prev_time = None
        vx = 0.0
        vy = 0.0

    smooth_rx = SMOOTH_STICK * smooth_rx + (1 - SMOOTH_STICK) * rx
    smooth_ry = SMOOTH_STICK * smooth_ry + (1 - SMOOTH_STICK) * ry

    # ─── Envoi ───
    t2.send(found, smooth_rx, smooth_ry)

    # ─── Debug console (1x/s) ───
    now = time.perf_counter()
    if now - last_print > 1.0:
        print(f"fps={fps_actuel:.0f} found={found:.0f} rx={smooth_rx:+.1f} ry={smooth_ry:+.1f} "
              f"bodies={len(bodies)} nt={len(nt_boxes)} cibles={len(cibles)}")
        last_print = now

    lat = (now - t0) * 1000
    fps_count += 1
    if now - fps_t0 >= 1.0:
        fps_actuel = fps_count / (now - fps_t0)
        fps_count = 0
        fps_t0 = now

    # ─── Affichage ───
    if AFFICHER:
        cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), (0, 255, 0), 1)

        for b in bodies:
            x1, y1, x2, y2 = map(int, b)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (100, 100, 100), 1)

        for nb, nc, nf in zip(nt_boxes, nt_cls, nt_conf):
            x1, y1, x2, y2 = map(int, nb)
            if int(nc) == 1:
                color = (0, 0, 255); label = f"E {nf:.0%}"
            else:
                color = (255, 180, 0); label = f"A {nf:.0%}"
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, label, (x1, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

        for c in cibles:
            cv2.circle(frame, (int(c[0]), int(c[1])), 8, (0, 255, 0), 2)
            cv2.line(frame, (cx0, cy0), (int(c[0]), int(c[1])), (0, 255, 0), 1)

        cv2.putText(frame,
                    f"fps={fps_actuel:.0f} lat={lat:.1f}ms E={found:.0f} rx={smooth_rx:+.1f} ry={smooth_ry:+.1f}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
        cv2.putText(frame, f"bodies={len(bodies)} nt={len(nt_boxes)} cibles={len(cibles)}",
                    (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)

        cv2.imshow("tracking", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

running = False
cap.release()
t2.close()
if AFFICHER:
    cv2.destroyAllWindows()