import time
import cv2
import hid
from ultralytics import YOLO

VENDOR_ID, PRODUCT_ID = 0x2508, 0x0032
MAX_VALUES = 12


def clamp_stick(val):
    return max(-100.0, min(100.0, float(val)))


def build_packet(values):
    if len(values) > MAX_VALUES:
        raise ValueError(f"{MAX_VALUES} valeurs maximum")
    padded = [clamp_stick(v) for v in values] + [0.0] * (MAX_VALUES - len(values))
    header = bytes([0, 0x60, 0, 0x30, 0])
    data = b"".join(int(v * 65536).to_bytes(4, "big", signed=True) for v in padded)
    suffix = bytes([0, 0, 128, 231, 11, 55, 35, 1, 0, 0, 128, 0])
    return header + data + suffix


class TitanTwo:
    def __init__(self, index=0):
        found = hid.enumerate(VENDOR_ID, PRODUCT_ID)
        if index >= len(found):
            raise SystemExit(f"Interface {index} introuvable ({len(found)} détectée(s)).")
        self.dev = hid.device()
        self.dev.open_path(found[index]["path"])

    def send(self, *values):
        written = self.dev.write(build_packet(values))
        if written < 0:
            raise OSError(f"Envoi refusé : {self.dev.error()}")
        return written

    def __enter__(self):
        return self

    def __exit__(self, *_):
        try:
            self.send(0.0, 0.0, 0.0)
            time.sleep(0.1)
        finally:
            self.dev.close()


print("Chargement...")
model_body = YOLO(r"C:\projects\Robot IA Vision\yolo26m.pt", task="detect")
model_nametag = YOLO(r"C:\projects\Robot IA Vision\runs\detect\train-2\weights\best.engine", task="detect")

T2_INDEX = 0  # ajuste si besoin après vérification avec titan_direct.py --list

cap = cv2.VideoCapture(0, cv2.CAP_MSMF)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
cap.set(cv2.CAP_PROP_FPS, 120)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
for _ in range(5):
    cap.read()

CONF_BODY = 0.20
CONF_NAMETAG = 0.15
IMGSZ_BODY = 1280
IMGSZ_NAMETAG = 1280
ASSOC_MAX_DX = 200
ASSOC_MAX_DY = 300
MAX_STICK = 60.0

print("\n=== DIAGNOSTIC (TitanTwo) ===")
print("Règle: personne + tag ennemi (cls==1) OU personne sans tag (allié ignoré).\n")

last_print = 0

try:
    with TitanTwo(T2_INDEX) as t2:
        print(f"Titan Two connecté (index {T2_INDEX}): OK")

        while True:
            ret, frame = cap.read()
            if not ret:
                continue

            h, w = frame.shape[:2]
            cx0, cy0 = w // 2, h // 2

            r_body = model_body(frame, imgsz=IMGSZ_BODY, classes=[0], conf=CONF_BODY, verbose=False)[0]
            bodies = r_body.boxes.xyxy.tolist()

            r_nt = model_nametag(frame, imgsz=IMGSZ_NAMETAG, conf=CONF_NAMETAG, verbose=False)[0]
            nt_boxes = r_nt.boxes.xyxy.tolist()
            nt_cls = r_nt.boxes.cls.tolist()

            cibles = []
            allies = []

            for b in bodies:
                b_cx = (b[0] + b[2]) / 2.0
                b_cy = (b[1] + b[3]) / 2.0
                b_y1 = b[1]

                matched_tags = []
                for nb, nc in zip(nt_boxes, nt_cls):
                    nt_cx = (nb[0] + nb[2]) / 2.0
                    nt_y2 = nb[3]
                    if b_y1 >= nt_y2 - 20 and abs(b_cx - nt_cx) < ASSOC_MAX_DX:
                        d = abs(b_cx - nt_cx) + abs(b_y1 - nt_y2)
                        if d < ASSOC_MAX_DY:
                            matched_tags.append((d, int(nc), nb))

                if not matched_tags:
                    cibles.append((b_cx, b_cy, "no_tag"))
                else:
                    _, tag_cls, tag_box = min(matched_tags, key=lambda item: item[0])
                    if tag_cls == 1:
                        tag_cx = (tag_box[0] + tag_box[2]) / 2.0
                        tag_cy = (tag_box[1] + tag_box[3]) / 2.0
                        cibles.append((tag_cx, tag_cy, "enemy_tag"))
                    else:
                        allies.append((b_cx, b_cy))

            found = 1.0 if cibles else 0.0
            rx = 0.0
            ry = 0.0
            if cibles:
                cible_x, cible_y, _ = min(cibles, key=lambda c: (c[0] - cx0) ** 2 + (c[1] - cy0) ** 2)
                norm_x = (cible_x - cx0) / (w / 2.0)
                norm_y = (cible_y - cy0) / (h / 2.0)
                rx = clamp_stick(max(-1.0, min(1.0, norm_x)) * MAX_STICK)
                ry = clamp_stick(max(-1.0, min(1.0, norm_y)) * MAX_STICK)

            ret_write = t2.send(found, rx, ry)

            now = time.time()
            if now - last_print > 1.0:
                print(
                    f"found={found:.0f} bodies={len(bodies)} allies={len(allies)} "
                    f"enemies={len(cibles)} rx={rx:+.1f} ry={ry:+.1f} write={ret_write}"
                )
                last_print = now

            for b in bodies:
                x1, y1, x2, y2 = map(int, b)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (100, 100, 100), 1)

            for ax, ay in allies:
                cv2.circle(frame, (int(ax), int(ay)), 8, (255, 180, 0), 2)

            for nb, nc in zip(nt_boxes, nt_cls):
                x1, y1, x2, y2 = map(int, nb)
                color = (0, 0, 255) if int(nc) == 1 else (255, 180, 0)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            for cx, cy, kind in cibles:
                color = (0, 255, 0) if kind == "enemy_tag" else (0, 255, 255)
                cv2.circle(frame, (int(cx), int(cy)), 8, color, 2)

            cv2.imshow("diag", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
finally:
    cap.release()
    cv2.destroyAllWindows()