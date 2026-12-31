"""Détection + suivi avec feedforward.

Mesure la latence réelle du pipeline et prédit où la cible sera
dans DELTA_T secondes pour compenser le retard.
"""
import os
import time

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


# ─── Affichage ───
AFFICHER_BOITES = True
AFFICHER_TRAIT = True
AFFICHER_COORDONNEES = True

# ─── Seuils ───
SEUIL_APPARITION = 0.45
SEUIL_MAINTIEN = 0.15
IMAGES_GARDEES = 10
IMAGES_CONFIRMATION = 5
TAILLE_ANALYSE = 960
LISSAGE = 0.70

# ─── Stick ───
MAX_STICK = 40.0             # était 60.0
SMOOTH_STICK = 0.70          # était 0.60

# ─── Feedforward ───
DELTA_T = 0.020              # latence mesurée (~20 ms)
VEL_LISSAGE = 0.75           # lissage fort de la vitesse
VEL_MAX_PX_S = 800.0         # vitesse max (bruit au-delà)
VEL_DEADZONE = 80.0          # en dessous, vitesse = 0


def recouvrement(a, b):
    l = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    commun = l * h
    total = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - commun
    return commun / total if total > 0 else 0.0


class Stabilisateur:
    def __init__(self):
        self.pistes = []
        self.prochain = 1
        self.verrou = None

    def mettre_a_jour(self, detections):
        libres = list(detections)
        for piste in sorted(self.pistes, key=lambda p: p["manque"]):
            meilleure = max(libres, key=lambda d: recouvrement(piste["cadre"], d), default=None)
            if meilleure is not None and recouvrement(piste["cadre"], meilleure) > 0.3:
                libres.remove(meilleure)
                piste["cadre"] = [LISSAGE * n + (1 - LISSAGE) * a
                                  for n, a in zip(meilleure[:4], piste["cadre"])]
                piste["manque"] = 0
                piste["vues"] += 1
                piste["score"] = meilleure[4]
            else:
                piste["manque"] += 1
        self.pistes = [p for p in self.pistes
                       if p["manque"] <= (IMAGES_GARDEES if p["vues"] >= IMAGES_CONFIRMATION else 0)]
        for d in libres:
            deja_suivi = any(recouvrement(p["cadre"], d) > 0.5 for p in self.pistes)
            if d[4] >= SEUIL_APPARITION and not deja_suivi:
                self.pistes.append({"id": self.prochain, "cadre": list(d[:4]),
                                    "manque": 0, "vues": 1, "score": d[4]})
                self.prochain += 1
        return [p for p in self.pistes if p["vues"] >= IMAGES_CONFIRMATION]


CYAN = (255, 230, 0)
SOMBRE = (60, 40, 0)
BLANC = (255, 255, 255)


def trait(image, p1, p2, couleur=CYAN, epaisseur=1):
    cv2.line(image, p1, p2, couleur, epaisseur, cv2.LINE_AA)


def cadre_arrondi(image, x1, y1, x2, y2):
    r = max(4, min(18, (x2 - x1) // 4, (y2 - y1) // 4))
    long = max(r, min((x2 - x1) // 4, (y2 - y1) // 6, 40))
    coins = ((x1, y1, 1, 1, 180), (x2, y1, -1, 1, 270), (x2, y2, -1, -1, 0), (x1, y2, 1, -1, 90))
    for couleur, epais in ((SOMBRE, 6), (CYAN, 3)):
        for x, y, sx, sy, angle in coins:
            cv2.ellipse(image, (x + sx * r, y + sy * r), (r, r), angle, 0, 90, couleur, epais, cv2.LINE_AA)
            trait(image, (x + sx * r, y), (x + sx * long, y), couleur, epais)
            trait(image, (x, y + sy * r), (x, y + sy * long), couleur, epais)
    trait(image, (x1 + long, y1), (x2 - long, y1))
    trait(image, (x1 + long, y2), (x2 - long, y2))
    trait(image, (x1, y1 + long), (x1, y2 - long))
    trait(image, (x2, y1 + long), (x2, y2 - long))


def etiquette(image, texte, x, y):
    police = cv2.FONT_HERSHEY_DUPLEX
    (l, h), _ = cv2.getTextSize(texte, police, 0.45, 1)
    y = max(h + 8, y - 8)
    cv2.rectangle(image, (x, y - h - 6), (x + l + 14, y + 4), SOMBRE, -1)
    cv2.rectangle(image, (x, y - h - 6), (x + 3, y + 4), CYAN, -1)
    cv2.putText(image, texte, (x + 9, y - 1), police, 0.45, BLANC, 1, cv2.LINE_AA)


def dessiner(image, pistes, verrou=None):
    centre = (image.shape[1] // 2, image.shape[0] // 2)
    cible = None
    if pistes:
        milieux = {p["id"]: (int(p["cadre"][0] + p["cadre"][2]) // 2,
                             int(p["cadre"][1] + p["cadre"][3]) // 2) for p in pistes}
        if verrou not in milieux:
            verrou = min(milieux, key=lambda n: (milieux[n][0] - centre[0]) ** 2
                         + (milieux[n][1] - centre[1]) ** 2)
        cible = milieux[verrou]
    if pistes and AFFICHER_TRAIT:
        trait(image, centre, cible, SOMBRE, 3)
        trait(image, centre, cible)
        cv2.circle(image, cible, 7, CYAN, 1, cv2.LINE_AA)
        cv2.circle(image, cible, 2, BLANC, -1, cv2.LINE_AA)
    if pistes and AFFICHER_COORDONNEES:
        dx, dy = cible[0] - centre[0], cible[1] - centre[1]
        etiquette(image, "{:.0f} px  X{:+d}  Y{:+d}".format((dx * dx + dy * dy) ** 0.5, dx, dy),
                  (centre[0] + cible[0]) // 2, (centre[1] + cible[1]) // 2)
    for piste in pistes if AFFICHER_BOITES else []:
        x1, y1, x2, y2 = (int(v) for v in piste["cadre"])
        cadre_arrondi(image, x1, y1, x2, y2)
        etiquette(image, "PERSONNE {:02d}  {:.0%}".format(piste["id"], piste["score"]), x1, y1)
    if AFFICHER_TRAIT:
        cv2.circle(image, centre, 10, CYAN, 1, cv2.LINE_AA)
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            trait(image, (centre[0] + 6 * dx, centre[1] + 6 * dy), (centre[0] + 16 * dx, centre[1] + 16 * dy))
    return verrou, cible, centre


def detecter(model, frame, device, stabilisateur):
    resultat = model(frame, device=device, classes=[0], conf=SEUIL_MAINTIEN,
                     imgsz=TAILLE_ANALYSE, verbose=False)[0]
    boites = resultat.boxes
    detections = [c + [s] for c, s in zip(boites.xyxy.tolist(), boites.conf.tolist())]
    image = frame.copy()
    pistes = stabilisateur.mettre_a_jour(detections)
    stabilisateur.verrou, cible, centre = dessiner(image, pistes, stabilisateur.verrou)
    return image, cible, centre


# ─── Init ───
model = YOLO("yolo26m.engine", task="detect")
device = 0 if torch.cuda.is_available() else "cpu"

cap = cv2.VideoCapture(0, cv2.CAP_MSMF)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
cap.set(cv2.CAP_PROP_FPS, 60)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
for _ in range(5):
    cap.read()

t2 = TitanTwo()
stabilisateur = Stabilisateur()

# ─── État feedforward ───
prev_cible = None
prev_time = None
vx = 0.0
vy = 0.0
smooth_rx = 0.0
smooth_ry = 0.0
last_print = 0.0

# ─── Stats latence ───
lat_capture = 0.0
lat_infer = 0.0
lat_post = 0.0
lat_send = 0.0
lat_total = 0.0

while True:
    t0 = time.perf_counter()
    ret, frame = cap.read()
    if not ret:
        continue
    t1 = time.perf_counter()

    image, cible, centre = detecter(model, frame, device, stabilisateur)
    t2_ = time.perf_counter()

    # ─── Feedforward ───
    found = 0.0
    rx = 0.0
    ry = 0.0
    cible_pred = None

    if cible is not None:
        found = 1.0
        w = image.shape[1]
        h = image.shape[0]
        now = time.perf_counter()

        if prev_cible is not None and prev_time is not None:
            dt = now - prev_time
            if dt > 1e-4:
                raw_vx = (cible[0] - prev_cible[0]) / dt
                raw_vy = (cible[1] - prev_cible[1]) / dt

                if abs(raw_vx) < VEL_DEADZONE:
                    raw_vx = 0.0
                if abs(raw_vy) < VEL_DEADZONE:
                    raw_vy = 0.0

                raw_vx = max(-VEL_MAX_PX_S, min(VEL_MAX_PX_S, raw_vx))
                raw_vy = max(-VEL_MAX_PX_S, min(VEL_MAX_PX_S, raw_vy))

                vx = VEL_LISSAGE * vx + (1 - VEL_LISSAGE) * raw_vx
                vy = VEL_LISSAGE * vy + (1 - VEL_LISSAGE) * raw_vy

        prev_cible = cible
        prev_time = now

        cible_pred = (cible[0] + vx * DELTA_T, cible[1] + vy * DELTA_T)

        dx = (cible_pred[0] - centre[0]) / (w / 2)
        dy = (cible_pred[1] - centre[1]) / (h / 2)
        rx = max(-1.0, min(1.0, dx)) * MAX_STICK
        ry = max(-1.0, min(1.0, dy)) * MAX_STICK
    else:
        prev_cible = None
        prev_time = None
        vx = 0.0
        vy = 0.0

    smooth_rx = SMOOTH_STICK * smooth_rx + (1 - SMOOTH_STICK) * rx
    smooth_ry = SMOOTH_STICK * smooth_ry + (1 - SMOOTH_STICK) * ry

    t3 = time.perf_counter()
    t2.send(found, smooth_rx, smooth_ry)
    t4 = time.perf_counter()

    # ─── Stats ───
    lat_capture = (t1 - t0) * 1000
    lat_infer = (t2_ - t1) * 1000
    lat_post = (t3 - t2_) * 1000
    lat_send = (t4 - t3) * 1000
    lat_total = (t4 - t0) * 1000

    # ─── HUD ───
    cv2.putText(image,
                f"cap={lat_capture:.1f} inf={lat_infer:.1f} post={lat_post:.1f} send={lat_send:.1f} tot={lat_total:.1f}ms",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    cv2.putText(image,
                f"SEND f={found:.0f} rx={smooth_rx:+.1f} ry={smooth_ry:+.1f} vx={vx:+.0f} vy={vy:+.0f}",
                (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

    if cible_pred is not None:
        cv2.circle(image, (int(cible_pred[0]), int(cible_pred[1])), 6, (255, 0, 255), 2)
        cv2.line(image, (int(cible[0]), int(cible[1])),
                 (int(cible_pred[0]), int(cible_pred[1])), (255, 0, 255), 1)

    now = time.perf_counter()
    if now - last_print > 1.0:
        print(f"LAT cap={lat_capture:.1f} inf={lat_infer:.1f} post={lat_post:.1f} "
              f"send={lat_send:.1f} tot={lat_total:.1f}ms | "
              f"rx={smooth_rx:+.1f} ry={smooth_ry:+.1f} vx={vx:+.0f} vy={vy:+.0f}")
        last_print = now

    cv2.imshow("debug", image)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
t2.close()
cv2.destroyAllWindows()