"""Détection et suivi de personnes pour Gtuner IV (Computer Vision), en un seul fichier.

Envoie (found, norm_x, norm_y, vel_x, vel_y) en big-endian (9 octets) dans gcvdata vers le GPC2.
Le verrouillage n'est envoyé que si la cible est dans le cercle central (la condition L2 reste dans tacking.gpc).
Le fichier yolo26m.engine doit être dans le même dossier.
"""
import os
import struct
import time

import cv2
import torch
from ultralytics import YOLO

# ─────────────────────────────────────────────────────────────
# Affichage — mets tout à False pour la vitesse MAX en jeu.
# ─────────────────────────────────────────────────────────────
AFFICHER_BOITES = True
AFFICHER_TRAIT = True
AFFICHER_COORDONNEES = True
AFFICHER_CERCLE = True
AFFICHER_GCV_DEBUG = True
AFFICHER_BOX_BRUTE = False

# Drapeau dérivé : si tout est False, on saute entièrement le dessin
_DESSIN_ACTIF = (AFFICHER_BOITES or AFFICHER_TRAIT or AFFICHER_COORDONNEES
                 or AFFICHER_CERCLE or AFFICHER_GCV_DEBUG or AFFICHER_BOX_BRUTE)

# Cercle de capture (FOV)
RAYON_CERCLE_RATIO = 0.14
REDUCTION_CERCLE_PX = 0

# Acquisition rapide + suivi réactif
RATIO_VISEE_Y = 0.42
SEUIL_APPARITION = 0.30
SEUIL_MAINTIEN = 0.18
IMAGES_GARDEES = 3
IMAGES_CONFIRMATION = 1

# ⚡ Taille d'analyse réduite : ~40 % plus rapide que 1280
TAILLE_ANALYSE = 960

# Lissage box stable MAIS point cible réactif
LISSAGE = 0.80
LISSAGE_CIBLE = 0.55

# Vitesse cible (pour prédiction GPC)
VITESSE_LISSAGE = 0.60
VITESSE_DEADZONE = 0.0008

# Garde-fous métier
RATIO_MIN_H_SUR_W = 0.50
AIRE_MIN_RATIO = 0.0008
EXCLURE_SKIN_3P = True

NORM_SCALE = 10000.0
GCV_STRUCT = struct.Struct(">Bhhhh")


def recouvrement(a, b):
    l = min(a[2], b[2]) - (a[0] if a[0] > b[0] else b[0])
    if l <= 0:
        return 0.0
    h = min(a[3], b[3]) - (a[1] if a[1] > b[1] else b[1])
    if h <= 0:
        return 0.0
    commun = l * h
    total = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - commun
    return commun / total if total > 0.0 else 0.0


class Stabilisateur:
    def __init__(self):
        self.pistes = []
        self.prochain = 1
        self.verrou = None

    def mettre_a_jour(self, detections):
        libres = list(detections)
        rv = recouvrement
        for piste in sorted(self.pistes, key=lambda p: p["manque"]):
            cadre = piste["cadre"]
            meilleure = None
            meilleur_score = 0.35
            for d in libres:
                s = rv(cadre, d)
                if s > meilleur_score:
                    meilleur_score = s
                    meilleure = d
            if meilleure is not None:
                libres.remove(meilleure)
                piste["cadre_brut"] = list(meilleure[:4])
                c0, c1, c2, c3 = cadre
                d0, d1, d2, d3 = meilleure[:4]
                nx0 = LISSAGE * c0 + (1 - LISSAGE) * d0
                ny0 = LISSAGE * c1 + (1 - LISSAGE) * d1
                nx2 = LISSAGE * c2 + (1 - LISSAGE) * d2
                ny2 = LISSAGE * c3 + (1 - LISSAGE) * d3
                piste["cadre"] = [nx0, ny0, nx2, ny2]

                # Point cible inliné (évite un appel de fonction par frame)
                cx_new = (nx0 + nx2) * 0.5
                cy_new = ny0 + (ny2 - ny0) * RATIO_VISEE_Y
                old_cx = piste["cx_lisse"]
                old_cy = piste["cy_lisse"]
                new_cx_l = LISSAGE_CIBLE * old_cx + (1 - LISSAGE_CIBLE) * cx_new
                new_cy_l = LISSAGE_CIBLE * old_cy + (1 - LISSAGE_CIBLE) * cy_new
                piste["cx_lisse"] = new_cx_l
                piste["cy_lisse"] = new_cy_l

                dx_l = new_cx_l - old_cx
                dy_l = new_cy_l - old_cy
                if -VITESSE_DEADZONE < dx_l < VITESSE_DEADZONE:
                    dx_l = 0.0
                if -VITESSE_DEADZONE < dy_l < VITESSE_DEADZONE:
                    dy_l = 0.0
                piste["vx"] = VITESSE_LISSAGE * piste["vx"] + (1 - VITESSE_LISSAGE) * dx_l
                piste["vy"] = VITESSE_LISSAGE * piste["vy"] + (1 - VITESSE_LISSAGE) * dy_l

                piste["manque"] = 0
                piste["vues"] += 1
                piste["score"] = meilleure[4]
            else:
                piste["manque"] += 1
                piste["vx"] *= 0.6
                piste["vy"] *= 0.6

        self.pistes = [p for p in self.pistes
                       if p["manque"] <= (IMAGES_GARDEES if p["vues"] >= IMAGES_CONFIRMATION else 0)]

        for d in libres:
            if d[4] < SEUIL_APPARITION:
                continue
            deja = False
            for p in self.pistes:
                if rv(p["cadre"], d) > 0.45:
                    deja = True
                    break
            if deja:
                continue
            x1, y1, x2, y2 = d[0], d[1], d[2], d[3]
            cx0 = (x1 + x2) * 0.5
            cy0 = y1 + (y2 - y1) * RATIO_VISEE_Y
            self.pistes.append({
                "id": self.prochain,
                "cadre": [x1, y1, x2, y2],
                "cadre_brut": [x1, y1, x2, y2],
                "cx_lisse": cx0,
                "cy_lisse": cy0,
                "vx": 0.0,
                "vy": 0.0,
                "manque": 0,
                "vues": 1,
                "score": d[4],
            })
            self.prochain += 1

        if IMAGES_CONFIRMATION <= 1:
            return self.pistes
        return [p for p in self.pistes if p["vues"] >= IMAGES_CONFIRMATION]


CYAN = (255, 230, 0)
SOMBRE = (60, 40, 0)
BLANC = (255, 255, 255)
ORANGE = (0, 128, 255)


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


def dessiner_et_calculer(image, pistes, verrou=None):
    h, w = image.shape[:2]
    centre = (w >> 1, h >> 1)
    rayon_px = max(20, int(w * RAYON_CERCLE_RATIO) - REDUCTION_CERCLE_PX)
    rayon_sq = rayon_px * rayon_px
    vecteur = (0, 0, 0, 0, 0)

    if _DESSIN_ACTIF:
        if AFFICHER_CERCLE:
            cv2.circle(image, centre, rayon_px, CYAN, 1, cv2.LINE_AA)
        if AFFICHER_BOITES:
            for piste in pistes:
                if AFFICHER_BOX_BRUTE:
                    bx1, by1, bx2, by2 = (int(v) for v in piste["cadre_brut"])
                    cv2.rectangle(image, (bx1, by1), (bx2, by2), ORANGE, 1)
                x1, y1, x2, y2 = (int(v) for v in piste["cadre"])
                cadre_arrondi(image, x1, y1, x2, y2)
                etiquette(image, "PERSONNE {:02d}  {:.0%}".format(piste["id"], piste["score"]), x1, y1)

    if pistes:
        points = {}
        hw = w * 0.5
        hh = h * 0.5
        for p in pistes:
            cx = int(p["cx_lisse"])
            cy = int(p["cy_lisse"])
            dist_sq = (cx - centre[0]) ** 2 + (cy - centre[1]) ** 2
            if dist_sq <= rayon_sq:
                points[p["id"]] = (cx, cy, dist_sq)

        if points:
            verrou = min(points, key=lambda n: points[n][2])
            piste_cible = next(p for p in pistes if p["id"] == verrou)
            cible = (points[verrou][0], points[verrou][1])

            dx = cible[0] - centre[0]
            dy = cible[1] - centre[1]
            nx = dx / hw if hw > 1.0 else 0.0
            ny = dy / hh if hh > 1.0 else 0.0
            nx = -1.0 if nx < -1.0 else (1.0 if nx > 1.0 else nx)
            ny = -1.0 if ny < -1.0 else (1.0 if ny > 1.0 else ny)
            vx_norm = piste_cible["vx"] / hw if hw > 1.0 else 0.0
            vy_norm = piste_cible["vy"] / hh if hh > 1.0 else 0.0
            vx_norm = -1.0 if vx_norm < -1.0 else (1.0 if vx_norm > 1.0 else vx_norm)
            vy_norm = -1.0 if vy_norm < -1.0 else (1.0 if vy_norm > 1.0 else vy_norm)

            vecteur = (
                1,
                int(nx * NORM_SCALE),
                int(ny * NORM_SCALE),
                int(vx_norm * NORM_SCALE),
                int(vy_norm * NORM_SCALE),
            )

            if _DESSIN_ACTIF:
                if AFFICHER_TRAIT:
                    trait(image, centre, cible, SOMBRE, 3)
                    trait(image, centre, cible)
                    cv2.circle(image, cible, 7, CYAN, 1, cv2.LINE_AA)
                    cv2.circle(image, cible, 2, BLANC, -1, cv2.LINE_AA)
                if AFFICHER_COORDONNEES:
                    etiquette(image, "{:.0f} px  X{:+d}  Y{:+d}".format((dx * dx + dy * dy) ** 0.5, dx, dy),
                              (centre[0] + cible[0]) >> 1, (centre[1] + cible[1]) >> 1)
        else:
            verrou = None

    if _DESSIN_ACTIF and AFFICHER_TRAIT:
        cv2.circle(image, centre, 10, CYAN, 1, cv2.LINE_AA)
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            trait(image, (centre[0] + 6 * dx, centre[1] + 6 * dy), (centre[0] + 16 * dx, centre[1] + 16 * dy))

    return verrou, vecteur


class GCVWorker:
    def __init__(self, width, height):
        os.chdir(os.path.dirname(os.path.abspath(__file__)))
        use_gpu = torch.cuda.is_available()
        self.device = 0 if use_gpu else "cpu"
        self.model = YOLO("yolo26m.engine", task="detect")
        if use_gpu:
            # ⚡ FP16 sur GPU : gain typique 20-40 % sur un .pt, neutre sur .engine
            try:
                self.model.model.half()
            except Exception:
                pass
        self.stabilisateur = Stabilisateur()
        self.gcvdata = bytearray(GCV_STRUCT.size)
        self.materiel = "GPU" if use_gpu else "CPU"

    def process(self, frame):
        debut = time.perf_counter()

        # Détection
        resultat = self.model(frame, device=self.device, classes=[0],
                              conf=SEUIL_MAINTIEN, imgsz=TAILLE_ANALYSE,
                              verbose=False)[0]
        boites = resultat.boxes

        # Filtrage inline (évite un appel de fonction par détection)
        h, w = frame.shape[:2]
        hw = w * 0.5
        hh = h * 0.5
        a_min = AIRE_MIN_RATIO * (w * h)
        y92 = h * 0.92
        y72 = h * 0.72
        x35 = w * 0.35
        x70 = w * 0.70
        x42 = w * 0.42
        detections = []
        for box, conf in zip(boites.xyxy.tolist(), boites.conf.tolist()):
            x1, y1, x2, y2 = box[0], box[1], box[2], box[3]
            bw = x2 - x1
            if bw < 1.0:
                bw = 1.0
            bh = y2 - y1
            if bh < 1.0:
                bh = 1.0
            if bh / bw < RATIO_MIN_H_SUR_W:
                continue
            if bw * bh < a_min:
                continue
            if y2 > y92 and (x1 < x35 or x2 > x70):
                continue
            if EXCLURE_SKIN_3P and x2 < x42 and y2 > y72 and (bw * bh) > 0.04 * (w * h):
                continue
            detections.append([x1, y1, x2, y2, conf])

        pistes = self.stabilisateur.mettre_a_jour(detections)
        self.stabilisateur.verrou, (found, rx, ry, vx, vy) = \
            dessiner_et_calculer(frame, pistes, self.stabilisateur.verrou)

        if _DESSIN_ACTIF and AFFICHER_GCV_DEBUG:
            duree = (time.perf_counter() - debut) * 1000.0
            cv2.putText(frame, "{} {:.0f} ms".format(self.materiel, duree), (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.putText(frame, "GCV f={} x={} y={} vx={} vy={}".format(found, rx, ry, vx, vy),
                        (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)

        GCV_STRUCT.pack_into(self.gcvdata, 0, found, rx, ry, vx, vy)
        return frame, self.gcvdata