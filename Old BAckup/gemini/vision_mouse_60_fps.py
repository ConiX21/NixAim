"""Détection et suivi de personnes pour Gtuner IV (Computer Vision), en un seul fichier.

Envoie (found, norm_x, norm_y) en big-endian (5 octets) dans gcvdata vers le GPC2.
Le verrouillage n'est envoyé que si la cible est dans le cercle central (la condition L2 reste dans tacking.gpc).
Le fichier yolo26m.engine doit être dans le même dossier.
"""
import os
import struct
import time

import cv2
import torch
from ultralytics import YOLO

# Affichage : True = visible, False = masqué
AFFICHER_BOITES = True        # boîtes et étiquettes des personnes
AFFICHER_TRAIT = True         # trait, point cible et réticule central
AFFICHER_COORDONNEES = True   # distance, X et Y en pixels
AFFICHER_CERCLE = True        # cercle de capture (FOV) autour du centre
AFFICHER_GCV_DEBUG = True     # affiche found / rx / ry envoyés

# Cercle de capture (FOV)
RAYON_CERCLE_RATIO = 0.14     # 0.12-0.16 pour garder l'acquisition sans engloutir les bords
REDUCTION_CERCLE_PX = 0

# Acquisition rapide + suivi réactif
RATIO_VISEE_Y = 0.42          # 0.50 = centre boîte, 0.40-0.45 = haut du torse / épaules
SEUIL_APPARITION = 0.30       # compromis cibles lointaines vs faux positifs
SEUIL_MAINTIEN = 0.18         # score suffisant pour conserver la piste une fois verrouillée
IMAGES_GARDEES = 3            # frames manquées tolérées avant purge
IMAGES_CONFIRMATION = 1       # sortie immédiate dès la 1re détection
TAILLE_ANALYSE = 1280         # pour un modèle .pt ; un .engine garde sa taille de conversion
LISSAGE = 0.88                # plus élevé = moins de retard d'acquisition

# Garde-fous métier (anti-cadavres couchés / mort / main / skin 3e personne)
RATIO_MIN_H_SUR_W = 0.50      # tolère joueurs accroupis, de profil ou éloignés
AIRE_MIN_RATIO = 0.0008       # garde les cibles à 20-40 m
COUPER_SUR_MORT_OU_NOIR = True
EXCLURE_SKIN_3P = True        # aide en vue 3e personne (ex. Fortnite)

NORM_SCALE = 10000.0
GCV_STRUCT = struct.Struct(">Bhh")


def recouvrement(a, b):
    l = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    commun = l * h
    total = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - commun
    return commun / total if total > 0 else 0.0


def est_ecran_mort_ou_noir(frame):
    if not COUPER_SUR_MORT_OU_NOIR or frame is None or frame.size == 0:
        return False
    petit = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
    gris = cv2.cvtColor(petit, cv2.COLOR_BGR2GRAY)
    if float(gris.mean()) < 15.0 and float(gris.std()) < 16.0:
        return True
    bande_bas = gris[int(90 * 0.82) : int(90 * 0.96), int(160 * 0.30) : int(160 * 0.75)]
    if bande_bas.size > 0 and float((bande_bas > 205).mean()) > 0.14:
        return True
    return False


def boite_valide(box, frame_shape):
    h, w = frame_shape[:2]
    x1, y1, x2, y2 = box[:4]
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    if (bh / bw) < RATIO_MIN_H_SUR_W:
        return False
    if (bw * bh) / float(max(1, w * h)) < AIRE_MIN_RATIO:
        return False
    # Écarte la main / l'arme en bas à gauche et à droite
    if y2 > h * 0.92 and (x1 < w * 0.35 or x2 > w * 0.70):
        return False
    # En 3e personne, évite de verrouiller son propre personnage collé en bas à gauche
    if EXCLURE_SKIN_3P and x2 < w * 0.42 and y2 > h * 0.72 and (bw * bh) / float(max(1, w * h)) > 0.04:
        return False
    return True


class Stabilisateur:
    def __init__(self):
        self.pistes = []
        self.prochain = 1
        self.verrou = None

    def mettre_a_jour(self, detections):
        libres = list(detections)
        for piste in sorted(self.pistes, key=lambda p: p["manque"]):
            meilleure = max(libres, key=lambda d: recouvrement(piste["cadre"], d), default=None)
            if meilleure is not None and recouvrement(piste["cadre"], meilleure) > 0.25:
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
            deja_suivi = any(recouvrement(p["cadre"], d) > 0.45 for p in self.pistes)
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


def dessiner_et_calculer(image, pistes, verrou=None):
    h, w = image.shape[:2]
    centre = (w // 2, h // 2)
    rayon_px = max(20, int(w * RAYON_CERCLE_RATIO) - REDUCTION_CERCLE_PX)
    rayon_sq = rayon_px * rayon_px
    vecteur = (0, 0, 0)

    if AFFICHER_CERCLE:
        cv2.circle(image, centre, rayon_px, CYAN, 1, cv2.LINE_AA)

    for piste in pistes if AFFICHER_BOITES else []:
        x1, y1, x2, y2 = (int(v) for v in piste["cadre"])
        cadre_arrondi(image, x1, y1, x2, y2)
        etiquette(image, "PERSONNE {:02d}  {:.0%}".format(piste["id"], piste["score"]), x1, y1)

    if pistes:
        points = {}
        for p in pistes:
            x1, y1, x2, y2 = p["cadre"]
            cx = int((x1 + x2) * 0.5)
            cy = int(y1 + (y2 - y1) * RATIO_VISEE_Y)
            dist_sq = (cx - centre[0]) ** 2 + (cy - centre[1]) ** 2
            if dist_sq <= rayon_sq:
                points[p["id"]] = (cx, cy, dist_sq)

        if points:
            verrou = min(points, key=lambda n: points[n][2])
            cible = (points[verrou][0], points[verrou][1])

            dx = cible[0] - centre[0]
            dy = cible[1] - centre[1]
            nx = max(-1.0, min(1.0, dx / max(1.0, w * 0.5)))
            ny = max(-1.0, min(1.0, dy / max(1.0, h * 0.5)))
            vecteur = (
                1,
                int(max(-NORM_SCALE, min(NORM_SCALE, round(nx * NORM_SCALE)))),
                int(max(-NORM_SCALE, min(NORM_SCALE, round(ny * NORM_SCALE)))),
            )

            if AFFICHER_TRAIT:
                trait(image, centre, cible, SOMBRE, 3)
                trait(image, centre, cible)
                cv2.circle(image, cible, 7, CYAN, 1, cv2.LINE_AA)
                cv2.circle(image, cible, 2, BLANC, -1, cv2.LINE_AA)

            if AFFICHER_COORDONNEES:
                etiquette(image, "{:.0f} px  X{:+d}  Y{:+d}".format((dx * dx + dy * dy) ** 0.5, dx, dy),
                          (centre[0] + cible[0]) // 2, (centre[1] + cible[1]) // 2)
        else:
            verrou = None

    if AFFICHER_TRAIT:
        cv2.circle(image, centre, 10, CYAN, 1, cv2.LINE_AA)
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            trait(image, (centre[0] + 6 * dx, centre[1] + 6 * dy), (centre[0] + 16 * dx, centre[1] + 16 * dy))

    return verrou, vecteur


def detecter(model, frame, device, stabilisateur):
    image = frame.copy()
    if est_ecran_mort_ou_noir(frame):
        stabilisateur.pistes.clear()
        stabilisateur.verrou = None
        dessiner_et_calculer(image, [], None)
        return image, (0, 0, 0)

    resultat = model(frame, device=device, classes=[0], conf=SEUIL_MAINTIEN,
                     imgsz=TAILLE_ANALYSE, verbose=False)[0]
    boites = resultat.boxes
    detections = [
        c + [s]
        for c, s in zip(boites.xyxy.tolist(), boites.conf.tolist())
        if boite_valide(c, frame.shape)
    ]
    pistes = stabilisateur.mettre_a_jour(detections)
    stabilisateur.verrou, vecteur = dessiner_et_calculer(image, pistes, stabilisateur.verrou)
    return image, vecteur


class GCVWorker:
    def __init__(self, width, height):
        os.chdir(os.path.dirname(os.path.abspath(__file__)))
        self.device = 0 if torch.cuda.is_available() else "cpu"
        self.model = YOLO("yolo26m.engine", task="detect")
        self.stabilisateur = Stabilisateur()
        self.gcvdata = bytearray(GCV_STRUCT.size)

    def process(self, frame):
        debut = time.perf_counter()
        image, (found, rx, ry) = detecter(self.model, frame, self.device, self.stabilisateur)
        duree = (time.perf_counter() - debut) * 1000
        materiel = "GPU" if self.device == 0 else "CPU"
        cv2.putText(image, "{} {:.0f} ms".format(materiel, duree), (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        if AFFICHER_GCV_DEBUG:
            cv2.putText(image, "GCV f={} x={} y={}".format(found, rx, ry), (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
        GCV_STRUCT.pack_into(self.gcvdata, 0, found, rx, ry)
        return image, self.gcvdata