"""Détection et suivi de personnes pour Gtuner IV (Computer Vision), en un seul fichier.

Affichage uniquement : aucune commande n'est envoyée. À charger depuis Gtuner IV.
Le fichier yolo26m.engine doit être dans le même dossier.
"""
import os
import time

import cv2
import torch
from ultralytics import YOLO

# Affichage : True = visible, False = masqué
AFFICHER_BOITES = True        # boîtes et étiquettes des personnes
AFFICHER_TRAIT = True         # trait, point cible et réticule central
AFFICHER_COORDONNEES = True   # distance, X et Y en pixels

SEUIL_APPARITION = 0.40  # score pour créer un cadre
SEUIL_MAINTIEN = 0.25    # score suffisant pour le conserver
IMAGES_GARDEES = 10      # environ 0,17 s à 60 fps sans détection
IMAGES_CONFIRMATION = 5  # détections consécutives avant d'afficher un cadre
TAILLE_ANALYSE = 1280    # pour un modèle .pt ; un .engine garde sa taille de conversion (1280x736)
LISSAGE = 0.6            # 1 = aucun lissage, plus bas = plus stable mais plus mou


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
        self.verrou = None  # numéro de la personne visée par le trait

    def mettre_a_jour(self, detections):
        """detections : liste de (x1, y1, x2, y2, score). Renvoie les pistes visibles."""
        libres = list(detections)
        # Les pistes vues le plus récemment choisissent en premier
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
        # Une piste non confirmée disparaît à la première image manquée
        self.pistes = [p for p in self.pistes
                       if p["manque"] <= (IMAGES_GARDEES if p["vues"] >= IMAGES_CONFIRMATION else 0)]
        for d in libres:
            deja_suivi = any(recouvrement(p["cadre"], d) > 0.5 for p in self.pistes)
            if d[4] >= SEUIL_APPARITION and not deja_suivi:
                self.pistes.append({"id": self.prochain, "cadre": list(d[:4]),
                                    "manque": 0, "vues": 1, "score": d[4]})
                self.prochain += 1
        return [p for p in self.pistes if p["vues"] >= IMAGES_CONFIRMATION]


# Couleurs en BGR
CYAN = (255, 230, 0)
SOMBRE = (60, 40, 0)
BLANC = (255, 255, 255)


def trait(image, p1, p2, couleur=CYAN, epaisseur=1):
    cv2.line(image, p1, p2, couleur, epaisseur, cv2.LINE_AA)


def cadre_arrondi(image, x1, y1, x2, y2):
    """Contour fin complet, avec des coins arrondis mis en valeur."""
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
    # Un seul trait, qui reste sur la même personne tant qu'elle est suivie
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
        # Distance en pixels : totale, puis horizontale (X) et verticale (Y, positive vers le bas)
        dx, dy = cible[0] - centre[0], cible[1] - centre[1]
        etiquette(image, "{:.0f} px  X{:+d}  Y{:+d}".format((dx * dx + dy * dy) ** 0.5, dx, dy),
                  (centre[0] + cible[0]) // 2, (centre[1] + cible[1]) // 2)
    for piste in pistes if AFFICHER_BOITES else []:
        x1, y1, x2, y2 = (int(v) for v in piste["cadre"])
        cadre_arrondi(image, x1, y1, x2, y2)
        etiquette(image, "PERSONNE {:02d}  {:.0%}".format(piste["id"], piste["score"]), x1, y1)
    # Réticule au centre de l'écran
    if AFFICHER_TRAIT:
        cv2.circle(image, centre, 10, CYAN, 1, cv2.LINE_AA)
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            trait(image, (centre[0] + 6 * dx, centre[1] + 6 * dy), (centre[0] + 16 * dx, centre[1] + 16 * dy))
    return verrou


def detecter(model, frame, device, stabilisateur):
    """Détecte les personnes et renvoie une copie de l'image avec les cadres stables."""
    resultat = model(frame, device=device, classes=[0], conf=SEUIL_MAINTIEN,
                     imgsz=TAILLE_ANALYSE, verbose=False)[0]
    boites = resultat.boxes
    detections = [c + [s] for c, s in zip(boites.xyxy.tolist(), boites.conf.tolist())]
    image = frame.copy()
    pistes = stabilisateur.mettre_a_jour(detections)
    stabilisateur.verrou = dessiner(image, pistes, stabilisateur.verrou)
    return image


class GCVWorker:
    def __init__(self, width, height):
        os.chdir(os.path.dirname(os.path.abspath(__file__)))
        self.device = 0 if torch.cuda.is_available() else "cpu"
        self.model = YOLO("yolo26m.engine", task="detect")
        self.stabilisateur = Stabilisateur()

    def process(self, frame):
        debut = time.perf_counter()
        image = detecter(self.model, frame, self.device, self.stabilisateur)
        duree = (time.perf_counter() - debut) * 1000
        materiel = "GPU" if self.device == 0 else "CPU"
        cv2.putText(image, "{} {:.0f} ms".format(materiel, duree), (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        return image, None
