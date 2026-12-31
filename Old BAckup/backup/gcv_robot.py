"""Version Gtuner IV (Computer Vision) : Gtuner fournit l'image, ce script fait le reste.

Ne pas lancer avec "py" : charger ce fichier depuis Gtuner IV.
Il doit rester dans le même dossier que robot.py.
"""
import os
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pygame
import serial
import torch
from ultralytics import YOLO

from suivi import Stabilisateur, detecter
from pilotage import Pilote  # règle aussi la lecture de la manette en arrière-plan

PILOTAGE = False  # mettre True quand la manette et l'Arduino seront branchés
PORT = "COM3"  # port de l'Arduino, à adapter


class GCVWorker:
    def __init__(self, width, height):
        os.chdir(os.path.dirname(os.path.abspath(__file__)))
        self.device = 0 if torch.cuda.is_available() else "cpu"
        self.model = YOLO("yolo26m.engine", task="detect")
        self.stabilisateur = Stabilisateur()
        self.etat = ""
        self.cible = None
        self.actif = True
        self.pilote = threading.Thread(target=self.piloter, daemon=True)
        if PILOTAGE:
            self.pilote.start()

    def piloter(self):
        """Manette vers Arduino, indépendamment de la cadence vidéo."""
        arduino = None
        try:
            pygame.init()
            manette = pygame.joystick.Joystick(0)
            arduino = serial.Serial(PORT, 115200, timeout=0.1, write_timeout=0.5)
            time.sleep(2)  # l'Arduino redémarre à l'ouverture du port
            pilote = Pilote()
            while self.actif:
                pygame.event.pump()
                if pygame.joystick.get_count() == 0:
                    raise RuntimeError("manette deconnectee")
                gauche, droite, mode = pilote.moteurs(manette, self.cible)
                arduino.write("M,{},{}\n".format(gauche, droite).encode())
                self.etat = "{} {} {}".format(mode, gauche, droite)
                time.sleep(0.05)
        except Exception as erreur:
            self.etat = "ERREUR {}".format(erreur)
        finally:
            if arduino:
                arduino.write(b"M,0,0\n")
                arduino.close()

    def process(self, frame):
        import cv2

        debut = time.perf_counter()
        image = detecter(self.model, frame, self.device, self.stabilisateur)
        duree = (time.perf_counter() - debut) * 1000
        cible = None
        for piste in self.stabilisateur.pistes:
            # manque == 0 : vue sur cette image, pas seulement gardée en mémoire
            if piste["id"] == self.stabilisateur.verrou and piste["manque"] == 0:
                x1, y1, x2, y2 = piste["cadre"]
                haut, large = frame.shape[:2]
                cible = ((x1 + x2) / large - 1, (y2 - y1) / haut, time.monotonic())
        self.cible = cible
        materiel = "GPU" if self.device == 0 else "CPU"
        cv2.putText(image, "{} {:.0f} ms {}".format(materiel, duree, self.etat), (10, 30),cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        return image, None  # None : rien à envoyer à un Titan Two

    def __del__(self):
        self.actif = False
        if PILOTAGE:
            self.pilote.join(timeout=2)
