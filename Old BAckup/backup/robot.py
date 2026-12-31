"""Pilotage d'un robot Arduino à la manette, avec détection YOLO.

  py -3.8 robot.py --test                     affiche les axes et boutons de la manette
  py -3.8 robot.py --port COM3                pilote le robot, avec la vision
  py -3.8 robot.py --port COM3 --no-vision    pilote le robot seul
"""
import argparse
import os
import threading
import time

# Continuer à lire la manette quand la fenêtre n'a pas le focus
os.environ["SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS"] = "1"
import pygame

# À ajuster d'après la sortie de --test
AXE_DIRECTION = 0    # stick gauche, horizontal
AXE_VITESSE = 1      # stick gauche, vertical
BOUTON_SECURITE = 5  # à maintenir pour que le robot roule
ZONE_MORTE = 0.12
VITESSE_MAX = 180    # sur 255


class Vision(threading.Thread):
    """Capture et détection dans un thread séparé, pour ne pas ralentir le pilotage."""

    def __init__(self, camera):
        super().__init__(daemon=True)
        import cv2
        import torch
        from ultralytics import YOLO
        from suivi import Stabilisateur, detecter

        self.detecter = detecter

        self.device = 0 if torch.cuda.is_available() else "cpu"
        print("Vision sur", torch.cuda.get_device_name(0) if self.device == 0 else "CPU")
        self.model = YOLO("yolo26m.engine", task="detect")  # modèle converti en TensorRT
        self.cap = cv2.VideoCapture(camera, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            raise SystemExit("Caméra introuvable")
        self.image = None
        self.stabilisateur = Stabilisateur()
        self.actif = True

    def run(self):
        while self.actif:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.05)
                continue
            self.image = self.detecter(self.model, frame, self.device, self.stabilisateur)
        self.cap.release()


def zone_morte(v):
    return 0.0 if abs(v) < ZONE_MORTE else v


def moteurs(manette):
    if not manette.get_button(BOUTON_SECURITE):
        return 0, 0
    avance = -zone_morte(manette.get_axis(AXE_VITESSE))
    virage = zone_morte(manette.get_axis(AXE_DIRECTION))
    gauche = max(-1.0, min(1.0, avance + virage))
    droite = max(-1.0, min(1.0, avance - virage))
    return int(gauche * VITESSE_MAX), int(droite * VITESSE_MAX)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", help="port de l'Arduino, par exemple COM3")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--no-vision", action="store_true")
    p.add_argument("--test", action="store_true")
    args = p.parse_args()
    if not args.test and not args.port:
        p.error("indique --port COMx (ou utilise --test)")

    pygame.init()
    if pygame.joystick.get_count() == 0:
        raise SystemExit("Aucune manette détectée")
    manette = pygame.joystick.Joystick(0)
    print("Manette :", manette.get_name())

    if args.test:
        while True:
            pygame.event.pump()
            axes = [round(manette.get_axis(i), 2) for i in range(manette.get_numaxes())]
            boutons = [i for i in range(manette.get_numbuttons()) if manette.get_button(i)]
            print("axes", axes, "boutons", boutons)
            time.sleep(0.3)

    import serial

    arduino = serial.Serial(args.port, 115200, timeout=0.1, write_timeout=0.5)
    time.sleep(2)  # l'Arduino redémarre à l'ouverture du port

    vision = None
    try:
        if not args.no_vision:
            import cv2

            vision = Vision(args.camera)
            vision.start()
        print("Ctrl+C pour quitter (ou q dans la fenêtre vidéo)")
        while True:
            pygame.event.pump()
            if pygame.joystick.get_count() == 0:
                print("Manette déconnectée")
                break
            gauche, droite = moteurs(manette)
            arduino.write("M,{},{}\n".format(gauche, droite).encode())
            if vision and vision.image is not None:
                cv2.imshow("Robot", vision.image)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            time.sleep(0.05)
    except KeyboardInterrupt:
        pass
    finally:
        arduino.write(b"M,0,0\n")
        arduino.close()
        if vision:
            vision.actif = False
            vision.join(timeout=2)


if __name__ == "__main__":
    main()
