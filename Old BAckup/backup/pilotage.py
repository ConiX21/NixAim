"""Pilotage partagé : suivi automatique, avec reprise en main à la manette.

Bouton de sécurité maintenu = le robot a le droit de rouler.
  stick au repos  -> automatique (suit la personne verrouillée)
  stick bougé     -> manuel immédiatement
  + bouton précision -> manuel ou auto à vitesse réduite
"""
import time

from robot import AXE_DIRECTION, AXE_VITESSE, BOUTON_SECURITE, VITESSE_MAX, zone_morte

BOUTON_PRECISION = 4    # L1/LB, à vérifier avec robot.py --test
VITESSE_PRECISION = 90  # sur 255
VITESSE_AUTO = 130
GAIN_VIRAGE = 0.6
HAUTEUR_VOULUE = 0.6    # s'arrête quand la personne occupe 60 % de la hauteur
REPRISE_AUTO = 1.0      # secondes de stick au repos avant le retour en automatique
CIBLE_PERIMEE = 0.3     # secondes sans nouvelle image : la cible est ignorée


def borne(v, mini=-1.0, maxi=1.0):
    return max(mini, min(maxi, v))


def mixer(avance, virage, vitesse):
    return int(borne(avance + virage) * vitesse), int(borne(avance - virage) * vitesse)


class Pilote:
    def __init__(self):
        self.dernier_manuel = 0.0

    def moteurs(self, manette, cible, maintenant=None):
        """cible : (erreur horizontale -1..1, hauteur 0..1, heure) ou None.

        Renvoie (gauche, droite, mode).
        """
        maintenant = time.monotonic() if maintenant is None else maintenant
        if not manette.get_button(BOUTON_SECURITE):
            return 0, 0, "ARRET"
        precision = manette.get_button(BOUTON_PRECISION)
        avance = -zone_morte(manette.get_axis(AXE_VITESSE))
        virage = zone_morte(manette.get_axis(AXE_DIRECTION))
        if avance or virage:
            self.dernier_manuel = maintenant
        if maintenant - self.dernier_manuel < REPRISE_AUTO:
            vitesse = VITESSE_PRECISION if precision else VITESSE_MAX
            return mixer(avance, virage, vitesse) + ("PRECISION" if precision else "MANUEL",)
        if cible is None or maintenant - cible[2] > CIBLE_PERIMEE:
            return 0, 0, "AUTO sans cible"
        # L'Arduino applique analogWrite(ENA, abs(vitesse)) ; le signe donne le sens de rotation.
        # Exemple : image de 1280 px de large, personne centrée à x = 960
        #   dx = 320, erreur = 0,5, virage = 0,6 x 0,5 x 130 = 39
        #   roue gauche +39, roue droite -39 : le robot tourne vers la droite
        #   (sans compter l'avance, ajoutée ci-dessous ; 90 au lieu de 130 en précision)
        # Si le robot ne démarre pas avec de si petites valeurs (fréquent avec les petits
        # moteurs), augmenter GAIN_VIRAGE ou VITESSE_AUTO.
        erreur, hauteur, _ = cible
        virage = 0.0 if abs(erreur) < 0.08 else borne(GAIN_VIRAGE * erreur)
        avance = borne((HAUTEUR_VOULUE - hauteur) * 2.5, 0.0, 1.0)  # ne recule jamais
        vitesse = VITESSE_PRECISION if precision else VITESSE_AUTO
        return mixer(avance, virage, vitesse) + ("AUTO",)
