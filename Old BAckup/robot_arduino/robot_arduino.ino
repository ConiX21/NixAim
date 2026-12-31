// Reçoit "M,gauche,droite\n" (-255 à 255) et pilote deux moteurs via un L298N.
// Retirer les cavaliers ENA et ENB du L298N pour régler la vitesse.

const int ENA = 5, IN1 = 7, IN2 = 8;    // moteur gauche
const int ENB = 6, IN3 = 9, IN4 = 10;   // moteur droit
const unsigned long DELAI_SECURITE = 300;  // ms sans ordre avant arrêt

char ligne[24];
byte longueur = 0;
unsigned long dernierOrdre = 0;

void moteur(int en, int a, int b, int vitesse) {
  vitesse = constrain(vitesse, -255, 255);
  digitalWrite(a, vitesse > 0);
  digitalWrite(b, vitesse < 0);
  analogWrite(en, abs(vitesse));
}

void rouler(int gauche, int droite) {
  moteur(ENA, IN1, IN2, gauche);
  moteur(ENB, IN3, IN4, droite);
}

void setup() {
  const int broches[] = {ENA, IN1, IN2, ENB, IN3, IN4};
  for (int broche : broches) pinMode(broche, OUTPUT);
  rouler(0, 0);
  Serial.begin(115200);
}

void loop() {
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n') {
      ligne[longueur] = '\0';
      int gauche, droite;
      if (sscanf(ligne, "M,%d,%d", &gauche, &droite) == 2) {
        rouler(gauche, droite);
        dernierOrdre = millis();
      }
      longueur = 0;
    } else if (longueur < sizeof(ligne) - 1) {
      ligne[longueur++] = c;
    }
  }
  // Arrêt si le PC ne parle plus (câble débranché, programme fermé)
  if (millis() - dernierOrdre > DELAI_SECURITE) rouler(0, 0);
}
