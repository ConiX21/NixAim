# VectorAim : affichage et lecture d'écran

Ce guide couvre les réglages d'affichage, les messages à l'écran et la lecture de l'arme et des munitions.
La visée, le tir automatique, le recul et la détection des joueurs n'y sont pas décrits.

## Sommaire

- [Viseur](#viseur)
- [Informations à l'écran](#informations-à-lécran)
- [Style des messages](#style-des-messages)
- [Message d'arme](#message-darme)
- [Message RELOAD](#message-reload)
- [Lecture à l'écran](#lecture-à-lécran)
- [Vues et raccourcis](#vues-et-raccourcis)

## Viseur

Onglet **Écran**, carte **Viseur**.

![Réglages du viseur](img/viseur.png)

| Réglage | Effet |
|---|---|
| Interrupteur du titre | Affiche ou masque le viseur |
| Style | Forme du viseur |
| Couleur | Pastilles prédéfinies, ou « ... » pour une couleur libre |
| Taille | Taille en pixels |
| Épaisseur du trait | Épaisseur en pixels |

## Informations à l'écran

Onglet **Écran**, carte **Informations**. La touche **H** affiche ou masque ce bloc.

![Réglages des informations](img/informations.png)

| Réglage | Effet |
|---|---|
| Afficher les FPS | Images par seconde de l'affichage |
| Afficher la vitesse cam | Images par seconde reçues de la carte d'acquisition |
| Position à l'écran | Coin ou bord où placer le bloc |
| Couleur, Taille du texte | Apparence du bloc |

## Style des messages

Onglet **Écran**, carte **Style des messages**. Ces réglages valent pour le message d'arme, les consignes et le RELOAD.

![Style des messages](img/style-messages.png)

| Réglage | Effet |
|---|---|
| Police | Police du texte |
| Opacité | Transparence |
| Couleur... | Couleur du texte |
| Tester | Affiche un exemple sur la vidéo |

Pour ajouter une police, copiez son fichier `.ttf` ou `.otf` dans `cpp\build\fonts`, puis relancez VectorAim.
Ce dossier n'est pas suivi par git : gardez une copie des fichiers ailleurs.

## Message d'arme

Carte **Message d'arme**. L'interrupteur du titre annonce l'arme quand vous en changez ; la liste choisit
l'emplacement du message.

![Message d'arme](img/message-arme.png)

## Message RELOAD

Carte **RELOAD**, activée par l'interrupteur du titre. Il s'affiche indépendamment des autres messages.

![Réglages du RELOAD](img/reload.png)

| Réglage | Effet |
|---|---|
| Seuil | Pourcentage du chargeur à partir duquel le message apparaît |
| Taille | Taille du texte en pixels |
| Hauteur | Distance depuis le haut de l'image (base 1080), texte centré |
| Tant que sous le seuil | Coché : reste affiché. Décoché : affiché 3 secondes |
| Faire clignoter, Rythme | Clignotement et durée de chaque phase en millisecondes |
| Signal sonore | Un son au moment où le seuil est atteint : bip, double bip ou alarme, avec volume |
| Oublier les tailles de chargeur | Efface les tailles apprises |

La taille du chargeur est apprise en jeu : c'est le plus grand nombre vu pendant au moins une seconde avec
l'arme. Elle est mémorisée pour les armes enregistrées. Si le message se déclenche au mauvais moment, utilisez
**Oublier les tailles de chargeur**, puis rechargez.

Si le compteur devient illisible (menu, chargeur vide), la dernière valeur lue est conservée.

## Lecture à l'écran

Onglet **Armes**, carte **Lecture à l'écran**.

![Lecture à l'écran](img/lecture-nom.png)

1. Équipez une arme, hors menu.
2. Vérifiez les lignes **Nom lu** et **Munitions lues**.
3. Si elles sont fausses ou vides, cochez **Montrer la zone sur la vidéo** et ouvrez **Ajuster la zone** pour
   placer le cadre sur le nom de l'arme. Le compteur de munitions suit ce cadre.

**Mode Stand de tir** : le stand de tir et le jeu normal gardent chacun leur zone. Activez l'interrupteur au
stand puis réglez la zone ; désactivez-le en partie pour retrouver l'autre.

Sur un fond très clair, la lecture peut échouer : l'arme précédente reste alors sélectionnée.

## Vues et raccourcis

| Touche | Action |
|---|---|
| 1 | Jeu, réglages et journaux |
| 2 | Jeu et réglages |
| 3 | Jeu seul |
| 4 | Plein écran |
| F | Bascule le plein écran |
| H | Affiche ou masque les informations |
| V | Active ou désactive la synchronisation verticale |
| Q | Quitte l'application |
| Échap | Ferme l'image de test si elle est affichée, sinon quitte |
