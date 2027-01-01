# VectorAim : affichage et lecture d'écran

Ce guide couvre les réglages d'affichage, les messages à l'écran et la lecture de l'arme et des munitions.
La visée, le tir automatique, le recul et la détection des joueurs n'y sont pas décrits.

## Sommaire

- [Viseur](#viseur)
- [Informations à l'écran](#informations-à-lécran)
- [Message au changement d'arme](#message-au-changement-darme)
- [Polices des messages](#polices-des-messages)
- [Message RELOAD](#message-reload)
- [Lecture du nom de l'arme](#lecture-du-nom-de-larme)
- [Vues et raccourcis](#vues-et-raccourcis)

## Viseur

Onglet **Écran**, carte **Crosshair**.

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

## Message au changement d'arme

Onglet **Écran**, carte **Message au changement d'arme**.

![Réglages des messages](img/messages.png)

| Réglage | Effet |
|---|---|
| Afficher le message | Annonce l'arme quand vous en changez |
| Liste de position | Emplacement du message |
| Opacité | Transparence des messages |
| Couleur... | Couleur du texte |
| Tester le message | Affiche un exemple sur la vidéo |

## Polices des messages

La liste **Police du message** s'applique aux messages et au RELOAD.

Pour ajouter une police, copiez son fichier `.ttf` ou `.otf` dans `cpp\build\fonts`, puis relancez VectorAim.
Ce dossier n'est pas suivi par git : gardez une copie des fichiers ailleurs.

## Message RELOAD

Le compteur de munitions est lu à l'écran, juste au-dessus du nom de l'arme. Même carte que les messages.

| Réglage | Effet |
|---|---|
| Message RELOAD | Active l'indicateur |
| Seuil | Pourcentage du chargeur à partir duquel le message apparaît |
| Taille du RELOAD | Taille du texte en pixels |
| Hauteur du RELOAD | Distance depuis le haut de l'image (base 1080), texte centré |
| Tant que sous le seuil | Coché : reste affiché. Décoché : affiché 3 secondes |
| Faire clignoter, Rythme | Clignotement et durée de chaque phase en millisecondes |

La taille du chargeur est apprise en jeu : c'est le plus grand nombre vu pendant au moins une seconde avec
l'arme. Le message ne fonctionne donc qu'après un chargeur plein, et cette valeur est oubliée à la fermeture.

Si le compteur devient illisible (menu, chargeur vide), la dernière valeur lue est conservée.

## Lecture du nom de l'arme

Onglet **Armes**, carte **Lecture du nom**.

![Lecture du nom](img/lecture-nom.png)

1. Équipez une arme, hors menu.
2. Vérifiez la ligne **Texte lu**.
3. Si elle est fausse ou vide, cochez **Montrer la zone sur la vidéo** et ouvrez **Ajuster la zone** pour placer
   le cadre sur le nom de l'arme. Le compteur de munitions suit ce cadre.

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
