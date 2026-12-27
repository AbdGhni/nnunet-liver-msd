# Validation croisée sur 20 patients, fixée avant de lancer

## Pourquoi
Le premier résultat repose sur 4 patients, et deux exécutions identiques donnaient des Dice de tumeur de 0,525 et 0,472. Les prédictions n'avaient pas été conservées.

## Questions
1. Que valent les prédictions de ce modèle très court sur 20 patients au lieu de 4 ?
2. De combien une moyenne calculée sur 4 patients peut-elle s'écarter de celle des 20 ?
3. Combien de lésions sont trouvées, et combien de fausses lésions sont tracées ? Le Dice ne le dit pas.

L'étude est descriptive : aucun autre modèle n'est comparé, aucun seuil de réussite n'est posé.

## Ce qui est fait
Mêmes 20 scanners et mêmes réglages que le premier résultat : nnU-Net v2 (version 2.9.0, celle disponible le jour du premier résultat, qui ne l'avait pas notée), configuration 2D, `nnUNetTrainer_20epochs`. Les cinq plis créés par nnU-Net sont entraînés (16 patients pour l'entraînement, 4 pour la validation), donc chaque patient est prédit une fois par un modèle qui ne l'a pas vu à l'entraînement (la planification de nnU-Net, elle, utilise les 20 scanners, comme d'habitude avec cet outil). Point de contrôle final, aucun choix d'époque ni de réglage. Le pli 0 reprend les 4 patients du premier résultat. Une seule exécution par pli. Les résultats de deux exécutions du pli 0 étaient connus avant d'écrire ce protocole.

## Mesures, par patient, sur le volume entier
- **Foie** : Dice du foie entier (étiquettes foie et tumeur réunies). Le Dice de l'étiquette « foie » seule est aussi donné, pour comparer au premier résultat.
- **Tumeur** : Dice, chez les patients qui ont une tumeur annotée. Prédiction vide : Dice 0. Chez les patients sans tumeur annotée, le Dice n'a pas de sens : on donne le volume de tumeur prédit à tort, en mL.
- **Lésions** : composantes connexes en 3D (26 voisins) d'au moins 0,1 mL. Une lésion annotée est trouvée si au moins 10 % de ses voxels sont prédits « tumeur ». Une lésion prédite est fausse si elle ne touche aucun voxel de tumeur annotée. Résultat par diamètre équivalent : moins de 10 mm (de 5,8 à 10 mm, vu le seuil de 0,1 mL), 10 à 20 mm, 20 mm et plus.

Moyennes avec intervalle à 95 % par rééchantillonnage des patients (10 000 tirages, graine 0). Médianes et valeurs par patient publiées.

## Question 2
On calcule la moyenne sur toutes les combinaisons de 4 patients parmi les 20 (4 845) et on donne l'étendue centrale à 95 %. Pour la tumeur, la moyenne porte sur les patients du groupe qui ont une tumeur annotée ; un groupe qui n'en a aucun est compté à part. On situe le pli 0 dans cette distribution. L'étendue décrit l'écart à la moyenne de ces 20 patients, pas l'incertitude sur une population plus large.

## Cas montrés dans le portfolio
Patients avec tumeur annotée, classés par Dice de tumeur (puis identifiant) : rangs les plus proches des centiles 5, 50 et 95. Quatrième cas : parmi les patients sans tumeur annotée, celui où le volume prédit à tort est médian (rang (n − 1) // 2). Coupe : celle où la tumeur annotée est la plus grande ; pour le quatrième, celle où la tumeur prédite est la plus grande, ou à défaut le foie.

## Limites connues d'avance
- 20 époques au lieu de 1 000, 16 patients d'entraînement : le modèle n'est pas convergé.
- Scanners de plus de 500 coupes exclus, faute de mémoire. Le sous-ensemble n'est pas représentatif.
- Les plis partagent des patients d'entraînement : l'intervalle n'en tient pas compte. Le hasard de l'entraînement n'est mesuré que par les deux exécutions déjà publiées du pli 0.
- La source ne dit pas si deux scanners viennent du même patient.
