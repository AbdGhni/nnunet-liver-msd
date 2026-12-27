# nnU-Net 2D sur un sous-ensemble de Task03_Liver (Medical Segmentation Decathlon)

Segmentation du foie et des tumeurs hépatiques sur scanner (CT) avec nnU-Net v2, en configuration 2D, entraîné très brièvement sur un petit sous-ensemble du jeu public MSD Task03_Liver.

C'est une expérience d'apprentissage à échelle réduite, pas une reproduction des performances publiées de nnU-Net.

**Le premier résultat, sur 4 patients, était trop favorable.** Chez les patients qui ont une tumeur, le Dice moyen de tumeur était de 0,700 et 0,629 sur deux exécutions (3 patients). Sur les 20 patients, chacun prédit par un modèle qui ne l'a pas vu à l'entraînement, il est de **0,317** [0,197 ; 0,442] (18 patients).

![Exemple de validation](results/exemple_validation.jpg)

*Volume liver_077, coupe 77, premier résultat. À gauche le scanner, au milieu l'annotation, à droite la prédiction. Le foie est segmenté en grande partie, la tumeur (en jaune au milieu) est manquée sur cette coupe. C'était le plus mauvais Dice de tumeur des trois patients avec tumeur du premier résultat. Image non retournée : la droite du patient est à droite.*

## Données

- Medical Segmentation Decathlon, Task03_Liver (131 scanners annotés avec foie et tumeur), licence CC BY-SA 4.0. Source : http://medicaldecathlon.com
- `src/prepare_msd_liver.py` lit l'archive de 29 Go en flux (sans l'enregistrer) et en extrait 40 volumes tirés au hasard (graine 0).
- Les scanners de plus de 500 coupes (20 des 40 volumes) sont ensuite retirés par le même script : le prétraitement nnU-Net faisait tomber la machine Colab (12 Go de RAM). Il reste 20 volumes. Le sous-ensemble est donc biaisé vers les scanners plus courts.
- Identifiants MSD conservés : 12, 32, 36, 38, 39, 42, 45, 51, 60, 61, 62, 64, 66, 68, 71, 74, 77, 79, 122, 123.

## Méthode

- nnU-Net v2, configuration `2d`, planification et prétraitement automatiques (`nnUNetv2_plan_and_preprocess -d 3 -c 2d`).
- Entraînement : variante `nnUNetTrainer_20epochs` (20 époques de 250 itérations, au lieu des 1 000 époques par défaut), pli 0 du découpage en 5 plis créé par nnU-Net sur les 20 volumes : 16 volumes d'entraînement, 4 de validation. Environ 2 à 2,5 minutes par époque sur un GPU T4.
- Évaluation : prédiction du point de contrôle final sur les 4 volumes de validation, Dice et IoU calculés en 3D par volume (pile des prédictions 2D).
- Reproduction : `notebooks/nnunet_liver_colab.ipynb` (GPU T4, environ 1 h 30 avec le téléchargement). Résumé et figure : `src/summarize.py`. Validation croisée : `notebooks/validation_croisee_colab.ipynb` ou `lancer_cv.sh` (environ 5 h 20), mesures dans `src/evaluer_cv.py`.

## Validation croisée sur 20 patients

Protocole écrit et publié avant le lancement : [protocole_validation_croisee.md](protocole_validation_croisee.md). Mêmes scanners, mêmes réglages, cinq plis.

| Mesure | 20 patients | Pli 0 seul (les 4 patients du premier résultat) |
|---|---|---|
| Dice moyen, foie entier | 0,908 [0,868 ; 0,937] | 0,945 |
| Dice moyen, tumeur, patients qui en ont une | 0,317 [0,197 ; 0,442] (18 patients) | 0,683 (3 patients) |

Intervalles à 95 % par rééchantillonnage des patients.

- **Ces 4 patients donnaient une image trop favorable.** Refait dans cette validation croisée, leur pli obtient 0,683. Parmi les 4 845 groupes de 4 patients possibles, 99,6 % ont une moyenne de tumeur inférieure ou égale (moyenne sur les patients du groupe qui ont une tumeur). Patients plus faciles ou réseau de ce pli meilleur : on ne peut pas trancher, chaque pli a son propre réseau. Une moyenne sur 4 patients peut tomber n'importe où entre 0,07 et 0,58 (étendue centrale à 95 %), et s'écarte de plus de 0,10 de la moyenne générale dans 46 % des cas.
- **Le modèle manque la plupart des lésions** : 24 trouvées sur 61. Selon le diamètre : 2 sur 17 sous 10 mm, 9 sur 23 de 10 à 20 mm, 13 sur 21 à partir de 20 mm.
- **Il en invente aussi** : 44 lésions prédites sur 79 ne touchent aucune tumeur annotée. Chez les deux patients sans tumeur annotée, il en trace à tort 0,5 et 6,9 mL.
- **Même de grosses tumeurs lui échappent** : sur liver_039, 349 mL annotés, 6,9 mL prédits.

Détail par patient : `results_cv/par_patient.json`.

## Premier résultat, sur 4 patients

Le pipeline a été exécuté deux fois, à l'identique. Les deux exécutions sont rapportées, parce que leur écart est instructif.

| Mesure | Exécution 1 | Exécution 2 |
|---|---|---|
| Dice moyen, étiquette foie seule (0,904 sur les 20 patients) | 0,949 | 0,940 |
| Dice moyen, tumeur (4 volumes) | 0,525 | 0,472 |
| Dice moyen, tumeur (3 volumes qui en ont une) | 0,700 | 0,629 |
| IoU moyen, foie | 0,903 | 0,888 |
| IoU moyen, tumeur | 0,406 | 0,361 |

Par volume :

| Volume | Dice foie (1) | Dice foie (2) | Dice tumeur (1) | Dice tumeur (2) | Voxels de tumeur (référence) |
|---|---|---|---|---|---|
| liver_038 | 0,970 | 0,968 | 0,000 | 0,000 | 0 |
| liver_060 | 0,958 | 0,957 | 0,765 | 0,722 | 11 368 |
| liver_068 | 0,925 | 0,917 | 0,725 | 0,780 | 4 888 |
| liver_077 | 0,942 | 0,918 | 0,609 | 0,385 | 4 234 |

Deux lectures importantes :

- **liver_038 ne contient aucune tumeur de référence.** Le modèle en prédit une à tort, d'où un Dice de 0. Cette seule fausse alerte fait passer la moyenne de 0,700 à 0,525 (exécution 1). Les deux moyennes sont données pour cette raison.
- **Deux exécutions identiques ne donnent pas le même résultat.** Même graine, même découpage, même code : seul le non-déterminisme des opérations GPU diffère. Le Dice de tumeur de liver_077 passe de 0,609 à 0,385, celui de liver_068 monte de 0,725 à 0,780, et la moyenne bouge de 5 points. Sur 4 volumes, un écart de cet ordre entre deux modèles ne veut donc rien dire.

Détail complet : `results/metrics.json`.

## Limites

- 20 patients seulement, tous du même jeu, sans test indépendant. Les cinq modèles partagent des patients d'entraînement et chaque pli n'a été entraîné qu'une fois : l'intervalle ne reflète que le tirage des patients.
- 20 époques sur 16 volumes : le modèle est loin d'être convergé, surtout pour les tumeurs. Les scores publiés pour nnU-Net sur cette tâche (entraînement complet, 131 volumes, validation croisée) ne sont pas comparables.
- Sous-ensemble biaisé vers les scanners de moins de 500 coupes (voir plus haut). Les scanners plus longs n'ont jamais été vus.
- Les identifiants de patients ne sont pas fournis par le MSD : rien ne garantit que deux volumes ne viennent pas du même patient.
- Configuration 2D uniquement : chaque coupe est segmentée indépendamment, ce qui perd la continuité entre coupes. Peu gênant pour le foie, dont la forme est régulière ; handicapant pour les tumeurs, petites et dispersées. Ni 3D plein ni cascade n'ont été essayés.
- Une lésion compte comme trouvée dès que 10 % de ses voxels sont prédits : ce seuil est indulgent.

## Licences

Code : MIT. Les scanners ne sont pas inclus. La figure `results/exemple_validation.jpg` est dérivée du Medical Segmentation Decathlon (Antonelli M. et al., Nature Communications, 2022 ; coupe fenêtrée, contours ajoutés) et reste sous CC BY-SA 4.0. nnU-Net : Apache 2.0.
