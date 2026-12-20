# nnU-Net 2D sur un sous-ensemble de Task03_Liver (Medical Segmentation Decathlon)

Segmentation du foie et des tumeurs hépatiques sur scanner (CT) avec nnU-Net v2, en configuration 2D, entraîné très brièvement sur un petit sous-ensemble du jeu public MSD Task03_Liver.

C'est une expérience d'apprentissage à échelle réduite, pas une reproduction des performances publiées de nnU-Net. Le résultat est mesuré sur seulement 4 volumes, et deux exécutions identiques donnent des Dice de tumeur qui diffèrent de 5 points : il montre que le pipeline fonctionne, pas qu'il généralise.

![Exemple de validation](results/exemple_validation.jpg)

*Volume liver_077, coupe 77. À gauche le scanner, au milieu l'annotation de référence, à droite la prédiction. Le foie est bien segmenté, la tumeur (en jaune au milieu) est manquée sur cette coupe : c'est le volume au plus mauvais Dice de tumeur.*

## Données

- Medical Segmentation Decathlon, Task03_Liver (131 scanners annotés avec foie et tumeur), licence CC BY-SA 4.0. Source : http://medicaldecathlon.com
- `src/prepare_msd_liver.py` lit l'archive de 29 Go en flux (sans l'enregistrer) et en extrait 40 volumes tirés au hasard (graine 0).
- Les scanners de plus de 500 coupes (20 des 40 volumes) sont ensuite retirés par le même script : le prétraitement nnU-Net faisait tomber la machine Colab (12 Go de RAM). Il reste 20 volumes. Le sous-ensemble est donc biaisé vers les scanners plus courts.
- Identifiants MSD conservés : 12, 32, 36, 38, 39, 42, 45, 51, 60, 61, 62, 64, 66, 68, 71, 74, 77, 79, 122, 123.

## Méthode

- nnU-Net v2, configuration `2d`, planification et prétraitement automatiques (`nnUNetv2_plan_and_preprocess -d 3 -c 2d`).
- Entraînement : variante `nnUNetTrainer_20epochs` (20 époques de 250 itérations, au lieu des 1 000 époques par défaut), pli 0 du découpage en 5 plis créé par nnU-Net sur les 20 volumes : 16 volumes d'entraînement, 4 de validation. Environ 2 à 2,5 minutes par époque sur un GPU T4.
- Évaluation : prédiction du point de contrôle final sur les 4 volumes de validation, Dice et IoU calculés en 3D par volume (pile des prédictions 2D).
- Reproduction : `notebooks/nnunet_liver_colab.ipynb` (GPU T4, environ 1 h 30 avec le téléchargement). Résumé et figure : `src/summarize.py`.

## Résultats

Le pipeline a été exécuté deux fois, à l'identique. Les deux exécutions sont rapportées, parce que leur écart est en soi le résultat le plus instructif.

| Mesure | Exécution 1 | Exécution 2 |
|---|---|---|
| Dice moyen, foie | 0,949 | 0,940 |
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

- 4 volumes de validation seulement, issus du même découpage que l'entraînement (pas de jeu de test indépendant). Les deux exécutions ci-dessus montrent concrètement ce que vaut une moyenne sur un échantillon de cette taille. Aucun intervalle de confiance n'est donné, il serait trompeur.
- 20 époques sur 16 volumes : le modèle est loin d'être convergé, surtout pour les tumeurs. Les scores publiés pour nnU-Net sur cette tâche (entraînement complet, 131 volumes, validation croisée) ne sont pas comparables.
- Sous-ensemble biaisé vers les scanners de moins de 500 coupes (voir plus haut). Les scanners plus longs n'ont jamais été vus.
- Les identifiants de patients ne sont pas fournis par le MSD : rien ne garantit que deux volumes ne viennent pas du même patient.
- Configuration 2D uniquement : chaque coupe est segmentée indépendamment, ce qui perd la continuité entre coupes. Peu gênant pour le foie, dont la forme est régulière ; handicapant pour les tumeurs, petites et dispersées. Ni 3D plein ni cascade n'ont été essayés.
- Le Dice par volume ne dit pas combien de lésions sont trouvées. Une métrique par lésion serait plus proche de la question clinique.

## Licences

Code : MIT. Données MSD : CC BY-SA 4.0 (aucune donnée n'est incluse dans ce dépôt). nnU-Net : Apache 2.0.
