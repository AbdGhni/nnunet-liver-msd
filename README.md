# nnU-Net 2D sur un sous-ensemble de Task03_Liver (Medical Segmentation Decathlon)

Segmentation du foie et des tumeurs hépatiques sur scanner (CT) avec nnU-Net v2, en configuration 2D, entraîné très brièvement sur un petit sous-ensemble du jeu public MSD Task03_Liver.

C'est une expérience d'apprentissage à échelle réduite, pas une reproduction des performances publiées de nnU-Net. Le résultat est mesuré sur seulement 4 volumes : il montre que le pipeline fonctionne, pas qu'il généralise.

## Données

- Medical Segmentation Decathlon, Task03_Liver (131 scanners annotés avec foie et tumeur), licence CC BY-SA 4.0. Source : http://medicaldecathlon.com
- `src/prepare_msd_liver.py` lit l'archive de 29 Go en flux (sans l'enregistrer) et en extrait 40 volumes tirés au hasard (graine 0).
- Les scanners de plus de 500 coupes (20 des 40 volumes) sont retirés : le prétraitement nnU-Net faisait tomber la machine Colab (12 Go de RAM). Il reste 20 volumes, tirés au hasard parmi ceux de moins de 500 coupes. Le sous-ensemble est donc biaisé vers les scanners plus courts.
- Identifiants MSD conservés : 12, 32, 36, 38, 39, 42, 45, 51, 60, 61, 62, 64, 66, 68, 71, 74, 77, 79, 122, 123.

## Méthode

- nnU-Net v2, configuration `2d`, planification et prétraitement automatiques (`nnUNetv2_plan_and_preprocess -d 3 -c 2d`).
- Entraînement : variante `nnUNetTrainer_20epochs` (20 époques de 250 itérations, au lieu des 1 000 époques par défaut), pli 0 du découpage en 5 plis créé par nnU-Net sur les 20 volumes : 16 volumes d'entraînement, 4 de validation. Environ 2 minutes par époque sur un GPU T4 (43 minutes au total).
- Évaluation : prédiction du point de contrôle final sur les 4 volumes de validation, Dice et IoU calculés en 3D par volume (pile des prédictions 2D).
- Reproduction : `notebooks/nnunet_liver_colab.ipynb` (GPU T4, environ 1 h 30 avec le téléchargement). Résumé : `src/summarize.py`.

## Résultats (4 volumes de validation)

| Mesure | Foie | Tumeur |
|---|---|---|
| Dice moyen (4 volumes) | 0,949 | 0,525 |
| IoU moyen (4 volumes) | 0,903 | 0,406 |
| Dice moyen (3 volumes qui ont une tumeur) | | 0,700 |

Par volume :

| Volume | Dice foie | Dice tumeur | Voxels de tumeur (référence) |
|---|---|---|---|
| liver_038 | 0,970 | 0,000 | 0 |
| liver_060 | 0,958 | 0,765 | 11 368 |
| liver_068 | 0,925 | 0,725 | 4 888 |
| liver_077 | 0,942 | 0,609 | 4 234 |

Le volume liver_038 ne contient aucune tumeur de référence : le modèle en a prédit une à tort, d'où un Dice de 0. C'est une fausse alerte, et elle fait baisser la moyenne de 0,700 à 0,525. Les deux moyennes sont données pour cette raison.

Détail complet : `results/metrics.json`.

## Limites

- 4 volumes de validation seulement, issus du même découpage que l'entraînement (pas de jeu de test indépendant). Un volume de plus ou de moins change beaucoup les moyennes, en particulier pour la tumeur. Aucun intervalle de confiance n'est donné, il serait trompeur.
- 20 époques sur 16 volumes : le modèle est loin d'être convergé, surtout pour les tumeurs. Les scores publiés pour nnU-Net sur cette tâche (entraînement complet, 131 volumes) ne sont pas comparables.
- Sous-ensemble biaisé vers les scanners de moins de 500 coupes (voir plus haut). Les scanners plus longs n'ont jamais été vus.
- Les identifiants de patients ne sont pas fournis par le MSD : rien ne garantit que deux volumes ne viennent pas du même patient.
- Une seule exécution, une seule graine, configuration 2D uniquement (pas de 3D plein, pas de cascade).

## Licences

Code : MIT. Données MSD : CC BY-SA 4.0 (aucune donnée n'est incluse dans ce dépôt). nnU-Net : Apache 2.0.
