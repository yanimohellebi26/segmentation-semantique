# Segmentation sémantique 3D de scènes urbaines

[![CI](https://github.com/yanimohellebi26/segmentation-semantique/actions/workflows/ci.yml/badge.svg)](https://github.com/yanimohellebi26/segmentation-semantique/actions/workflows/ci.yml)

> **In English.** Each point of a street lidar survey gets one of 9 classes: ground, building, car, pedestrian and so on. Point Transformer V3, started from the pretrained Utonia weights, is fine-tuned on three streets of Paris-Lille-3D and scored on the fourth. On Paris, after training on Lille only, it reaches 91.2% mIoU, against 58.1% for PointNet++ retrained on the same streets. These figures come from a single seed, and bins remain the weakest class (54.9% IoU on Paris). [Explore the predictions](https://segmentation-semantique.vercel.app/en/) (demo in English).

**Démo en ligne : [segmentation-semantique.vercel.app](https://segmentation-semantique.vercel.app)**, en français et [en anglais](https://segmentation-semantique.vercel.app/en/). Six zones de deux rues absentes de l'entraînement (Lille2 et Paris), à faire tourner. Une ligne à tirer sépare la vérité terrain de la prédiction de Point Transformer V3, de celle de PointNet++ ou des points mal classés ; l'IoU par classe de chaque rue suit. Trois zones d'Ajaccio et de Dijon, villes absentes des données annotées, montrent en plus la prédiction d'un modèle entraîné sur les quatre rues, sans score possible. La page ne publie que des vues rendues et des comptes de points ([`scripts/build_demo.py`](scripts/build_demo.py)).

Chaque point d'un relevé LiDAR de rue reçoit une classe parmi les neuf notées du benchmark [Paris-Lille-3D](THIRD_PARTY.md#paris-lille-3d-version-benchmark-à-10-classes) : sol, bâtiment, poteau/panneau/feu, potelet, poubelle, barrière, piéton, voiture, végétation. Le modèle principal est **Point Transformer V3** initialisé avec les poids pré-entraînés **Utonia** (ICML 2026), affiné sur trois rues annotées et noté sur la quatrième, entière. La référence est le PointNet++ de 2025 (section [Version 2025](#version-2025--pointnet-sur-des-blocs-tirés-au-hasard)), réentraîné sur les mêmes rues avec la même perte et la même évaluation, mais sur des zones plus petites (rayon de 10 m et 8 192 points, contre 20 m et 100 000 cellules).

![Zone de Lille2 en rotation : vérité terrain à gauche, prédiction de Point Transformer V3 à droite](docs/rotation_2026.gif)

*Zone de 24 m de diamètre dans Lille2 : vérité terrain à gauche, Point Transformer V3 à droite.*

## Résultats (décembre 2026)

Deux découpages : le modèle apprend sur trois des quatre rues annotées et il est noté sur la quatrième, à pleine résolution. Chaque point reçoit une prédiction ; les points « non classés » sont exclus du score, comme dans le benchmark. Les chiffres sont lus dans [`reports/2026/`](reports/2026) par `python scripts/report_tables.py`.

| Rue de test | Rues d'entraînement | Points | Modèle | Graines | mIoU | Précision globale | Précision moyenne par classe |
|---|---|---:|---|---:|---:|---:|---:|
| Lille2 (Lille) | Lille1_1, Lille1_2, Paris | 21 402 421 | Point Transformer V3 + Utonia | 1 | **91,0 %** | 99,1 % | 95,3 % |
| Lille2 (Lille) | Lille1_1, Lille1_2, Paris | 21 402 421 | PointNet++ réentraîné | 1 | **72,5 %** | 97,6 % | 80,2 % |
| Paris | Lille1_1, Lille1_2, Lille2 | 38 332 543 | Point Transformer V3 + Utonia | 1 | **91,2 %** | 99,0 % | 92,8 % |
| Paris | Lille1_1, Lille1_2, Lille2 | 38 332 543 | PointNet++ réentraîné | 1 | **58,1 %** | 94,9 % | 62,3 % |

![IoU par classe des deux modèles sur Lille2 et sur Paris](docs/iou_2026.png)

| Classe | Lille2 : PTv3 | Lille2 : PointNet++ | Paris : PTv3 | Paris : PointNet++ | Points Lille2 | Points Paris |
|---|---:|---:|---:|---:|---:|---:|
| sol | 98,7 % | 98,0 % | 99,3 % | 97,5 % | 12 042 099 | 18 106 481 |
| bâtiment | 99,5 % | 96,9 % | 98,6 % | 93,7 % | 7 193 259 | 8 948 787 |
| poteau, panneau, feu | 86,7 % | 66,4 % | 92,0 % | 48,5 % | 109 906 | 193 167 |
| potelet | 89,9 % | 57,1 % | 94,5 % | 38,6 % | 7 298 | 24 327 |
| poubelle | 85,7 % | 60,4 % | 54,9 % | 11,3 % | 115 885 | 28 113 |
| barrière | 76,6 % | 51,3 % | 91,8 % | 48,2 % | 54 818 | 2 389 916 |
| piéton | 98,4 % | 61,7 % | 94,8 % | 7,5 % | 11 233 | 137 281 |
| voiture | 99,6 % | 95,7 % | 99,3 % | 92,5 % | 770 451 | 1 298 547 |
| végétation | 83,4 % | 65,3 % | 95,9 % | 85,0 % | 917 631 | 6 213 720 |

Sur Paris, PointNet++ ne reconnaît presque plus les piétons (IoU 7,5 %) ni les poubelles (11,3 %) ; Point Transformer V3 garde 94,8 % sur les piétons. L'évaluation d'une rue entière prend 35 s (Lille2) et 75 s (Paris) sur une L40S.

### Lecture honnête

Données, usage prévu et limites sont résumés en anglais dans la [fiche du modèle](MODEL_CARD.md).

- **Paris est le test le plus dur.** Pour Lille2, l'entraînement contient Lille1, relevé dans la même ville. Pour Paris, le modèle n'a vu que Lille. Point Transformer V3 y reste à 91,2 % de mIoU ; PointNet++ passe de 72,5 % à 58,1 %.
- **Un seul entraînement par découpage.** Les hyperparamètres ont été fixés avant toute évaluation (recette d'affinage de Pointcept), avec la graine 0, et c'est le modèle de la dernière étape qui est noté : aucune rue de test n'a servi à régler quoi que ce soit. L'écart entre graines n'est pas mesuré, et la référence PointNet++ n'a pas été réglée non plus.
- **L'écart avec PointNet++ n'est pas dû à la seule architecture.** Il mêle l'architecture, les poids pré-entraînés et la taille des zones. L'apport propre des poids Utonia n'est pas encore mesuré : il faut entraîner Point Transformer V3 sans pré-entraînement, à budget égal. [`scripts/run_seeds.sh`](scripts/run_seeds.sh) prépare ce calcul, avec deux graines de plus pour les deux modèles. Même ensuite, le reste de l'écart mêlera architecture et taille des zones.
- **Pas de recouvrement connu avec le pré-entraînement.** Paris-Lille-3D ne figure pas dans les données de pré-entraînement d'Utonia listées par l'article ([arXiv 2603.03283](https://arxiv.org/abs/2603.03283), tableau 12), qui cite notamment nuScenes, Waymo et SemanticKITTI pour le LiDAR de rue.
- **La précision globale flatte les deux modèles.** Le sol et les bâtiments font 90,6 % des points notés de Lille2 et 72,5 % de ceux de Paris. Le mIoU, qui pèse autant un potelet qu'une façade, est l'indicateur à retenir.
- **Classes les plus faibles.** La poubelle sur Paris (IoU 54,9 % : 24 % de ses points pris pour « barrière », 15 % pour « voiture »), la barrière sur Lille2 (76,6 %) et la végétation sur Lille2 (83,4 %, 12 % de ses points pris pour « sol »).
- **Pas comparable au classement officiel**, calculé sur des rues d'Ajaccio et de Dijon dont les étiquettes ne sont pas publiques. La démo en montre trois zones, sans score.
- **Poids non commerciaux.** Les poids Utonia sont sous licence CC BY-NC 4.0 ; les poids affinés en dérivent et ne sont pas publiés ici.

## Reproduire

Les nuages du benchmark se téléchargent sur <https://npm3d.fr/paris-lille-3d>, selon leur licence (CC BY-NC-ND 3.0). Placez `training_10_classes/` et `test_10_classes/` dans `data/npm3d/`. L'entraînement de Point Transformer V3 demande un GPU NVIDIA (noyaux Triton) : environ 70 min et 24 Go de mémoire par découpage sur une L40S, contre 35 min pour PointNet++.

```bash
pip install torch                                   # version CUDA
pip install -r requirements.txt -r requirements-ptv3.txt
D=data/npm3d/training_10_classes

# Point Transformer V3 + Utonia (poids téléchargés depuis Hugging Face au premier lancement), testé sur Lille2
python -m segmentation3d.finetune --data $D --train Lille1_1 Lille1_2 Paris --out runs/utonia_test-Lille2
python -m segmentation3d.evaluate_npm3d $D/Lille2.ply --checkpoint runs/utonia_test-Lille2/last.pth \
    --report runs/utonia_test-Lille2/eval_Lille2.json --save-pred runs/utonia_test-Lille2

# Référence PointNet++, même découpage
python -m segmentation3d.baseline_pointnet2 train --data $D --train Lille1_1 Lille1_2 Paris --out runs/pointnet2_test-Lille2
python -m segmentation3d.baseline_pointnet2 evaluate $D/Lille2.ply --checkpoint runs/pointnet2_test-Lille2/last.pth \
    --report runs/pointnet2_test-Lille2/eval_Lille2.json --save-pred runs/pointnet2_test-Lille2

# Même chose pour Paris : --train Lille1_1 Lille1_2 Lille2

# Modèle sur les quatre rues, appliqué à Ajaccio et Dijon (fichiers de test, sans étiquettes)
T=data/npm3d/test_10_classes
python -m segmentation3d.finetune --data $D --train Lille1_1 Lille1_2 Lille2 Paris --out runs/utonia_all
python -m segmentation3d.evaluate_npm3d $T/ajaccio_2.ply $T/ajaccio_57.ply $T/dijon_9.ply --no-labels \
    --checkpoint runs/utonia_all/last.pth --report runs/utonia_all/predict_test.json --save-pred runs/utonia_all

# Ablation sans pré-entraînement, puis graines 1 et 2 : 10 entraînements, 9 à 10 h de L40S (SMOKE=1 : essai en 20 étapes)
DATA=$D bash scripts/run_seeds.sh

# Démo et figures du README
python scripts/build_demo.py --data data/npm3d --runs runs --docs docs
```

| Étape | Code | Rôle |
|---|---|---|
| Lecture | `segmentation3d/npm3d.py` | lit les PLY du benchmark, ramène les classes 1 à 9 sur 0 à 8 (« non classé » ignoré), sous-échantillonne sur une grille |
| Modèle | `segmentation3d/ptv3_model.py` | prépare les zones (rayon 20 m, cellules de 5 cm, au plus 100 000 par zone) et branche une tête de classification sur l'encodeur Utonia |
| Entraînement | `segmentation3d/finetune.py` | AdamW, taux 2·10⁻³ (×0,1 sur l'encodeur), OneCycle, entropie croisée plus perte de Lovász (`lovasz.py`), 8 000 étapes, lots de 4 zones |
| Évaluation | `segmentation3d/evaluate_npm3d.py` | couvre la rue de zones qui se chevauchent, moyenne les probabilités de chaque cellule et les recopie sur tous les points |
| Référence | `segmentation3d/baseline_pointnet2.py` | le PointNet++ de 2025 (`model.py`), sur des zones de 10 m de 8 192 points, coordonnées divisées par 5 pour que ses rayons de voisinage couvrent 0,5 à 4 m |

## Tests

```bash
pip install -r requirements-dev.txt
ruff check . && pytest
```

Les 41 tests couvrent la lecture et l'écriture PLY, les métriques, les tableaux de résultats de ce README, les classes du benchmark, la grille et les zones de Point Transformer V3, la perte de Lovász, les opérateurs PointNet++ (comparés à des implémentations naïves) et l'inférence. Ils tournent en CI sur CPU sans les données ; celui qui charge le checkpoint 2025 est sauté quand il est absent.

## Version 2025 : PointNet++ sur des blocs tirés au hasard

Première version du projet (juin 2025), conservée pour mémoire : PointNet++ réimplémenté en PyTorch pur, entraîné sur la nomenclature fine de Paris-Lille-3D (12 classes, sans le sol) avec des blocs de 10 m tirés au hasard. Ses limites, décrites ci-dessous, ont motivé la version 2026.

![Bloc de test en rotation : vérité terrain à gauche, prédiction de PointNet++ à droite](docs/rotation_bloc_test.gif)

*Bloc de test de 10 m × 10 m (Lille) : l'arbre est bien reconnu, le panneau publicitaire est pris pour un arbre.*

### Résultats

Évaluation du checkpoint `best_pointnet2_final_100epochs.pth` sur les **181 blocs de test** (4,6 millions de points), chaque point recevant une prédiction. Les chiffres ci-dessous sont lus dans [`reports/test_metrics_pointnet2_12classes.json`](reports/test_metrics_pointnet2_12classes.json) et ont été reproduits à l'identique (même matrice de confusion) par une seconde exécution de `python -m segmentation3d.evaluate` sur CPU (4 à 5 minutes).

| Précision globale | mIoU (10 classes présentes dans le test) | Précision moyenne par classe |
|---:|---:|---:|
| **77,0 %** | **23,2 %** | **30,3 %** |

![IoU par classe sur le jeu de test](docs/iou_par_classe.png)

| Classe | Points (vérité terrain) | IoU | Rappel |
|---|---:|---:|---:|
| arbre | 3 442 680 | 77,4 % | 99,0 % |
| bâtiment | 759 028 | 0,0 % | 0,0 % |
| piéton | 127 237 | 44,6 % | 58,6 % |
| autre | 91 874 | 7,6 % | 10,8 % |
| poubelle mobile | 66 885 | 71,3 % | 90,3 % |
| végétation (autre) | 64 269 | 0,0 % | 0,0 % |
| vélo garé | 38 383 | 0,0 % | 0,0 % |
| panneau publicitaire | 18 923 | 31,6 % | 44,2 % |
| barrière | 14 598 | 0,0 % | 0,0 % |
| poubelle fixe | 4 892 | 0,0 % | 0,0 % |

Les classes « panneau de circulation » et « console d'éclairage » n'ont aucun point dans le jeu de test.

![Cinq blocs de test : vérité terrain, prédiction et points mal classés](docs/blocs_test.png)

#### Lecture honnête de ces chiffres

- **Le modèle est dominé par la classe majoritaire.** Les arbres représentent 74,4 % des points de test : prédire « arbre » partout donnerait déjà 74,4 % de précision globale. Les 77,0 % obtenus ne valent donc guère mieux ; le mIoU (23,2 %) est l'indicateur à retenir.
- **Seules 5 classes sont prédites au moins une fois** (arbre, piéton, poubelle mobile, panneau publicitaire, autre). Les bâtiments sont classés « arbre » à 99,3 % (dernière colonne de la figure), comme 39 % des piétons.
- **Les blocs de test viennent des mêmes scènes que l'entraînement** : le découpage train/val/test (610/183/181 blocs de 10 m, `prepare_final_dataset.py`) est aléatoire, stratifié par classe majoritaire. Des blocs voisins peuvent se retrouver de part et d'autre ; le score sur une ville jamais vue serait probablement plus bas.
- Pistes : pondérer la perte par l'inverse de la fréquence des classes, ajouter des descripteurs (intensité, hauteur absolue) aux seules coordonnées XYZ, découper par zones géographiques plutôt que par blocs aléatoires.

### Utilisation

> **Les poids PointNet++ de 2025 ne sont pas distribués** : ils ont été appris sur Paris-Lille-3D, dont la licence est CC BY-NC-ND 3.0. Les commandes d'inférence et d'évaluation de cette section ne sont donc pas exécutables depuis un clone neuf ; elles documentent la façon dont les résultats ci-dessus ont été obtenus. Pour entraîner et évaluer les modèles de 2026 à partir des données du benchmark, suivez la section [Reproduire](#reproduire).

#### Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # PyTorch CPU, plus léger
pip install -r requirements.txt
```

#### Poids du modèle

Le checkpoint évalué (11,8 Mo, non distribué) est attendu dans `models/` ; son empreinte identifie le fichier qui a produit les chiffres ci-dessus :

| Fichier | Architecture | SHA-256 |
|---|---|---|
| `models/best_pointnet2_final_100epochs.pth` | PointNet++ à 4 niveaux, 12 classes | `f6f2f7daca6d88341886614c7ed0485c332d8b6a7a0e73a22bc2a72f48980e85` |

#### Segmenter un fichier PLY

```bash
python -m segmentation3d.infer examples/rue_synthetique.ply \
    --checkpoint models/best_pointnet2_final_100epochs.pth --output results/
```

La commande écrit `results/rue_synthetique_segmented.ply` (couleur par classe et propriété `label`, à ouvrir dans CloudCompare ou MeshLab) et `results/rue_synthetique_labels.npy`, puis affiche la répartition des classes prédites. Le nuage est découpé en dalles de 10 m (`--block-size`), chaque dalle en paquets de 1 024 points centrés, sans mise à l'échelle (le modèle travaille en mètres).

`examples/rue_synthetique.ply` est une petite scène **synthétique** (façade, arbres, piétons, poubelle ; 15 500 points), générée par `scripts/make_example_ply.py` et sans aucune donnée Paris-Lille-3D. Elle sert à vérifier que la chaîne tourne (moins d'une seconde sur CPU), pas à juger le modèle : il y prédit « arbre » pour tous les points, ce qui illustre le biais décrit plus haut.

#### Évaluer et régénérer les figures

Ces commandes demandent les blocs de test Paris-Lille-3D (`data/final_dataset/test/*.npz`), non versionnés (voir [THIRD_PARTY.md](THIRD_PARTY.md)).

```bash
python -m segmentation3d.evaluate data/final_dataset/test \
    --checkpoint models/best_pointnet2_final_100epochs.pth \
    --report reports/test_metrics_pointnet2_12classes.json
pip install -r requirements-dev.txt
python scripts/render_readme_figures.py      # docs/*.png et docs/rotation_bloc_test.gif
```

### Fonctionnement

| Étape | Code | Rôle |
|---|---|---|
| Extraction | `extract.py` | lit les PLY annotés Paris, Lille1 et Lille2 et sépare les objets par identifiant de classe Paris-Lille-3D |
| Reconstruction | `rebuild_scene.py` | réassemble chaque scène à partir des objets extraits |
| Découpage | `prepare_final_dataset.py` | répartit les blocs de 10 m × 10 m en train / val / test (70 / 15 / 15 %) ; les blocs ne contiennent que des points des 12 classes retenues (ni sol ni chaussée) |
| Entraînement | `entrainement.py` | PointNet++ à 4 niveaux d'abstraction (FPS, *ball query* de 0,1 à 0,8 m, MLP partagés) et 4 niveaux de propagation ; augmentations : rotation autour de Z, bruit, mise à l'échelle |
| Modèle et inférence | `segmentation3d/` | réimplémentation PyTorch pur des opérateurs (`ops.py`), de l'architecture (`model.py`, chargement strict des checkpoints), de l'inférence par dalles (`inference.py`), des métriques et de l'évaluation |

Le checkpoint évalué a été entraîné en juin 2025 sur GPU (configuration stockée dans le checkpoint) : 100 époques prévues, lots de 8 échantillons de 1 024 points, échantillonnage équilibré par classe (`points_per_class` = 80), optimiseur de type Adam au taux 10⁻³ divisé par 2 aux époques 30, 60 et 80. Le modèle retenu est celui de meilleur mIoU de validation (23,3 %), atteint à la 12ᵉ époque. Les scripts d'entraînement du dépôt (`entrainement.py`, `entrainement2.py`) en sont des versions simplifiées qui demandent l'extension CUDA `pointnet2_ops` ; ils sont conservés pour référence et exclus du lint.

Les classes sont celles de la nomenclature Paris-Lille-3D (`classes.xml`) : autre, bâtiment, panneau de circulation, panneau publicitaire, poubelle fixe, barrière, console d'éclairage, piéton, vélo garé, poubelle mobile, végétation (autre), arbre.

## Données et crédits

- **Paris-Lille-3D** : X. Roynard, J.-E. Deschaud, F. Goulette, IJRR 2018 (MINES ParisTech), licence CC BY-NC-ND 3.0. Les nuages de points ne sont pas redistribués ici ; les figures du README et la démo sont des rendus.
- **Point Transformer V3** : X. Wu *et al.*, CVPR 2024. Poids **Utonia** : Y. Zhang, X. Wu *et al.*, ICML 2026. Paquet `point-transformer-v3` de Pointcept, licence CC BY-NC 4.0.
- **PointNet++** : C. R. Qi, L. Yi, H. Su, L. J. Guibas, NeurIPS 2017.
- Détails, licences et opérateurs CUDA d'origine (`Pointnet2_PyTorch`) : [THIRD_PARTY.md](THIRD_PARTY.md).

## Stack

Python · PyTorch · Point Transformer V3 · NumPy · SciPy · Matplotlib · pytest · ruff · GitHub Actions

## Licence

Code sous licence [MIT](LICENSE). Les données Paris-Lille-3D et la nomenclature `classes.xml` restent soumises aux conditions de leurs auteurs (voir [THIRD_PARTY.md](THIRD_PARTY.md)).
