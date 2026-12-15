# Segmentation sémantique 3D de scènes urbaines

[![CI](https://github.com/yanimohellebi26/segmentation-semantique/actions/workflows/ci.yml/badge.svg)](https://github.com/yanimohellebi26/segmentation-semantique/actions/workflows/ci.yml)

**Démo en ligne : [segmentation-semantique.vercel.app](https://segmentation-semantique.vercel.app)**. Relecture des prédictions de PointNet++ sur cinq blocs de test : vérité terrain, prédiction et erreurs, à faire tourner. Elle ne publie que des vues rendues et des comptes de points ([`scripts/build_demo.py`](scripts/build_demo.py)).

Classification de **chaque point** de nuages de points LiDAR urbains (Paris et Lille, jeu de données [Paris-Lille-3D](THIRD_PARTY.md#jeu-de-données-paris-lille-3d)) en 12 classes sémantiques avec **PointNet++**, réimplémenté en PyTorch pur : l'inférence tourne sur CPU, sans extension CUDA à compiler.

![Bloc de test en rotation : vérité terrain à gauche, prédiction de PointNet++ à droite](docs/rotation_bloc_test.gif)

*Bloc de test de 10 m × 10 m (Lille) : l'arbre est bien reconnu, le panneau publicitaire est pris pour un arbre.*

## Résultats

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

### Lecture honnête de ces chiffres

- **Le modèle est dominé par la classe majoritaire.** Les arbres représentent 74,4 % des points de test : prédire « arbre » partout donnerait déjà 74,4 % de précision globale. Les 77,0 % obtenus ne valent donc guère mieux ; le mIoU (23,2 %) est l'indicateur à retenir.
- **Seules 5 classes sont prédites au moins une fois** (arbre, piéton, poubelle mobile, panneau publicitaire, autre). Les bâtiments sont classés « arbre » à 99,3 % (dernière colonne de la figure), comme 39 % des piétons.
- **Les blocs de test viennent des mêmes scènes que l'entraînement** : le découpage train/val/test (610/183/181 blocs de 10 m, `prepare_final_dataset.py`) est aléatoire, stratifié par classe majoritaire. Des blocs voisins peuvent se retrouver de part et d'autre ; le score sur une ville jamais vue serait probablement plus bas.
- Pistes : pondérer la perte par l'inverse de la fréquence des classes, ajouter des descripteurs (intensité, hauteur absolue) aux seules coordonnées XYZ, découper par zones géographiques plutôt que par blocs aléatoires.

## Utilisation

### Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # PyTorch CPU, plus léger
pip install -r requirements.txt
```

### Poids du modèle

Les poids ne sont pas versionnés dans git (11,8 Mo). Placez le checkpoint dans `models/` :

| Fichier | Architecture | SHA-256 |
|---|---|---|
| `models/best_pointnet2_final_100epochs.pth` | PointNet++ à 4 niveaux, 12 classes | `f6f2f7daca6d88341886614c7ed0485c332d8b6a7a0e73a22bc2a72f48980e85` |

### Segmenter un fichier PLY

```bash
python -m segmentation3d.infer examples/rue_synthetique.ply \
    --checkpoint models/best_pointnet2_final_100epochs.pth --output results/
```

La commande écrit `results/rue_synthetique_segmented.ply` (couleur par classe et propriété `label`, à ouvrir dans CloudCompare ou MeshLab) et `results/rue_synthetique_labels.npy`, puis affiche la répartition des classes prédites. Le nuage est découpé en dalles de 10 m (`--block-size`), chaque dalle en paquets de 1 024 points centrés, sans mise à l'échelle (le modèle travaille en mètres).

`examples/rue_synthetique.ply` est une petite scène **synthétique** (façade, arbres, piétons, poubelle ; 15 500 points), générée par `scripts/make_example_ply.py` et sans aucune donnée Paris-Lille-3D. Elle sert à vérifier que la chaîne tourne (moins d'une seconde sur CPU), pas à juger le modèle : il y prédit « arbre » pour tous les points, ce qui illustre le biais décrit plus haut.

### Évaluer et régénérer les figures

Ces commandes demandent les blocs de test Paris-Lille-3D (`data/final_dataset/test/*.npz`), non versionnés (voir [THIRD_PARTY.md](THIRD_PARTY.md)).

```bash
python -m segmentation3d.evaluate data/final_dataset/test \
    --checkpoint models/best_pointnet2_final_100epochs.pth \
    --report reports/test_metrics_pointnet2_12classes.json
pip install -r requirements-dev.txt
python scripts/render_readme_figures.py      # docs/*.png et docs/rotation_bloc_test.gif
```

### Tests

```bash
pip install -r requirements-dev.txt
ruff check . && pytest
```

Les 28 tests couvrent la lecture/écriture PLY, les métriques, la correspondance des classes, les opérateurs PointNet++ (comparés à des implémentations naïves) et l'inférence ; ils tournent en CI sur CPU sans les données ni les poids.

## Fonctionnement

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

- **Paris-Lille-3D** — N. Roynard, J.-E. Deschaud, F. Goulette, IJRR 2018 (MINES ParisTech). Les nuages de points ne sont pas redistribués ici ; les figures du README sont des rendus de blocs de test.
- **PointNet++** — C. R. Qi, L. Yi, H. Su, L. J. Guibas, NeurIPS 2017.
- Détails, licences et opérateurs CUDA d'origine (`Pointnet2_PyTorch`) : [THIRD_PARTY.md](THIRD_PARTY.md).

## Stack

Python · PyTorch · NumPy · Matplotlib · pytest · ruff · GitHub Actions

## Licence

Code sous licence [MIT](LICENSE). Les données Paris-Lille-3D et la nomenclature `classes.xml` restent soumises aux conditions de leurs auteurs (voir [THIRD_PARTY.md](THIRD_PARTY.md)).
