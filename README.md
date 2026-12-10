# Segmentation Semantique 3D -- Scenes Urbaines

[![CI](https://github.com/yanimohellebi26/segmentation-s-mantique/actions/workflows/ci.yml/badge.svg)](https://github.com/yanimohellebi26/segmentation-s-mantique/actions/workflows/ci.yml)

Segmentation semantique de **scenes urbaines 3D** (Dijon, Paris, Lille) a partir de nuages de points .ply annotes, avec **PointNet** et **PointNet++**.

## Stack

`Python` * `PyTorch` * `PointNet` * `PointNet++` * `CloudCompare` * Nuages de points 3D

## Organisation du projet

`
.
+-data/
|   +-training/          # Donnees .ply d'origine (Paris, Lille1, Lille2)
|   +-blocks_dataset/    # Blocs extraits pour entrainement
|   +-test/              # Donnees de test/inference
+-final_dataset/         # Donnees splitees en train/val/test
+-scripts/               # Tous les .py du pipeline
+-best_model_pointnet.pth
+-best_model_pointnet2.pth
`

## Pipeline

| Etape | Script | Description |
|-------|--------|-------------|
| 1 | `extract.py` | Extraction des objets par classe depuis .ply |
| 2 | `parse.py` | Regroupement en 10 classes semantiques |
| 3 | `rebuild_scene.py` | Reconstruction des scenes globales |
| 4 | `slice_blocks.py` | Decoupage en blocs + dataset |
| 5 | `prepare_final_dataset.py` | Split train/val/test |
| 6 | `entrainement.py` | Entrainement PointNet |
| 7 | `entrainement2.py` | Entrainement PointNet++ |
| 8 | `ply_inference.py` | Inference sur fichier .ply |
| 9 | `visualize_pointnet2.py` | Visualisation + export |

## Usage rapide

`ash
pip install -r requirements.txt   # (creer requirements.txt si absent)

# Pipeline complet
python extract.py
python parse.py
python rebuild_scene.py
python slice_blocks.py
python prepare_final_dataset.py
python entrainement2.py       # PointNet++

# Inference
python ply_inference.py lhd.ply --model best_model_pointnet2.pth --knn
`

## Classes semantiques (10 classes)

Sol, Batiment, Voiture, Vegetation, Trottoir, Infrastructure, Eau, Mobilier urbain, Pieton, Autre

## Donnees

Datasets publics de nuages de points urbains : Paris-Lille-3D, Dijon.
Fichiers CloudCompare (.ply) avec annotations de classes.