# Segmentation Sémantique 3D de Scènes Urbaines

## Résumé
Système de **segmentation sémantique de nuages de points 3D** appliqué à des environnements urbains réels (Paris, Lille). Le modèle identifie et classe automatiquement chaque point d'une scène 3D en catégories : arbres, piétons, panneaux, poteaux, vélos, poubelles, fils électriques, etc.

---

## Problème résolu
Les données LiDAR urbaines produisent des millions de points 3D bruts, sans étiquette ni structure. Ce projet transforme ces nuages de points en scènes annotées et compréhensibles par une machine, ce qui est utile pour la cartographie autonome, la robotique urbaine et les jumeaux numériques de villes.

---

## Stack technique

| Domaine | Technologies |
|---|---|
| Deep Learning | PyTorch, PointNet, PointNet++ |
| Traitement 3D | NumPy, Open3D, fichiers `.ply` / `.npz` / `.npy` |
| Pipeline données | Scripts Python custom (extraction, parsing, slicing, normalisation) |
| Visualisation | Open3D, export `.ply` coloré, `.png` |
| Environnement | Python 3, CUDA (GPU) |

---

## Comment ça fonctionne

1. **Extraction** — Les objets annotés sont extraits depuis des fichiers `.ply` + annotations `.txt` (datasets Paris/Lille)
2. **Parsing & regroupement** — Les centaines de labels bruts sont unifiés en **10 classes sémantiques** cohérentes
3. **Reconstruction & découpage** — Les scènes complètes sont reconstruites puis découpées en blocs 3D pour l'entraînement
4. **Entraînement** — Deux modèles sont entraînés et comparés : **PointNet** (rapide) et **PointNet++** (plus précis, hiérarchique)
5. **Inférence** — Un fichier `.ply` quelconque est passé au modèle, qui retourne un nuage de points coloré selon les classes prédites
6. **Visualisation** — Les résultats sont exportés en `.ply` coloré et en images `.png`

---

## Ce qui rend ce projet intéressant

- **Pipeline end-to-end complet** : de la donnée brute annotée jusqu'à la prédiction sur une nouvelle scène
- **Comparaison de deux architectures** PointNet vs PointNet++ sur les mêmes données
- **Gestion du déséquilibre de classes** avec un modèle "balanced" dédié
- **Applicable à n'importe quel fichier `.ply`** via un script d'inférence en ligne de commande
- Données réelles issues de datasets publics de villes françaises

---

## Résultats

- Modèles entraînés et sauvegardés (`best_pointnet2_final_100epochs.pth`, `best_balanced_pointnet2_model.pth`)
- Résultats de validation croisée disponibles
- Export de scènes reconstruites et colorées par classe
