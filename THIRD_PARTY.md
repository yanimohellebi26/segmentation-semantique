# Code, données et travaux tiers

Ce dépôt ne contient que le code écrit pour ce projet. Les éléments tiers ci-dessous sont utilisés, mais **ne sont pas redistribués** ici.

## Pointnet2_PyTorch (opérateurs CUDA `pointnet2_ops`)

- Source : <https://github.com/erikwijmans/Pointnet2_PyTorch> (Erik Wijmans)
- Licence : [Unlicense](https://github.com/erikwijmans/Pointnet2_PyTorch/blob/master/UNLICENSE) (domaine public)
- Usage : les scripts d'entraînement historiques (`entrainement.py`, `entrainement2.py`, `visualize_pointnet2.py`) importent `pointnet2_ops.pointnet2_utils` (échantillonnage par point le plus éloigné, *ball query*, regroupement, interpolation à 3 voisins).
- Le clone local `Pointnet2_PyTorch/` est exclu par `.gitignore` et n'a jamais été commité. Pour l'installer (GPU NVIDIA et toolkit CUDA requis) :

  ```bash
  pip install "git+https://github.com/erikwijmans/Pointnet2_PyTorch.git#egg=pointnet2_ops&subdirectory=pointnet2_ops_lib"
  ```

## Architectures PointNet et PointNet++

- C. R. Qi, H. Su, K. Mo, L. J. Guibas, *PointNet: Deep Learning on Point Sets for 3D Classification and Segmentation*, CVPR 2017.
- C. R. Qi, L. Yi, H. Su, L. J. Guibas, *PointNet++: Deep Hierarchical Feature Learning on Point Sets in a Metric Space*, NeurIPS 2017. Code officiel (TensorFlow) : <https://github.com/charlesq34/pointnet2>.

Les modèles de ce dépôt suivent ces architectures ; le code PyTorch est propre au projet.

## Jeu de données Paris-Lille-3D

- N. Roynard, J.-E. Deschaud, F. Goulette, *Paris-Lille-3D: a large and high-quality ground truth urban point cloud dataset for automatic segmentation and classification*, IJRR 2018 (MINES ParisTech).
- Les nuages de points et annotations ne sont **pas** inclus dans ce dépôt (dossiers `data/`, `objects/` exclus par `.gitignore`). Ils se téléchargent sur le site officiel du jeu de données, selon les conditions d'utilisation qui y sont indiquées.
- `classes.xml` reproduit la nomenclature hiérarchique des classes (identifiants à 9 chiffres) distribuée avec le jeu de données ; elle sert à interpréter les étiquettes brutes.
