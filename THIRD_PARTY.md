# Code, données et travaux tiers

Ce dépôt ne contient que le code écrit pour ce projet, et la police de la démo (dernière section). Les autres éléments tiers ci-dessous sont utilisés, mais **ne sont pas redistribués** ici.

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

- X. Roynard, J.-E. Deschaud, F. Goulette, *Paris-Lille-3D: a large and high-quality ground truth urban point cloud dataset for automatic segmentation and classification*, IJRR 2018 (MINES ParisTech).
- Les nuages de points et annotations ne sont **pas** inclus dans ce dépôt (dossiers `data/`, `objects/` exclus par `.gitignore`). Ils se téléchargent sur le site officiel du jeu de données, selon les conditions d'utilisation qui y sont indiquées.
- `classes.xml` reproduit la nomenclature hiérarchique des classes (identifiants à 9 chiffres) distribuée avec le jeu de données ; elle sert à interpréter les étiquettes brutes.

## Point Transformer V3 et poids Utonia (version 2026 du modèle)

- Paquet [`point-transformer-v3`](https://github.com/Pointcept/PointTransformerV3) (Pointcept) : PTv3 en PyTorch pur avec noyaux Triton. Licence **CC BY-NC 4.0** avec une permission supplémentaire pour la recherche, l'évaluation et l'enseignement (fichier `NOTICE` du paquet). Il est installé par `pip` (`requirements-ptv3.txt`) et n'est pas copié dans ce dépôt.
- Poids pré-entraînés **Utonia** ([Pointcept/Utonia](https://huggingface.co/Pointcept/Utonia)), téléchargés au premier lancement : CC BY-NC 4.0 avec la même permission. Les poids affinés sur Paris-Lille-3D en dérivent et suivent ces conditions : usage non commercial.
- X. Wu *et al.*, *Point Transformer V3: Simpler, Faster, Stronger*, CVPR 2024. Y. Zhang, X. Wu *et al.*, *Utonia: Toward One Encoder for All Point Clouds*, ICML 2026.
- Perte de Lovász-softmax : M. Berman, A. Rannen Triki, M. B. Blaschko, CVPR 2018 (réécrite dans `segmentation3d/lovasz.py`).

## Paris-Lille-3D, version benchmark à 10 classes

- Fichiers `training_10_classes/` (Lille1_1, Lille1_2, Lille2, Paris) et `test_10_classes/` (Ajaccio, Dijon), téléchargés depuis la page officielle <https://npm3d.fr/paris-lille-3d>. Licence **CC BY-NC-ND 3.0** : ni les nuages ni des versions modifiées ne sont redistribués ici. Le README et la démo ne montrent que des rendus et des comptes de points.

## Barlow (police de la démo web)

`demo/assets/fonts/` contient deux graisses de Barlow Semi Condensed (Jeremy Tribby, <https://github.com/jpt/barlow>), tirées du paquet `@fontsource/barlow-semi-condensed`, sous licence SIL Open Font License 1.1 (texte dans `demo/assets/fonts/OFL.txt`).
