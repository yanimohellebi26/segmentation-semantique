# 3D Semantic Segmentation of Urban Scenes

## Description

A deep learning pipeline that automatically classifies every point in a 3D lidar scan of a city into semantic categories — road surface, building facade, parked car, vegetation, pedestrian, street furniture, and more. Trained on real annotated urban data from Paris, Lille, and Dijon, the system learns to understand the geometry of the built environment at point-level precision.

## What it brings

Manual annotation of lidar point clouds is enormously time-consuming: a single scan can contain hundreds of millions of points. An automated segmentation model makes large-scale urban mapping, infrastructure monitoring, and autonomous navigation data pipelines practical. This project shows how PointNet++ can be adapted to real-world, outdoor-scale data with careful dataset engineering.

## How it works

Raw `.ply` files are parsed and objects extracted per semantic class, then unified into ten categories that balance granularity with dataset size. Scenes are reconstructed globally and sliced into fixed-size cubic blocks, each containing a dense vector of XY Z + feature values. PointNet and PointNet++ models are trained on these blocks and evaluated with per-class accuracy and mean IoU. Inference runs on new `.ply` files and produces a colour-coded point cloud for inspection in CloudCompare.

## Status

✅ Complete — both architectures trained and evaluated on real urban datasets.

## Tech Stack

`Python` · `PyTorch` · `PointNet` · `PointNet++` · `NumPy` · `Open3D` · `CloudCompare`
