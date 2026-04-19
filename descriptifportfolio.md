# 3D Semantic Segmentation of Urban Scenes

## Tagline
Deep learning pipeline classifying every point in LiDAR scans of French cities into 10 semantic categories.

## Description
A deep learning pipeline that performs semantic segmentation on large-scale urban LiDAR point clouds from Paris, Lille, and Dijon. Classifies every point into 10 categories (buildings, cars, vegetation, etc.) using PointNet and PointNet++ architectures. Includes the full 8-step pipeline from raw `.ply` parsing to color-coded inference output for CloudCompare visualization.

## Motivation
Automating the enormously time-consuming task of manually annotating LiDAR point clouds — critical for urban mapping, infrastructure monitoring, and autonomous navigation systems.

## Tech Stack
- **Language**: Python
- **AI/ML**: PyTorch, PointNet, PointNet++, pointnet2_ops
- **Data**: NumPy, Open3D
- **Visualization**: CloudCompare
- **Datasets**: Paris-Lille-3D, Dijon

## Key Features
- Full 8-step pipeline from raw `.ply` parsing to inference
- PointNet and PointNet++ with set abstraction and feature propagation
- Real-world datasets: Paris-Lille-3D and Dijon (10 semantic classes)
- Data augmentation: rotation, noise, scaling, balanced sampling
- Color-coded point cloud output for CloudCompare visualization

## Skills Demonstrated
- Large-scale 3D point cloud processing
- PointNet/PointNet++ architecture implementation
- Real-world dataset handling (millions of points)
- Data augmentation strategies for 3D data
- End-to-end deep learning pipeline

## Category
`AI/ML` · `3D Computer Vision` · `Deep Learning` · `Urban Computing`

## Status
Complete

## Complexity
⭐⭐⭐⭐⭐ Advanced

## Links
- GitHub: https://github.com/yanimohellebi26/segmentation-semantique
