"""Segmentation d'un nuage de points complet avec un modèle PointNet++ entraîné.

Protocole (identique à l'entraînement, vérifié sur la validation) :

1. le nuage est découpé en dalles de ``block_size`` mètres dans le plan XY ;
2. chaque dalle est répartie aléatoirement en paquets de ``num_points`` points
   (le dernier paquet est complété par des points tirés au hasard dans la dalle) ;
3. chaque paquet est centré sur sa moyenne, **sans mise à l'échelle** : le
   modèle travaille en mètres (rayons de voisinage de 0,1 à 0,8 m) ;
4. chaque point reçoit la classe de plus forte probabilité (moyenne des votes
   s'il a été tiré plusieurs fois).
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn


def center(points: np.ndarray) -> np.ndarray:
    """Recentre un paquet de points sur sa moyenne (sans changer l'échelle)."""
    return points - points.mean(axis=0, keepdims=True)


def tile_xy(points: np.ndarray, block_size: float | None) -> list[np.ndarray]:
    """Indices des points de chaque dalle carrée de ``block_size`` mètres (dalles vides omises).

    ``block_size=None`` : une seule dalle (nuage déjà découpé en blocs).
    """
    if block_size is None:
        return [np.arange(len(points))]
    cells = np.floor((points[:, :2] - points[:, :2].min(axis=0)) / block_size).astype(np.int64)
    keys = cells[:, 0] * (cells[:, 1].max() + 1) + cells[:, 1]
    order = np.argsort(keys, kind="stable")
    boundaries = np.flatnonzero(np.diff(keys[order])) + 1
    return np.split(order, boundaries)


def chunk_indices(n_points: int, num_points: int, rng: np.random.Generator) -> np.ndarray:
    """Répartit ``n_points`` indices en paquets ``(n_paquets, num_points)`` couvrant chaque point au moins une fois."""
    n_chunks = max(1, math.ceil(n_points / num_points))
    perm = rng.permutation(n_points)
    missing = n_chunks * num_points - n_points
    if missing:
        perm = np.concatenate([perm, rng.choice(n_points, missing, replace=True)])
    return perm.reshape(n_chunks, num_points)


@torch.no_grad()
def predict_proba(
    model: nn.Module,
    points: np.ndarray,
    num_classes: int,
    num_points: int = 1024,
    block_size: float | None = 10.0,
    batch_size: int = 16,
    seed: int = 0,
    device: str | torch.device = "cpu",
) -> np.ndarray:
    """Probabilités moyennes ``(N, num_classes)`` pour chaque point de ``points`` ``(N, 3)``."""
    points = np.asarray(points, dtype=np.float64)
    rng = np.random.default_rng(seed)
    chunks = [tile[chunk] for tile in tile_xy(points, block_size) for chunk in chunk_indices(len(tile), num_points, rng)]
    proba_sum = np.zeros((len(points), num_classes), dtype=np.float64)
    votes = np.zeros(len(points), dtype=np.int64)
    model.eval()
    for start in range(0, len(chunks), batch_size):
        batch_idx = chunks[start : start + batch_size]
        batch = np.stack([center(points[idx]) for idx in batch_idx]).astype(np.float32)
        log_proba = model(torch.from_numpy(batch).to(device))
        proba = log_proba.exp().cpu().numpy().astype(np.float64)
        for idx, p in zip(batch_idx, proba, strict=True):
            np.add.at(proba_sum, idx, p)
            np.add.at(votes, idx, 1)
    return proba_sum / np.maximum(votes, 1)[:, None]


def predict_labels(model: nn.Module, points: np.ndarray, num_classes: int, **kwargs) -> np.ndarray:
    """Classe prédite ``(N,)`` pour chaque point."""
    return predict_proba(model, points, num_classes, **kwargs).argmax(axis=1)
