"""Point Transformer V3 pour Paris-Lille-3D : préparation des zones, mise en lot et tête de segmentation.

Le réseau vient du paquet ``point-transformer-v3`` (Pointcept, CC BY-NC 4.0 avec permission de
recherche, voir THIRD_PARTY.md), qui charge aussi les poids pré-entraînés **Utonia** (ICML 2026),
un encodeur PTv3 appris sans étiquettes sur des nuages de toutes sortes, LiDAR de rue compris.
On l'affine ici avec une petite tête de classification sur ses descripteurs multi-échelles.

Conventions d'Utonia pour le LiDAR extérieur : coordonnées multipliées par 0,2, grille de 1 cm dans
cet espace (donc 5 cm réels), descripteurs d'entrée ``coord, color, normal`` (9 canaux). Le LiDAR
n'a ni couleur ni normale : ces canaux valent zéro (``feat="geom"``) ou portent la réflectance
(``feat="refl"``).

Les fonctions de préparation sont en NumPy ; ``torch`` et ``point_transformer_v3`` ne sont importés
que pour construire le modèle.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from .npm3d import IGNORE, local_frame, nearest_xy, rotate_z, voxel_keys

SCALE = 0.2  # Utonia, LiDAR extérieur
GRID = 0.01  # pas de grille dans l'espace mis à l'échelle (5 cm réels)
FEATS = ("geom", "refl")


def build_input(coord_local: np.ndarray, reflectance: np.ndarray, feat: str) -> tuple[np.ndarray, np.ndarray]:
    """Coordonnées mises à l'échelle ``(n, 3)`` et descripteurs d'entrée ``(n, 9)``."""
    if feat not in FEATS:
        raise ValueError(f"feat doit valoir {FEATS}, pas {feat!r}")
    scaled = (coord_local.astype(np.float64) * SCALE).astype(np.float32)
    color = np.zeros_like(scaled)
    if feat == "refl":
        color[:] = reflectance[:, None]
    normal = np.zeros_like(scaled)
    return scaled, np.concatenate([scaled, color, normal], axis=1)


def training_crop(
    coord: np.ndarray,
    reflectance: np.ndarray,
    label: np.ndarray,
    center_xy: np.ndarray,
    rng: np.random.Generator,
    max_points: int,
    feat: str = "geom",
    augment: bool = True,
) -> dict[str, np.ndarray]:
    """Une zone d'entraînement : repère local, augmentations, un point tiré au hasard par cellule de
    5 cm, puis les ``max_points`` cellules les plus proches du centre."""
    pts = local_frame(coord, center_xy)
    if augment:
        pts = rotate_z(pts, rng.uniform(0.0, 2 * np.pi))
        if rng.random() < 0.5:
            pts[:, 0] = -pts[:, 0]
        pts *= np.float32(rng.uniform(0.9, 1.1))
        pts += np.clip(rng.normal(0.0, 0.01, pts.shape), -0.05, 0.05).astype(np.float32)
    scaled = (pts.astype(np.float64) * SCALE).astype(np.float32)
    cells, keys = voxel_keys(scaled, GRID)
    order = rng.permutation(len(keys))
    _, first = np.unique(keys[order], return_index=True)
    keep = order[first]
    keep = keep[nearest_xy(pts[keep], np.zeros(2, dtype=np.float32), max_points)]
    scaled, feats = build_input(pts[keep], reflectance[keep], feat)
    grid = cells[keep]
    return {
        "coord": scaled,
        "grid_coord": (grid - grid.min(axis=0)).astype(np.int64),
        "feat": feats,
        "label": label[keep].astype(np.int64),
    }


def inference_crop(
    coord: np.ndarray, reflectance: np.ndarray, cells: np.ndarray, center_xy: np.ndarray, feat: str = "geom", angle: float = 0.0
) -> dict[str, np.ndarray]:
    """Une zone d'inférence sur des cellules déjà échantillonnées. Les cellules entières viennent de
    la grille globale du nuage : elles restent uniques quelle que soit la translation locale."""
    pts = local_frame(coord, center_xy)
    if angle:
        pts = rotate_z(pts, angle)
    scaled, feats = build_input(pts, reflectance, feat)
    return {"coord": scaled, "grid_coord": (cells - cells.min(axis=0)).astype(np.int64), "feat": feats}


def collate(samples: Sequence[dict[str, np.ndarray]]) -> dict[str, Any]:
    """Concatène des zones en un lot au format Pointcept (``offset`` = fins cumulées des zones)."""
    import torch

    out: dict[str, Any] = {k: torch.from_numpy(np.concatenate([s[k] for s in samples])) for k in samples[0]}
    out["offset"] = torch.tensor(np.cumsum([len(s["coord"]) for s in samples]), dtype=torch.int64)
    return out


def build_model(backbone: str = "utonia", num_classes: int = 9, pretrained: bool = True, hidden: int = 256):
    """Encodeur PTv3 (poids ``backbone`` téléchargés si ``pretrained``) et tête MLP par point."""
    import point_transformer_v3 as ptv3
    import torch
    from point_transformer_v3.heads import upcast

    class Segmenter(torch.nn.Module):
        def __init__(self, encoder: torch.nn.Module) -> None:
            super().__init__()
            self.encoder = encoder
            channels = encoder.feature_channels
            self.head = torch.nn.Sequential(
                torch.nn.Linear(channels, hidden),
                torch.nn.LayerNorm(hidden),
                torch.nn.GELU(),
                torch.nn.Linear(hidden, num_classes),
            )

        def forward(self, batch: dict[str, Any]) -> torch.Tensor:
            point = {k: batch[k] for k in ("coord", "grid_coord", "feat", "offset")}
            point["grid_size"] = GRID
            out = upcast(self.encoder(point))
            return self.head(out["feat"].float())

    if pretrained:
        encoder = ptv3.load(backbone, head=False, device="cpu", warmup=False)
    else:
        encoder = ptv3.PointTransformerV3.from_preset(backbone)
    model = Segmenter(encoder)
    model.backbone_name = backbone
    return model


__all__ = ["FEATS", "GRID", "IGNORE", "SCALE", "build_input", "build_model", "collate", "inference_crop", "training_crop"]
