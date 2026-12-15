"""Paris-Lille-3D, version « benchmark » à 10 classes : lecture, sous-échantillonnage et découpage.

Les fichiers ``training_10_classes/*.ply`` (Lille1_1, Lille1_2, Lille2, Paris) portent pour chaque
point ``x, y, z``, ``reflectance`` (0-255) et ``class`` (0 à 9). La classe 0 (« non classé ») n'est
pas évaluée par le benchmark : elle devient ici l'étiquette -1, ignorée par la perte et les
métriques. Les 9 autres classes sont renumérotées de 0 à 8.

Tout ce module est en NumPy (et SciPy pour l'arbre k-d) : il tourne sur CPU, sans le modèle.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .plyio import read_ply

# (nom affiché, couleur RGB) dans l'ordre des classes 1 à 9 du benchmark.
CLASSES = (
    ("sol", (170, 160, 150)),
    ("bâtiment", (37, 125, 224)),
    ("poteau, panneau, feu", (226, 77, 139)),
    ("potelet", (242, 166, 0)),
    ("poubelle", (106, 76, 226)),
    ("barrière", (236, 70, 71)),
    ("piéton", (244, 114, 48)),
    ("voiture", (40, 180, 170)),
    ("végétation", (60, 160, 60)),
)
CLASS_NAMES = tuple(name for name, _ in CLASSES)
NUM_CLASSES = len(CLASSES)
IGNORE = -1
TRAINING_FILES = ("Lille1_1", "Lille1_2", "Lille2", "Paris")


def palette() -> np.ndarray:
    """Couleurs ``(9, 3)`` uint8, plus une dixième ligne grise pour les points ignorés."""
    return np.array([c for _, c in CLASSES] + [(90, 90, 90)], dtype=np.uint8)


def to_train_labels(coarse: np.ndarray) -> np.ndarray:
    """Classes du benchmark (0 à 9) -> étiquettes d'entraînement (-1 pour 0, puis 0 à 8)."""
    coarse = np.asarray(coarse).astype(np.int64)
    if coarse.size and (coarse.min() < 0 or coarse.max() > NUM_CLASSES):
        raise ValueError(f"classe hors de 0..{NUM_CLASSES} : {coarse.min()}..{coarse.max()}")
    return coarse - 1


@dataclass
class Cloud:
    """Un nuage annoté : coordonnées en mètres (décalées pour rester petites), réflectance 0-1."""

    name: str
    coord: np.ndarray  # (N, 3) float32
    reflectance: np.ndarray  # (N,) float32 dans [0, 1]
    label: np.ndarray  # (N,) int64, -1 = ignoré
    offset: np.ndarray  # (3,) float64 retiré des coordonnées d'origine

    def __len__(self) -> int:
        return len(self.coord)


def read_cloud(path: str | Path, with_labels: bool = True) -> Cloud:
    """Lit un PLY Paris-Lille-3D. Les coordonnées sont recentrées sur leur minimum (en float64,
    puis converties en float32) pour garder une précision millimétrique."""
    path = Path(path)
    v = read_ply(path)
    xyz = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float64)
    offset = xyz.min(axis=0)
    coord = (xyz - offset).astype(np.float32)
    refl = v["reflectance"].astype(np.float32)
    if v["reflectance"].dtype == np.uint8:
        refl /= 255.0
    if with_labels:
        label = to_train_labels(v["class"])
    else:
        label = np.full(len(coord), IGNORE, dtype=np.int64)
    return Cloud(path.stem, coord, refl, label, offset)


def voxel_keys(coord: np.ndarray, size: float) -> tuple[np.ndarray, np.ndarray]:
    """Cellule entière de chaque point sur une grille de pas ``size`` et sa clé linéaire unique."""
    cells = np.floor(coord / np.float32(size)).astype(np.int64)
    cells -= cells.min(axis=0)
    dims = cells.max(axis=0) + 1
    keys = (cells[:, 0] * dims[1] + cells[:, 1]) * dims[2] + cells[:, 2]
    return cells, keys


def grid_subsample(
    coord: np.ndarray, size: float, rng: np.random.Generator | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Un point par cellule de ``size`` mètres.

    Retourne ``(index, inverse)`` : ``index`` désigne le point gardé de chaque cellule (le premier
    rencontré, ou un point tiré au hasard si ``rng`` est fourni) et ``inverse[i]`` la ligne de
    ``index`` qui représente le point ``i``. Ainsi ``pred[inverse]`` ramène des prédictions par
    cellule à tous les points d'origine.
    """
    _, keys = voxel_keys(coord, size)
    if rng is not None:
        order = rng.permutation(len(keys))
        _, first, inverse = np.unique(keys[order], return_index=True, return_inverse=True)
        index = order[first]
        inv = np.empty_like(inverse)
        inv[order] = inverse
        return index, inv
    _, index, inverse = np.unique(keys, return_index=True, return_inverse=True)
    return index, inverse


def subsample_cloud(cloud: Cloud, size: float) -> Cloud:
    """Version allégée d'un nuage (un point par cellule de ``size`` m, le premier rencontré)."""
    index, _ = grid_subsample(cloud.coord, size)
    index.sort()
    return Cloud(cloud.name, cloud.coord[index], cloud.reflectance[index], cloud.label[index], cloud.offset)


def class_counts(label: np.ndarray) -> np.ndarray:
    """Nombre de points par classe (les étiquettes -1 sont ignorées)."""
    label = np.asarray(label)
    return np.bincount(label[label >= 0], minlength=NUM_CLASSES)


def rotate_z(coord: np.ndarray, angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    return coord @ rot.T


def local_frame(coord: np.ndarray, center_xy: np.ndarray, ground_quantile: float = 0.02) -> np.ndarray:
    """Recentre une zone : x, y autour de ``center_xy`` et z au-dessus du sol local, estimé par
    un quantile bas des hauteurs (le sol est la surface la plus basse d'une rue)."""
    out = coord.astype(np.float32, copy=True)
    out[:, :2] -= center_xy.astype(np.float32)
    if len(out):
        out[:, 2] -= np.quantile(out[:, 2], ground_quantile)
    return out


def nearest_xy(coord: np.ndarray, center_xy: np.ndarray, k: int) -> np.ndarray:
    """Indices des ``k`` points les plus proches de ``center_xy`` en distance horizontale."""
    if len(coord) <= k:
        return np.arange(len(coord))
    d2 = ((coord[:, :2] - center_xy) ** 2).sum(axis=1)
    return np.argpartition(d2, k - 1)[:k]
