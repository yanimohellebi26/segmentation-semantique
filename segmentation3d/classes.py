"""Classes sémantiques et couleurs d'affichage.

Les étiquettes brutes sont les identifiants à 9 chiffres de la nomenclature
Paris-Lille-3D (voir ``classes.xml``). Le modèle principal (12 classes) les
renumérote de 0 à 11 ; cette table reprend le ``label_to_idx`` stocké dans son
checkpoint.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

# Identifiant Paris-Lille-3D -> (nom affiché, couleur RGB 0-255).
# Ordre = indice de classe du modèle à 12 classes.
PARIS_LILLE_12 = (
    (100000000, "autre", (150, 150, 150)),
    (203000000, "bâtiment", (214, 96, 77)),
    (302020600, "panneau de circulation", (255, 217, 47)),
    (302020700, "panneau publicitaire", (247, 129, 191)),
    (302020900, "poubelle fixe", (166, 86, 40)),
    (302030200, "barrière", (255, 127, 0)),
    (302040700, "console d'éclairage", (255, 255, 153)),
    (303020000, "piéton", (228, 26, 28)),
    (303030204, "vélo garé", (55, 126, 184)),
    (303050500, "poubelle mobile", (152, 78, 163)),
    (304000000, "végétation (autre)", (166, 216, 84)),
    (304020000, "arbre", (27, 120, 55)),
)

RAW_TO_INDEX: dict[int, int] = {raw: i for i, (raw, _, _) in enumerate(PARIS_LILLE_12)}
CLASS_NAMES: list[str] = [name for _, name, _ in PARIS_LILLE_12]
PALETTE: np.ndarray = np.array([rgb for _, _, rgb in PARIS_LILLE_12], dtype=np.uint8)

IGNORE_INDEX = -1


def class_table(label_to_idx: Mapping[int, int] | None, num_classes: int) -> tuple[list[int | None], list[str], np.ndarray]:
    """Identifiants bruts, noms et couleurs des classes d'un modèle, d'après le ``label_to_idx`` de son checkpoint."""
    raw_ids: list[int | None] = [None] * num_classes
    for raw, idx in (label_to_idx or {}).items():
        raw_ids[int(idx)] = int(raw)
    known = {raw: (name, rgb) for raw, name, rgb in PARIS_LILLE_12}
    names = [known[r][0] if r in known else f"classe {i}" for i, r in enumerate(raw_ids)]
    fallback = (np.array(list(np.ndindex(4, 4, 4)), dtype=np.int64) * 85)[1:]  # couleurs distinctes de secours
    palette = np.array(
        [known[r][1] if r in known else fallback[(i * 7) % len(fallback)] for i, r in enumerate(raw_ids)],
        dtype=np.uint8,
    )
    return raw_ids, names, palette


def remap_labels(raw_labels: np.ndarray, mapping: Mapping[int, int] = RAW_TO_INDEX) -> np.ndarray:
    """Convertit des identifiants Paris-Lille-3D en indices de classe (``IGNORE_INDEX`` si inconnus)."""
    raw_labels = np.asarray(raw_labels)
    out = np.full(raw_labels.shape, IGNORE_INDEX, dtype=np.int64)
    for raw, idx in mapping.items():
        out[raw_labels == raw] = idx
    return out


def colorize(labels: np.ndarray, palette: np.ndarray = PALETTE) -> np.ndarray:
    """Couleurs ``(N, 3)`` uint8 ; les indices hors palette sont affichés en noir."""
    labels = np.asarray(labels)
    colors = np.zeros((len(labels), 3), dtype=np.uint8)
    valid = (labels >= 0) & (labels < len(palette))
    colors[valid] = palette[labels[valid]]
    return colors
