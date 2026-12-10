"""Génère ``examples/rue_synthetique.ply`` : une petite scène de rue synthétique (en mètres).

Façade de bâtiment, arbres (tronc + houppier), piétons, poteaux et poubelle,
sans sol (comme les données d'entraînement, dont le sol a été retiré).
Le fichier ne contient aucune donnée Paris-Lille-3D ; il sert à tester la
commande d'inférence. La vérité terrain synthétique est stockée dans la
propriété ``label`` (identifiants Paris-Lille-3D).

    python scripts/make_example_ply.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from segmentation3d.plyio import write_ply  # noqa: E402

BUILDING, PEDESTRIAN, TRASH_CAN, NATURAL, TREE, OTHER = 203000000, 303020000, 303050500, 304000000, 304020000, 100000000


def facade(rng, n, x0, x1, y, height):
    pts = np.column_stack([rng.uniform(x0, x1, n), y + rng.normal(0, 0.02, n), rng.uniform(0, height, n)])
    return pts, np.full(n, BUILDING)


def cylinder(rng, n, cx, cy, radius, z0, z1, label):
    theta = rng.uniform(0, 2 * np.pi, n)
    r = radius * np.sqrt(rng.uniform(0.6, 1.0, n))
    pts = np.column_stack([cx + r * np.cos(theta), cy + r * np.sin(theta), rng.uniform(z0, z1, n)])
    return pts, np.full(n, label)


def crown(rng, n, cx, cy, cz, radius):
    direction = rng.normal(size=(n, 3))
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    r = radius * rng.uniform(0.7, 1.0, n) ** (1 / 3)
    pts = np.array([cx, cy, cz]) + direction * r[:, None] * np.array([1.0, 1.0, 0.8])
    return pts, np.full(n, TREE)


def build_scene(seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    parts = [facade(rng, 5000, 0, 20, 8, 9)]
    for cx in (3.0, 10.0, 17.0):
        parts.append(cylinder(rng, 500, cx, 4.5, 0.18, 0, 2.5, TREE))
        parts.append(crown(rng, 2000, cx, 4.5, 4.2, 2.0))
    for cx, cy in ((6.0, 6.0), (13.5, 5.5)):
        parts.append(cylinder(rng, 600, cx, cy, 0.25, 0, 1.75, PEDESTRIAN))
    parts.append(cylinder(rng, 400, 8.0, 7.0, 0.3, 0, 1.0, TRASH_CAN))
    parts.append(cylinder(rng, 300, 1.0, 3.0, 0.06, 0, 3.5, OTHER))
    parts.append(cylinder(rng, 300, 19.0, 3.0, 0.06, 0, 3.5, OTHER))
    parts.append(cylinder(rng, 800, 15.5, 7.2, 0.6, 0, 0.8, NATURAL))
    points = np.concatenate([p for p, _ in parts])
    labels = np.concatenate([lbl for _, lbl in parts])
    return points, labels


def main() -> None:
    points, labels = build_scene()
    out = Path(__file__).resolve().parents[1] / "examples" / "rue_synthetique.ply"
    write_ply(out, points, extra={"label": labels})
    print(f"{len(points)} points → {out}")


if __name__ == "__main__":
    main()
