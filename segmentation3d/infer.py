"""Inférence en ligne de commande sur un fichier PLY.

Exemple ::

    python -m segmentation3d.infer examples/rue_synthetique.ply \\
        --checkpoint models/best_pointnet2_final_100epochs.pth --output results/

Produit ``<nom>_segmented.ply`` (couleur par classe + propriété ``label``) et
``<nom>_labels.npy``, puis affiche la répartition des classes prédites.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from .classes import class_table
from .inference import predict_labels
from .model import load_checkpoint
from .plyio import read_points, write_ply


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Segmentation sémantique d'un nuage de points PLY avec PointNet++.")
    parser.add_argument("ply_file", type=Path, help="nuage de points d'entrée (.ply, coordonnées en mètres)")
    parser.add_argument("--checkpoint", type=Path, default=Path("models/best_pointnet2_final_100epochs.pth"))
    parser.add_argument("--output", type=Path, default=Path("results"), help="dossier de sortie")
    parser.add_argument("--num-points", type=int, default=1024, help="points par paquet (1024 à l'entraînement)")
    parser.add_argument("--block-size", type=float, default=10.0, help="taille des dalles XY en mètres")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.checkpoint.exists():
        raise SystemExit(
            f"checkpoint introuvable : {args.checkpoint}\n"
            "Les poids ne sont pas versionnés ; voir la section « Poids du modèle » du README."
        )
    points = read_points(args.ply_file)
    model, meta = load_checkpoint(str(args.checkpoint), device=args.device)
    num_classes = meta["num_classes"]
    _, names, palette = class_table(meta.get("label_to_idx"), num_classes)

    start = time.perf_counter()
    labels = predict_labels(
        model,
        points,
        num_classes,
        num_points=args.num_points,
        block_size=args.block_size,
        batch_size=args.batch_size,
        seed=args.seed,
        device=args.device,
    )
    elapsed = time.perf_counter() - start

    args.output.mkdir(parents=True, exist_ok=True)
    stem = args.ply_file.stem
    ply_out = args.output / f"{stem}_segmented.ply"
    npy_out = args.output / f"{stem}_labels.npy"
    write_ply(ply_out, points, colors=palette[labels], extra={"label": labels})
    np.save(npy_out, labels)

    print(f"{len(points)} points segmentés en {elapsed:.1f} s ({args.device}) — modèle {type(model).__name__}, {num_classes} classes")
    counts = np.bincount(labels, minlength=num_classes)
    for idx in np.argsort(-counts):
        if counts[idx]:
            print(f"  {names[idx]:<24} {counts[idx]:>9} points  {100 * counts[idx] / len(points):5.1f} %")
    print(f"→ {ply_out}\n→ {npy_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
