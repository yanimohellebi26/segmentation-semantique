"""Évaluation d'un checkpoint sur un jeu de blocs ``.npz`` (``points``, ``labels`` bruts Paris-Lille-3D).

Chaque point de chaque bloc reçoit une prédiction (voir ``inference.py``) ;
les métriques sont calculées sur l'ensemble des points du jeu.

    python -m segmentation3d.evaluate data/final_dataset/test \\
        --checkpoint models/best_pointnet2_final_100epochs.pth --report reports/test_metrics.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from .classes import RAW_TO_INDEX, class_table, remap_labels
from .inference import predict_labels
from .metrics import confusion_matrix, iou_per_class, summarize
from .model import load_checkpoint


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def evaluate(
    data_dir: Path,
    checkpoint: Path,
    num_points: int = 1024,
    batch_size: int = 16,
    seed: int = 0,
    device: str = "cpu",
) -> dict:
    model, meta = load_checkpoint(str(checkpoint), device=device)
    num_classes = meta["num_classes"]
    label_to_idx = {int(k): int(v) for k, v in (meta.get("label_to_idx") or RAW_TO_INDEX).items()}
    raw_ids, names, _ = class_table(label_to_idx, num_classes)
    files = sorted(Path(data_dir).glob("*.npz"))
    if not files:
        raise SystemExit(f"aucun fichier .npz dans {data_dir}")

    conf = np.zeros((num_classes, num_classes), dtype=np.int64)
    ignored = 0
    start = time.perf_counter()
    for i, path in enumerate(files):
        block = np.load(path, allow_pickle=True)
        points = block["points"].astype(np.float64)
        labels = remap_labels(block["labels"], label_to_idx)
        # Une graine par bloc : le résultat ne dépend pas de l'ordre de traitement.
        pred = predict_labels(
            model, points, num_classes,
            num_points=num_points, block_size=None, batch_size=batch_size, seed=seed + i, device=device,
        )  # fmt: skip
        conf += confusion_matrix(labels, pred, num_classes)
        ignored += int((labels < 0).sum())
    elapsed = time.perf_counter() - start

    iou = iou_per_class(conf)
    support = conf.sum(axis=1)
    return {
        "checkpoint": checkpoint.name,
        "checkpoint_sha256": sha256(checkpoint),
        "architecture": type(model).__name__,
        "data_dir": str(data_dir),
        "num_blocks": len(files),
        "num_points_evaluated": int(conf.sum()),
        "num_points_ignored": ignored,
        "protocol": (
            "chaque bloc est réparti aléatoirement en paquets de "
            f"{num_points} points centrés (sans mise à l'échelle) ; chaque point est prédit ; graine {seed}"
        ),
        **summarize(conf),
        "per_class": [
            {
                "index": c,
                "raw_id": raw_ids[c],
                "name": names[c],
                "support": int(support[c]),
                "iou": None if np.isnan(iou[c]) else float(iou[c]),
                "recall": None if support[c] == 0 else float(conf[c, c] / support[c]),
                "predicted": int(conf[:, c].sum()),
            }
            for c in range(num_classes)
        ],
        "confusion_matrix": conf.tolist(),
        "elapsed_seconds": round(elapsed, 1),
        "device": device,
        "torch_version": torch.__version__,
    }


def _thousands(n: int) -> str:
    return f"{n:,}".replace(",", " ")


def to_markdown(report: dict) -> str:
    lines = [
        f"**{report['checkpoint']}** — {report['num_blocks']} blocs, {_thousands(report['num_points_evaluated'])} points",
        "",
        f"Précision globale : **{report['overall_accuracy']:.1%}** · mIoU ({report['classes_present']} classes présentes) : "
        f"**{report['mean_iou']:.1%}** · précision moyenne par classe : **{report['mean_class_accuracy']:.1%}**",
        "",
        "| Classe | Points (vérité) | IoU | Rappel |",
        "|---|---:|---:|---:|",
    ]
    for row in sorted(report["per_class"], key=lambda r: -r["support"]):
        if row["support"] == 0:
            continue
        lines.append(f"| {row['name']} | {_thousands(row['support'])} | {row['iou']:.1%} | {row['recall']:.1%} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Évalue un checkpoint PointNet++ sur un dossier de blocs .npz.")
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=Path("models/best_pointnet2_final_100epochs.pth"))
    parser.add_argument("--report", type=Path, help="fichier JSON de sortie")
    parser.add_argument("--num-points", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)

    report = evaluate(args.data_dir, args.checkpoint, args.num_points, args.batch_size, args.seed, args.device)
    print(to_markdown(report))
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"\n→ {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
