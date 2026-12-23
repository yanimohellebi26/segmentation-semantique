"""Évalue un modèle affiné sur une rue entière de Paris-Lille-3D, à pleine résolution.

Chaque point du fichier reçoit une prédiction : le nuage est réduit à une cellule de 5 cm, couvert
de zones qui se chevauchent (les ``max_points`` cellules les plus proches d'un centre), les
probabilités de chaque cellule sont sommées sur les zones qui la contiennent, puis la classe de la
cellule est recopiée sur tous ses points. Les métriques suivent le benchmark : IoU des 9 classes,
points « non classés » exclus.

    python -m segmentation3d.evaluate_npm3d data/npm3d/Lille2.ply --checkpoint runs/x/last.pth \\
        --report reports/utonia_test-lille2.json --save-pred runs/x
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

from .metrics import confusion_matrix, iou_per_class, summarize
from .npm3d import CLASS_NAMES, NUM_CLASSES, class_counts, read_cloud, voxel_keys
from .ptv3_model import GRID, SCALE, build_model, collate, inference_crop


def load_finetuned(path: Path, device: torch.device):
    state = torch.load(path, map_location="cpu", weights_only=False)
    cfg = state["config"]
    model = build_model(cfg["backbone"], NUM_CLASSES, pretrained=False)
    model.load_state_dict(state["model"])
    return model.to(device).eval(), cfg, state.get("step")


@torch.inference_mode()
def predict_cloud(model, cloud, feat: str, max_points: int, angles=(0.0,), inner: float = 0.5, seed: int = 0, device="cuda"):
    """Probabilités par cellule de 5 cm, puis classe de chaque point (``(N,)`` int64)."""
    cells, keys = voxel_keys((cloud.coord.astype(np.float64) * SCALE).astype(np.float32), GRID)
    _, vidx, inverse = np.unique(keys, return_index=True, return_inverse=True)
    vcoord, vrefl, vcells = cloud.coord[vidx], cloud.reflectance[vidx], cells[vidx]
    m = len(vidx)
    tree = cKDTree(vcoord[:, :2])
    probs = np.zeros((m, NUM_CLASSES), dtype=np.float32)
    covered = np.zeros(m, dtype=bool)
    order = np.random.default_rng(seed).permutation(m)
    k = min(max_points, m)
    ptr, crops = 0, 0
    while True:
        while ptr < m and covered[order[ptr]]:
            ptr += 1
        if ptr >= m:
            break
        center = vcoord[order[ptr], :2]
        _, nn = tree.query(center, k=k)
        nn = np.atleast_1d(nn)
        for angle in angles:
            crop = inference_crop(vcoord[nn], vrefl[nn], vcells[nn], center, feat=feat, angle=angle)
            batch = {key: val.to(device) for key, val in collate([crop]).items()}
            probs[nn] += model(batch).float().softmax(1).cpu().numpy()
        covered[nn[: max(1, int(len(nn) * inner))]] = True
        crops += 1
    return probs.argmax(1)[inverse], {"voxels": int(m), "crops": crops}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("clouds", nargs="+", type=Path, help="PLY à évaluer (training_10_classes, ou test sans étiquettes)")
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--report", type=Path, default=None)
    ap.add_argument("--save-pred", type=Path, default=None, help="dossier où écrire <nuage>_pred.npy (uint8, classes 1 à 9)")
    ap.add_argument("--max-points", type=int, default=None, help="taille des zones (défaut : celle de l'entraînement)")
    ap.add_argument("--rotations", type=int, default=1, help="augmentation au test : nombre de rotations autour de z")
    ap.add_argument("--no-labels", action="store_true", help="fichiers de test du benchmark, sans étiquettes")
    args = ap.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg, step = load_finetuned(args.checkpoint, device)
    max_points = args.max_points or cfg["max_points"]
    angles = tuple(2 * np.pi * r / args.rotations for r in range(args.rotations))
    report = {"checkpoint": str(args.checkpoint), "step": step, "train": cfg["train"], "seed": cfg["seed"],
              "backbone": cfg["backbone"], "pretrained": not cfg.get("scratch", False), "feat": cfg["feat"], "max_points": max_points,
              "rotations": args.rotations, "classes": list(CLASS_NAMES), "clouds": {}}
    total = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    for path in args.clouds:
        t0 = time.time()
        cloud = read_cloud(path, with_labels=not args.no_labels)
        pred, info = predict_cloud(model, cloud, cfg["feat"], max_points, angles, device=device)
        info.update(points=len(cloud), seconds=round(time.time() - t0, 1))
        if args.save_pred:
            args.save_pred.mkdir(parents=True, exist_ok=True)
            np.save(args.save_pred / f"{cloud.name}_pred.npy", (pred + 1).astype(np.uint8))
        if not args.no_labels:
            conf = confusion_matrix(cloud.label, pred, NUM_CLASSES)
            total += conf
            iou = iou_per_class(conf)
            per_class = {n: (None if np.isnan(v) else round(float(v), 4)) for n, v in zip(CLASS_NAMES, iou, strict=True)}
            support = dict(zip(CLASS_NAMES, class_counts(cloud.label).tolist(), strict=True))
            info.update(summarize(conf), iou=per_class, support=support, confusion=conf.tolist())
            print(f"{cloud.name}: mIoU {info['mean_iou']:.3f}, OA {info['overall_accuracy']:.3f} "
                  f"({info['crops']} zones, {info['seconds']} s)", flush=True)
            for n, v in zip(CLASS_NAMES, iou, strict=True):
                print(f"  {n:<22} {v:6.3f}", flush=True)
        report["clouds"][cloud.name] = info
    if not args.no_labels and len(args.clouds) > 1:
        report["total"] = summarize(total)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
