"""Référence : le PointNet++ de 2025 (même architecture, ``model.PointNet2``) réentraîné sur les
mêmes rues, avec les mêmes zones, la même perte et la même évaluation que Point Transformer V3.

Deux corrections par rapport à 2025 : le sol fait partie des données, et les coordonnées sont
divisées par ``--coord-div`` (5 par défaut). Les rayons de voisinage de PointNet++ (0,1 à 0,8)
ont été pensés pour des blocs normalisés à 1 m ; appliqués en mètres à des blocs de 10 m, ils
limitaient le plus grand voisinage à 80 cm. Divisés par 5, ils couvrent 0,5 à 4 m.

    python -m segmentation3d.baseline_pointnet2 train --data data/npm3d --train Lille1_1 Lille1_2 Paris --out runs/pn2
    python -m segmentation3d.baseline_pointnet2 evaluate data/npm3d/Lille2.ply --checkpoint runs/pn2/last.pth --report r.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree

from .lovasz import lovasz_softmax
from .metrics import confusion_matrix, iou_per_class, summarize
from .model import PointNet2
from .npm3d import CLASS_NAMES, IGNORE, NUM_CLASSES, class_counts, grid_subsample, local_frame, read_cloud, rotate_z, subsample_cloud


def sample_points(n_avail: int, n: int, rng: np.random.Generator) -> np.ndarray:
    return rng.choice(n_avail, n, replace=n_avail < n)


class Crops(torch.utils.data.Dataset):
    def __init__(self, clouds, length, radius, num_points, coord_div, seed, balance=0.5):
        self.clouds, self.length, self.radius, self.num_points = clouds, length, radius, num_points
        self.coord_div, self.seed, self.balance = coord_div, seed, balance
        self.trees = [cKDTree(c.coord[:, :2]) for c in clouds]
        self.by_class = [[np.flatnonzero(c.label == k) for k in range(NUM_CLASSES)] for c in clouds]
        sizes = np.array([len(c) for c in clouds], dtype=np.float64)
        self.cloud_p = sizes / sizes.sum()

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        rng = np.random.default_rng((self.seed, i))
        if rng.random() < self.balance:
            k = int(rng.integers(NUM_CLASSES))
            owners = [ci for ci, per in enumerate(self.by_class) if len(per[k])]
            ci = owners[int(rng.integers(len(owners)))]
            p = self.by_class[ci][k][int(rng.integers(len(self.by_class[ci][k])))]
        else:
            ci = int(rng.choice(len(self.clouds), p=self.cloud_p))
            p = int(rng.integers(len(self.clouds[ci])))
        cloud = self.clouds[ci]
        center = cloud.coord[p, :2]
        idx = np.asarray(self.trees[ci].query_ball_point(center, self.radius), dtype=np.int64)
        pts = local_frame(cloud.coord[idx], center)
        pts = rotate_z(pts, rng.uniform(0, 2 * np.pi))
        if rng.random() < 0.5:
            pts[:, 0] = -pts[:, 0]
        pts *= np.float32(rng.uniform(0.9, 1.1))
        keep, _ = grid_subsample(pts, 0.05, rng)
        keep = keep[sample_points(len(keep), self.num_points, rng)]
        return torch.from_numpy(pts[keep] / self.coord_div), torch.from_numpy(cloud.label[idx][keep])


def train(args) -> None:
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    clouds = [subsample_cloud(read_cloud(args.data / f"{n}.ply"), 0.02) for n in args.train]
    data = Crops(clouds, args.steps * args.batch, args.radius, args.num_points, args.coord_div, args.seed)
    loader = torch.utils.data.DataLoader(data, batch_size=args.batch, num_workers=args.workers, persistent_workers=True,
                                         prefetch_factor=4, pin_memory=device.type == "cuda")
    model = PointNet2(NUM_CLASSES).to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr, total_steps=args.steps, pct_start=0.05)
    config = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items() if k != "func"}
    (args.out / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False))
    log = open(args.out / "train_log.jsonl", "a")
    conf = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    tick, step = time.time(), 0
    for xyz, label in loader:
        xyz, label = xyz.to(device), label.to(device).reshape(-1)
        logp = model(xyz).reshape(-1, NUM_CLASSES)
        loss = F.nll_loss(logp, label, ignore_index=IGNORE) + lovasz_softmax(logp, label, IGNORE)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()
        step += 1
        conf += confusion_matrix(label.cpu().numpy(), logp.argmax(1).cpu().numpy(), NUM_CLASSES)
        if step % 25 == 0 or step == args.steps:
            dt = (time.time() - tick) / 25
            tick = time.time()
            rec = {"step": step, "loss": round(loss.item(), 4), "train_miou": round(float(np.nanmean(iou_per_class(conf))), 4),
                   "s_per_step": round(dt, 3)}
            conf[:] = 0
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(f"{step}/{args.steps} loss {rec['loss']:.3f} mIoU(train) {rec['train_miou']:.3f} {dt:.2f} s/étape", flush=True)
        if step % 1000 == 0 or step == args.steps:
            torch.save({"model": model.state_dict(), "step": step, "config": config}, args.out / "last.pth")


@torch.inference_mode()
def evaluate(args) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = state["config"]
    model = PointNet2(NUM_CLASSES)
    model.load_state_dict(state["model"])
    model.to(device).eval()
    report = {"checkpoint": str(args.checkpoint), "train": cfg["train"], "seed": cfg["seed"], "model": "PointNet++ (2025)", "clouds": {}}
    rng = np.random.default_rng(0)
    group = 8
    for path in args.clouds:
        t0 = time.time()
        cloud = read_cloud(path)
        vidx, inverse = grid_subsample(cloud.coord, 0.05)
        vcoord = cloud.coord[vidx]
        tree = cKDTree(vcoord[:, :2])
        probs = np.zeros((len(vidx), NUM_CLASSES), dtype=np.float32)
        covered = np.zeros(len(vidx), dtype=bool)
        order, ptr = rng.permutation(len(vidx)), 0
        n = cfg["num_points"]
        while True:
            while ptr < len(order) and covered[order[ptr]]:
                ptr += 1
            if ptr >= len(order):
                break
            center = vcoord[order[ptr], :2]
            idx = np.asarray(tree.query_ball_point(center, cfg["radius"]), dtype=np.int64)
            pts = local_frame(vcoord[idx], center) / cfg["coord_div"]
            perm = rng.permutation(len(idx))
            chunks = [perm[s:s + n] for s in range(0, len(perm), n)]
            batch = np.stack([np.concatenate([c, rng.choice(c, n - len(c))]) if len(c) < n else c for c in chunks])
            s = 0
            while s < len(batch):  # par petits groupes : une rue dense donne des dizaines de morceaux
                part = batch[s:s + group]
                try:
                    out = model(torch.from_numpy(pts[part]).to(device)).exp().cpu().numpy()
                except torch.cuda.OutOfMemoryError:
                    if group == 1:
                        raise
                    group //= 2  # GPU partagé : on réduit le groupe au lieu d'abandonner la rue
                    torch.cuda.empty_cache()
                    continue
                np.add.at(probs, idx[part.ravel()], out.reshape(-1, NUM_CLASSES))
                s += len(part)
            inner = np.linalg.norm(vcoord[idx, :2] - center, axis=1) < cfg["radius"] / 2
            covered[idx[inner]] = True
            covered[order[ptr]] = True
        pred = probs.argmax(1)[inverse]
        conf = confusion_matrix(cloud.label, pred, NUM_CLASSES)
        iou = iou_per_class(conf)
        info = {**summarize(conf), "points": len(cloud), "seconds": round(time.time() - t0, 1),
                "iou": {k: (None if np.isnan(v) else round(float(v), 4)) for k, v in zip(CLASS_NAMES, iou, strict=True)},
                "support": dict(zip(CLASS_NAMES, class_counts(cloud.label).tolist(), strict=True)), "confusion": conf.tolist()}
        report["clouds"][cloud.name] = info
        print(f"{cloud.name}: mIoU {info['mean_iou']:.3f}, OA {info['overall_accuracy']:.3f}", flush=True)
        if args.save_pred:
            args.save_pred.mkdir(parents=True, exist_ok=True)
            np.save(args.save_pred / f"{cloud.name}_pred.npy", (pred + 1).astype(np.uint8))
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", type=Path, required=True)
    t.add_argument("--train", nargs="+", required=True)
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--steps", type=int, default=8000)
    t.add_argument("--batch", type=int, default=16)
    t.add_argument("--num-points", type=int, default=8192)
    t.add_argument("--radius", type=float, default=10.0)
    t.add_argument("--coord-div", type=float, default=5.0)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--workers", type=int, default=12)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--device", default="cuda", help="cpu : seulement pour vérifier la chaîne sur quelques étapes")
    t.set_defaults(func=train)
    e = sub.add_parser("evaluate")
    e.add_argument("clouds", nargs="+", type=Path)
    e.add_argument("--checkpoint", type=Path, required=True)
    e.add_argument("--report", type=Path)
    e.add_argument("--save-pred", type=Path)
    e.set_defaults(func=evaluate)
    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
