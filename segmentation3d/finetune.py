"""Affine Point Transformer V3 (poids Utonia) sur des rues de Paris-Lille-3D.

Exemple (une rue entière, Lille2, tenue à l'écart pour l'évaluation) ::

    python -m segmentation3d.finetune --data data/npm3d --train Lille1_1 Lille1_2 Paris \\
        --out runs/utonia_test-lille2

Les hyperparamètres par défaut reprennent la recette d'affinage de Pointcept (AdamW, OneCycle,
entropie croisée + Lovász, taux réduit d'un facteur 10 sur l'encodeur pré-entraîné). Ils sont
fixés avant toute évaluation : aucune rue de test ne sert à les régler, et c'est le modèle de la
dernière étape qui est évalué.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .lovasz import lovasz_softmax
from .metrics import confusion_matrix, iou_per_class
from .npm3d import IGNORE, NUM_CLASSES, read_cloud, subsample_cloud
from .ptv3_model import build_model, collate, training_crop


class CropDataset(torch.utils.data.Dataset):
    """Zones circulaires tirées dans les nuages d'entraînement. Une fois sur deux (``balance``), le
    centre est un point d'une classe tirée uniformément, pour que les potelets, poubelles et
    piétons apparaissent aussi souvent que les façades."""

    def __init__(self, clouds, length: int, radius: float, max_points: int, feat: str, seed: int, balance: float = 0.5,
                 first: int = 0):
        self.clouds, self.first = clouds, first
        from scipy.spatial import cKDTree  # requirements-ptv3.txt : inutile aux tests

        self.trees = [cKDTree(c.coord[:, :2]) for c in clouds]
        self.by_class = [[np.flatnonzero(c.label == k) for k in range(NUM_CLASSES)] for c in clouds]
        sizes = np.array([len(c) for c in clouds], dtype=np.float64)
        self.cloud_p = sizes / sizes.sum()
        self.length, self.radius, self.max_points = length, radius, max_points
        self.feat, self.seed, self.balance = feat, seed, balance

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, i: int) -> dict[str, np.ndarray]:
        rng = np.random.default_rng((self.seed, self.first + i))
        if rng.random() < self.balance:
            k = int(rng.integers(NUM_CLASSES))
            owners = [ci for ci, per in enumerate(self.by_class) if len(per[k])]
            ci = owners[int(rng.integers(len(owners)))]
            pool = self.by_class[ci][k]
            p = pool[int(rng.integers(len(pool)))]
        else:
            ci = int(rng.choice(len(self.clouds), p=self.cloud_p))
            p = int(rng.integers(len(self.clouds[ci])))
        cloud = self.clouds[ci]
        center = cloud.coord[p, :2]
        idx = np.asarray(self.trees[ci].query_ball_point(center, self.radius), dtype=np.int64)
        return training_crop(
            cloud.coord[idx], cloud.reflectance[idx], cloud.label[idx], center, rng, self.max_points, feat=self.feat
        )


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, required=True, help="dossier des PLY training_10_classes")
    ap.add_argument("--train", nargs="+", required=True, help="nuages d'entraînement (Lille1_1, Lille1_2, Lille2, Paris)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--backbone", default="utonia", help="preset de point-transformer-v3 (utonia, sonata, ptv3...)")
    ap.add_argument("--scratch", action="store_true", help="initialisation aléatoire au lieu des poids pré-entraînés")
    ap.add_argument("--feat", default="geom", choices=("geom", "refl"))
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--max-points", type=int, default=100_000)
    ap.add_argument("--radius", type=float, default=20.0, help="rayon de la zone tirée, en mètres")
    ap.add_argument("--pre-grid", type=float, default=0.02, help="sous-échantillonnage initial des nuages, en mètres")
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--encoder-lr-scale", type=float, default=0.1,
                    help="taux de l'encodeur pré-entraîné ; avec --scratch, taux de ses blocs d'attention seulement")
    ap.add_argument("--weight-decay", type=float, default=0.02)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--resume", type=Path, default=None)
    return ap.parse_args(argv)


def param_groups(model, lr: float, encoder_scale: float, scratch: bool) -> list[dict]:
    """Taux d'apprentissage par groupe. Pré-entraîné : tout l'encodeur va moins vite que la tête.
    Sans pré-entraînement : seuls les blocs d'attention vont moins vite, comme dans les recettes
    PTv3 de Pointcept (``param_dicts=[dict(keyword="block", ...)]``). Au taux plein, les blocs
    font diverger le réseau dès que le taux atteint son maximum : il finit par tout classer « sol »."""
    slow, fast = [], list(model.head.parameters())
    for name, param in model.encoder.named_parameters():
        (fast if scratch and "block" not in name else slow).append(param)
    if not slow:
        raise ValueError("aucun paramètre dans le groupe lent : noms de l'encodeur inattendus")
    return [{"params": slow, "lr": lr * encoder_scale}, {"params": fast, "lr": lr}]


def main(argv=None) -> None:
    args = parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")

    t0 = time.time()
    clouds = [subsample_cloud(read_cloud(args.data / f"{name}.ply"), args.pre_grid) for name in args.train]
    for c in clouds:
        print(f"{c.name}: {len(c):,} points après grille de {args.pre_grid} m", flush=True)
    print(f"lecture : {time.time() - t0:.0f} s", flush=True)
    state = torch.load(args.resume, map_location="cpu", weights_only=False) if args.resume else None
    start = state["step"] if state else 0
    dataset = CropDataset(clouds, (args.steps - start) * args.batch, args.radius, args.max_points, args.feat, args.seed,
                          first=start * args.batch)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=args.batch, shuffle=False, num_workers=args.workers, collate_fn=collate,
        persistent_workers=args.workers > 0, prefetch_factor=4 if args.workers > 0 else None, pin_memory=True,
    )

    model = build_model(args.backbone, NUM_CLASSES, pretrained=not args.scratch).to(device)
    model.train()
    groups = param_groups(model, args.lr, args.encoder_lr_scale, args.scratch)
    optimizer = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=[g["lr"] for g in groups], total_steps=args.steps, pct_start=0.05,
        anneal_strategy="cos", div_factor=10.0, final_div_factor=1000.0,
    )
    if state is not None:
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        print(f"reprise à l'étape {start}", flush=True)

    config = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    (args.out / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False))
    log = open(args.out / "train_log.jsonl", "a")
    conf = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    tick = time.time()

    def save(step: int) -> None:
        state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                 "step": step, "config": config}
        torch.save(state, args.out / "last.pth.tmp")
        (args.out / "last.pth.tmp").replace(args.out / "last.pth")

    step = start
    for batch in loader:
        if step >= args.steps:
            break
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        logits = model(batch)
        label = batch["label"]
        ce = F.cross_entropy(logits, label, ignore_index=IGNORE)
        lov = lovasz_softmax(logits, label, IGNORE)
        loss = ce + lov
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()
        step += 1
        conf += confusion_matrix(label.cpu().numpy(), logits.argmax(1).cpu().numpy(), NUM_CLASSES)
        if step % args.log_every == 0 or step == args.steps:
            dt = (time.time() - tick) / args.log_every
            tick = time.time()
            iou = iou_per_class(conf)
            rec = {
                "step": step, "loss": round(loss.item(), 4), "ce": round(ce.item(), 4), "lovasz": round(lov.item(), 4),
                "lr": scheduler.get_last_lr()[-1], "s_per_step": round(dt, 3),
                "train_miou": round(float(np.nanmean(iou)), 4), "points": int(len(label)),
                "gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1),
            }
            conf[:] = 0
            log.write(json.dumps(rec) + "\n")
            log.flush()
            eta = (args.steps - step) * dt / 3600
            print(f"{step}/{args.steps} loss {rec['loss']:.3f} mIoU(train) {rec['train_miou']:.3f} "
                  f"{dt:.2f} s/étape, reste {eta:.1f} h, {rec['gpu_gb']} Go", flush=True)
            if not math.isfinite(rec["loss"]):
                raise SystemExit("perte non finie : arrêt")
        if step % args.save_every == 0:
            save(step)
    save(step)
    print(f"terminé en {(time.time() - t0) / 3600:.1f} h", flush=True)


if __name__ == "__main__":
    main()
