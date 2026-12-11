"""Génère les images du README à partir des blocs de test et du rapport d'évaluation.

- ``docs/blocs_test.png`` : vérité terrain, prédiction et erreurs sur cinq blocs de test ;
- ``docs/rotation_bloc_test.gif`` : un bloc de test en rotation, vérité terrain et prédiction ;
- ``docs/iou_par_classe.png`` : IoU par classe lu dans ``reports/test_metrics_pointnet2_12classes.json``.

Les prédictions suivent exactement le protocole de ``segmentation3d.evaluate``
(même graine par bloc), donc les images correspondent aux métriques publiées.
Les données Paris-Lille-3D et les poids ne sont pas versionnés : le script ne
tourne que sur une copie de travail qui les contient (CPU, moins d'une minute).

    python scripts/render_readme_figures.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from segmentation3d.classes import RAW_TO_INDEX, class_table, remap_labels  # noqa: E402
from segmentation3d.inference import predict_labels  # noqa: E402
from segmentation3d.model import load_checkpoint  # noqa: E402

# Blocs de 10 m × 10 m choisis pour montrer des réussites et l'échec principal (bâtiment → arbre).
BLOCKS = ("lille1_block_277", "paris_block_59", "lille1_block_11", "lille1_block_312", "lille1_block_63")
GIF_BLOCK = "lille1_block_312"

INK, INK_2, GRID, BASELINE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BAR = "#257de0"
CORRECT, WRONG = "#d4d4d4", "#dc3c3d"
FONT = {"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 9, "text.color": INK}


def pct(x: float) -> str:
    """Pourcentage à la française : ``0.232 -> '23,2 %'``."""
    return f"{100 * x:.1f} %".replace(".", ",")


def predict_block(model, num_classes: int, label_to_idx: dict[int, int], path: Path, seed: int):
    block = np.load(path, allow_pickle=True)
    points = block["points"].astype(np.float64)
    truth = remap_labels(block["labels"], label_to_idx)
    pred = predict_labels(model, points, num_classes, num_points=1024, block_size=None, batch_size=16, seed=seed)
    return points, truth, pred, str(block["city"])


def subsample(n: int, max_points: int, rng: np.random.Generator) -> np.ndarray:
    return np.arange(n) if n <= max_points else np.sort(rng.choice(n, max_points, replace=False))


def setup_axis(ax, points: np.ndarray, elev: float = 18, azim: float = -60, zoom: float = 1.0) -> None:
    lo, hi = points.min(axis=0), points.max(axis=0)
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect(np.maximum(hi - lo, 0.5), zoom=zoom)
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()


def scatter(ax, points: np.ndarray, colors: np.ndarray, size: float = 0.6) -> None:
    ax.scatter(points[:, 0], points[:, 1], points[:, 2], c=colors, s=size, linewidths=0, depthshade=False)


def render_blocks(samples, names, palette, out: Path) -> None:
    rng = np.random.default_rng(0)
    shown = sorted({int(c) for _, truth, pred, _, _ in samples for c in np.concatenate([truth, pred]) if c >= 0})
    fig = plt.figure(figsize=(13, 8.4), dpi=100)
    row_titles = ("Vérité terrain", "Prédiction PointNet++", "Erreurs")
    for col, (points, truth, pred, city, name) in enumerate(samples):
        idx = subsample(len(points), 12000, rng)
        p, t, q = points[idx], truth[idx], pred[idx]
        colors = (
            palette[np.clip(t, 0, None)] / 255,
            palette[q] / 255,
            np.where((t == q)[:, None], matplotlib.colors.to_rgb(CORRECT), matplotlib.colors.to_rgb(WRONG)),
        )
        acc = float((truth == pred).mean())
        for row in range(3):
            ax = fig.add_subplot(3, len(samples), row * len(samples) + col + 1, projection="3d")
            setup_axis(ax, p)
            scatter(ax, p, colors[row])
            if row == 0:
                ax.set_title(f"{city} · {name.split('_')[-1]}\n{len(points):,} points".replace(",", " "), fontsize=9, color=INK)
            if row == 2:
                label = f"{acc:.0%} des points corrects".replace("%", " %")
                ax.text2D(0.5, -0.02, label, transform=ax.transAxes, ha="center", fontsize=9, color=INK)
            if col == 0:
                ax.text2D(-0.08, 0.5, row_titles[row], transform=ax.transAxes, rotation=90, va="center", ha="center",
                          fontsize=10, color=INK, fontweight="bold")  # fmt: skip
    handles = [Line2D([], [], marker="o", ls="", ms=7, mfc=palette[c] / 255, mec="none", label=names[c]) for c in shown]
    handles += [
        Line2D([], [], marker="o", ls="", ms=7, mfc=CORRECT, mec="none", label="point correct"),
        Line2D([], [], marker="o", ls="", ms=7, mfc=WRONG, mec="none", label="point mal classé"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles) // 2 + len(handles) % 2, frameon=False,
               fontsize=9, labelcolor=INK, handletextpad=0.3, columnspacing=1.2)  # fmt: skip
    fig.suptitle("Blocs de test (10 m × 10 m, Paris-Lille-3D) : vérité terrain, prédiction et erreurs", fontsize=11, color=INK)
    fig.text(0.5, 0.075, "Points colorés par classe ; le sol a été retiré du jeu de données lors de la préparation.",
             ha="center", fontsize=8, color=INK_2)  # fmt: skip
    fig.subplots_adjust(left=0.04, right=0.99, top=0.9, bottom=0.11, wspace=0.0, hspace=0.05)
    fig.savefig(out, facecolor="white")
    plt.close(fig)


def render_gif(points, truth, pred, palette, names, out: Path, frames: int = 36) -> None:
    rng = np.random.default_rng(1)
    idx = subsample(len(points), 9000, rng)
    p, t, q = points[idx], truth[idx], pred[idx]
    fig = plt.figure(figsize=(7.2, 4.6), dpi=80)
    axes = []
    for i, (title, labels) in enumerate((("Vérité terrain", t), ("Prédiction PointNet++", q))):
        ax = fig.add_subplot(1, 2, i + 1, projection="3d")
        setup_axis(ax, p, elev=15, zoom=0.95)
        scatter(ax, p, palette[np.clip(labels, 0, None)] / 255, size=0.8)
        ax.set_title(title, fontsize=10, color=INK)
        axes.append(ax)
    shown = sorted({int(c) for c in np.concatenate([truth, pred]) if c >= 0})
    handles = [Line2D([], [], marker="o", ls="", ms=6, mfc=palette[c] / 255, mec="none", label=names[c]) for c in shown]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=8, labelcolor=INK)
    fig.subplots_adjust(left=0, right=1, top=0.93, bottom=0.1, wspace=0)

    def update(frame: int):
        for ax in axes:
            ax.view_init(elev=15, azim=-60 + frame * 360 / frames)
        return axes

    anim = FuncAnimation(fig, update, frames=frames, blit=False)
    anim.save(out, writer=PillowWriter(fps=12))
    plt.close(fig)


def render_iou(report: dict, out: Path) -> None:
    rows = [r for r in report["per_class"] if r["support"] > 0]
    rows.sort(key=lambda r: r["iou"])
    fig, ax = plt.subplots(figsize=(6.4, 3.9), dpi=130)
    y = np.arange(len(rows))
    ax.barh(y, [r["iou"] * 100 for r in rows], height=0.62, color=BAR)
    for yi, r in zip(y, rows, strict=True):
        ax.text(r["iou"] * 100 + 1, yi, f"{r['iou']:.0%}".replace("%", " %"), va="center", fontsize=8, color=INK)
    ax.set_yticks(y, [f"{r['name']}  ({r['support'] / 1e3:,.0f} k pts)".replace(",", " ") for r in rows], fontsize=8, color=INK)
    ax.set_xlim(0, 100)
    ax.set_xlabel("IoU sur le jeu de test (%)", fontsize=8, color=INK_2)
    ax.xaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", colors=INK_2, labelsize=8, length=0)
    ax.tick_params(axis="y", length=0)
    for side in ("top", "right", "bottom"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(BASELINE)
    n_pts = f"{report['num_points_evaluated'] / 1e6:.1f}".replace(".", ",")
    ax.set_title("IoU par classe — PointNet++ (12 classes), blocs de test", fontsize=10, color=INK, loc="left")
    fig.text(0.01, 0.01,
             f"mIoU {pct(report['mean_iou'])} sur les {report['classes_present']} classes présentes · précision globale "
             f"{pct(report['overall_accuracy'])} · {n_pts} M points",
             fontsize=7.5, color=INK_2)  # fmt: skip
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out, facecolor="white")
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/final_dataset/test")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "models/best_pointnet2_final_100epochs.pth")
    parser.add_argument("--report", type=Path, default=ROOT / "reports/test_metrics_pointnet2_12classes.json")
    parser.add_argument("--out", type=Path, default=ROOT / "docs")
    args = parser.parse_args(argv)

    plt.rcParams.update(FONT)
    args.out.mkdir(parents=True, exist_ok=True)
    render_iou(json.loads(args.report.read_text(encoding="utf-8")), args.out / "iou_par_classe.png")

    model, meta = load_checkpoint(str(args.checkpoint), device="cpu")
    num_classes = meta["num_classes"]
    label_to_idx = {int(k): int(v) for k, v in (meta.get("label_to_idx") or RAW_TO_INDEX).items()}
    _, names, palette = class_table(label_to_idx, num_classes)
    # Même graine que segmentation3d.evaluate : graine 0 + rang du bloc dans le dossier trié.
    order = {path.stem: i for i, path in enumerate(sorted(args.data_dir.glob("*.npz")))}
    samples = []
    for name in BLOCKS:
        points, truth, pred, city = predict_block(model, num_classes, label_to_idx, args.data_dir / f"{name}.npz", order[name])
        samples.append((points, truth, pred, city, name))
        print(f"{name}: {len(points)} points, {np.mean(truth == pred):.1%} corrects")
    render_blocks(samples, names, palette, args.out / "blocs_test.png")
    gif = next(s for s in samples if s[4] == GIF_BLOCK)
    render_gif(gif[0], gif[1], gif[2], palette, names, args.out / "rotation_bloc_test.gif")
    for path in sorted(args.out.iterdir()):
        print(f"→ {path.relative_to(ROOT)} ({path.stat().st_size / 1e3:.0f} ko)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
