"""Prépare la démo web statique (dossier ``demo/``) : relecture des prédictions de PointNet++.

Pour chaque bloc de test de ``BLOCKS`` (ceux des figures du README), le script :

- prédit chaque point avec le checkpoint, selon le protocole de ``segmentation3d.evaluate``
  (même graine par bloc), donc les vues correspondent aux métriques publiées ;
- rend ``FRAMES`` vues en rotation autour de l'axe vertical pour la vérité terrain, la
  prédiction et les erreurs, assemblées en planches WebP ``demo/assets/blocks/<bloc>-<mode>.webp`` ;
- écrit les comptes par bloc et les métriques globales (lues dans le rapport d'évaluation)
  dans ``demo/assets/demo.json``.

La démo ne publie que des images rendues et des comptes de points : aucune coordonnée
de point Paris-Lille-3D n'est redistribuée. Il faut les blocs de test et les poids
(non versionnés) ; CPU, environ deux minutes.

    python scripts/build_demo.py
    python scripts/build_demo.py --skip-render   # ne réécrit que demo.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from render_readme_figures import BLOCKS, CORRECT, WRONG, predict_block, subsample  # noqa: E402

from segmentation3d.classes import RAW_TO_INDEX, class_table  # noqa: E402
from segmentation3d.model import load_checkpoint  # noqa: E402

FRAMES = 36  # une vue tous les 10°
COLUMNS = 6  # vues par ligne dans une planche
FRAME_SIZE = (640, 480)  # pixels
ELEVATION = 20  # degrés au-dessus de l'horizon
MAX_POINTS = 16000  # points dessinés par bloc
POINT_SIZE = 2.0  # aire d'un point en points typographiques²
MODES = ("truth", "pred", "errors")

# Ordre d'affichage dans la démo et lecture de chaque bloc. Les chiffres des notes sont ceux
# que le script affiche (vérité / prédiction / points justes par classe) : à revoir si le modèle change.
DEMO_ORDER = ("lille1_block_312", "lille1_block_11", "lille1_block_277", "paris_block_59", "lille1_block_63")
BLOCK_NOTES = {
    "lille1_block_312": "Un arbre et un panneau publicitaire : l'arbre est entièrement juste, "
    "mais 3 503 des 3 778 points du panneau sont pris pour un arbre.",
    "lille1_block_11": "Piétons et poubelles mobiles : 86 % des points de piéton sont retrouvés, "
    "46 % de ceux de poubelle mobile.",
    "lille1_block_277": "Des arbres et quelques piétons : tout est prédit « arbre ». Les 94 % de points justes "
    "ne viennent que de la classe majoritaire.",
    "paris_block_59": "Surtout des piétons (12 887 points) : 102 seulement sont reconnus, le reste devient « arbre ».",
    "lille1_block_63": "Une façade de bâtiment : chaque point est prédit « arbre ».",
}
assert set(DEMO_ORDER) == set(BLOCKS) == set(BLOCK_NOTES)
PREVIEW_BLOCK = "paris_block_59"  # bloc de l'image d'aperçu (assets/apercu.jpg)


def hex_color(rgb) -> str:
    return "#" + "".join(f"{int(c):02x}" for c in rgb)


def block_stats(truth: np.ndarray, pred: np.ndarray, num_classes: int) -> dict:
    valid = truth >= 0
    t, p = truth[valid], pred[valid]
    conf = np.bincount(t * num_classes + p, minlength=num_classes * num_classes).reshape(num_classes, num_classes)
    errors = conf.copy()
    np.fill_diagonal(errors, 0)
    top = np.unravel_index(int(errors.argmax()), errors.shape)
    return {
        "points": int(len(truth)),
        "ignored": int((~valid).sum()),
        "correct": int(np.trace(conf)),
        "accuracy": float(np.trace(conf) / max(1, conf.sum())),
        "truth_counts": conf.sum(axis=1).tolist(),
        "pred_counts": conf.sum(axis=0).tolist(),
        "correct_counts": np.diag(conf).tolist(),
        "main_error": {"truth": int(top[0]), "pred": int(top[1]), "points": int(errors[top])} if errors.max() > 0 else None,
    }


def project(points: np.ndarray, azimuth: float, elevation: float) -> tuple[np.ndarray, np.ndarray]:
    """Projection orthographique ``(N, 2)`` et profondeur ``(N,)`` (plus grande = plus proche de l'œil)."""
    a, e = np.radians(azimuth), np.radians(elevation)
    horizontal = np.array([-np.sin(a), np.cos(a), 0.0])
    vertical = np.array([-np.cos(a) * np.sin(e), -np.sin(a) * np.sin(e), np.cos(e)])
    towards_eye = np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)])
    return np.stack([points @ horizontal, points @ vertical], axis=1), points @ towards_eye


def turntable_bounds(points: np.ndarray, elevation: float) -> tuple[float, float, float]:
    """Demi-largeur et limites verticales qui contiennent le nuage sous tous les azimuts."""
    e = np.radians(elevation)
    radius = np.linalg.norm(points[:, :2], axis=1)
    low = points[:, 2] * np.cos(e) - radius * np.sin(e)
    high = points[:, 2] * np.cos(e) + radius * np.sin(e)
    return float(radius.max()), float(low.min()), float(high.max())


def render_turntable(points: np.ndarray, colors: dict[str, np.ndarray], out_dir: Path, name: str) -> None:
    """Planches WebP de ``FRAMES`` vues (rotation de 360° autour de l'axe vertical), une par mode.

    Projection orthographique, points dessinés du plus lointain au plus proche ; l'échelle est
    la même pour toutes les vues d'un bloc, donc le nuage ne change pas de taille en tournant.
    """
    lo, hi = points.min(axis=0), points.max(axis=0)
    centered = points - np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2])
    half_width, bottom, top = turntable_bounds(centered, ELEVATION)
    w, h = FRAME_SIZE
    # Même échelle en x et y, marge de 4 % : on agrandit la dimension la moins remplie.
    span_x, span_y = 2 * half_width * 1.08, (top - bottom) * 1.08
    if span_x / span_y < w / h:
        span_x = span_y * w / h
    else:
        span_y = span_x * h / w
    mid_y = (top + bottom) / 2
    rows = math.ceil(FRAMES / COLUMNS)
    fig = plt.figure(figsize=(w / 100, h / 100), dpi=100, facecolor="white")
    ax = fig.add_axes((0, 0, 1, 1))
    for mode, rgb in colors.items():
        atlas = np.full((rows * h, COLUMNS * w, 3), 255, dtype=np.uint8)
        for frame in range(FRAMES):
            xy, depth = project(centered, -60 + frame * 360 / FRAMES, ELEVATION)
            order = np.argsort(depth, kind="stable")
            ax.cla()
            ax.set_axis_off()
            ax.set_xlim(-span_x / 2, span_x / 2)
            ax.set_ylim(mid_y - span_y / 2, mid_y + span_y / 2)
            ax.scatter(xy[order, 0], xy[order, 1], c=rgb[order], s=POINT_SIZE, linewidths=0)
            fig.canvas.draw()
            r, c = divmod(frame, COLUMNS)
            atlas[r * h : (r + 1) * h, c * w : (c + 1) * w] = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
        Image.fromarray(atlas).save(out_dir / f"{name}-{mode}.webp", "WEBP", quality=80, method=6)
        if mode == "pred":
            Image.fromarray(atlas[:h, :w]).resize((w // 2, h // 2), Image.LANCZOS).save(
                out_dir / f"{name}-thumb.webp", "WEBP", quality=85, method=6
            )
    plt.close(fig)


def render_preview(blocks_dir: Path, name: str, out: Path) -> None:
    """Image d'aperçu 1200 × 630 (partages sur les réseaux) : vérité terrain et prédiction d'un bloc."""
    from PIL import ImageDraw, ImageFont

    w, h = FRAME_SIZE
    frames = {mode: Image.open(blocks_dir / f"{name}-{mode}.webp").crop((0, 0, w, h)) for mode in ("truth", "pred")}
    # Recadrage commun sur les pixels non blancs des deux vues, puis agrandissement dans 560 × 440.
    ink = np.any(np.stack([np.asarray(f) for f in frames.values()]) < 245, axis=(0, 3))
    rows, cols = np.flatnonzero(ink.any(axis=1)), np.flatnonzero(ink.any(axis=0))
    box = (max(0, cols[0] - 12), max(0, rows[0] - 12), min(w, cols[-1] + 13), min(h, rows[-1] + 13))
    scale = min(560 / (box[2] - box[0]), 440 / (box[3] - box[1]))
    size = (round((box[2] - box[0]) * scale), round((box[3] - box[1]) * scale))
    canvas = Image.new("RGB", (1200, 630), "white")
    font = ImageFont.truetype(matplotlib.font_manager.findfont("DejaVu Sans"), 26)
    draw = ImageDraw.Draw(canvas)
    for i, (mode, title) in enumerate((("truth", "Vérité terrain"), ("pred", "Prédiction PointNet++"))):
        frame = frames[mode].crop(box).resize(size, Image.LANCZOS)
        canvas.paste(frame, (20 + i * 600 + (560 - size[0]) // 2, 160 + (440 - size[1]) // 2))
        draw.text((40 + i * 600, 110), title, fill="#191919", font=font)
    title_font = ImageFont.truetype(matplotlib.font_manager.findfont("DejaVu Sans"), 38)
    draw.text((40, 36), "Segmentation sémantique 3D de scènes urbaines", fill="#191919", font=title_font)
    canvas.save(out, "JPEG", quality=88, optimize=True)


def global_metrics(report: dict) -> dict:
    support = np.array([r["support"] for r in report["per_class"]])
    return {
        "checkpoint": report["checkpoint"],
        "checkpoint_sha256": report["checkpoint_sha256"],
        "num_blocks": report["num_blocks"],
        "num_points": report["num_points_evaluated"],
        "overall_accuracy": report["overall_accuracy"],
        "mean_iou": report["mean_iou"],
        "mean_class_accuracy": report["mean_class_accuracy"],
        "classes_present": report["classes_present"],
        # Précision d'un modèle qui prédirait toujours la classe la plus fréquente.
        "majority_baseline": {"class": int(support.argmax()), "accuracy": float(support.max() / support.sum())},
        "per_class": [
            {k: r[k] for k in ("index", "name", "support", "iou", "recall", "predicted")} for r in report["per_class"]
        ],
        "confusion_matrix": report["confusion_matrix"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/final_dataset/test")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "models/best_pointnet2_final_100epochs.pth")
    parser.add_argument("--report", type=Path, default=ROOT / "reports/test_metrics_pointnet2_12classes.json")
    parser.add_argument("--out", type=Path, default=ROOT / "demo/assets")
    parser.add_argument("--skip-render", action="store_true", help="ne pas réécrire les planches d'images")
    args = parser.parse_args(argv)

    report = json.loads(args.report.read_text(encoding="utf-8"))
    model, meta = load_checkpoint(str(args.checkpoint), device="cpu")
    num_classes = meta["num_classes"]
    label_to_idx = {int(k): int(v) for k, v in (meta.get("label_to_idx") or RAW_TO_INDEX).items()}
    _, names, palette = class_table(label_to_idx, num_classes)
    blocks_dir = args.out / "blocks"
    blocks_dir.mkdir(parents=True, exist_ok=True)

    # Même graine que segmentation3d.evaluate : graine 0 + rang du bloc dans le dossier trié.
    order = {path.stem: i for i, path in enumerate(sorted(args.data_dir.glob("*.npz")))}
    rng = np.random.default_rng(0)
    blocks = []
    for name in DEMO_ORDER:
        points, truth, pred, city = predict_block(model, num_classes, label_to_idx, args.data_dir / f"{name}.npz", order[name])
        stats = block_stats(truth, pred, num_classes)
        blocks.append({"id": name, "city": city, "number": int(name.rsplit("_", 1)[-1]), "note": BLOCK_NOTES[name], **stats})
        counts = zip(stats["truth_counts"], stats["pred_counts"], stats["correct_counts"], strict=True)
        shown = {names[c]: (a, b, ok) for c, (a, b, ok) in enumerate(counts) if a or b}
        print(f"{name} ({city}) : {stats['points']} points, {stats['accuracy']:.1%} corrects ; vérité/prédiction/justes {shown}")
        if not args.skip_render:
            idx = subsample(len(points), MAX_POINTS, rng)
            t, q = truth[idx], pred[idx]
            colors = {
                "truth": palette[np.clip(t, 0, None)] / 255,
                "pred": palette[q] / 255,
                "errors": np.where((t == q)[:, None], matplotlib.colors.to_rgb(CORRECT), matplotlib.colors.to_rgb(WRONG)),
            }
            render_turntable(points[idx], colors, blocks_dir, name)

    demo = {
        "source": "scripts/build_demo.py",
        "frames": FRAMES,
        "columns": COLUMNS,
        "frame_size": list(FRAME_SIZE),
        "modes": list(MODES),
        "classes": [{"index": i, "name": n, "color": hex_color(palette[i])} for i, n in enumerate(names)],
        "colors": {"correct": CORRECT, "wrong": WRONG},
        "metrics": global_metrics(report),
        "blocks": blocks,
    }
    (args.out / "demo.json").write_text(json.dumps(demo, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    render_preview(blocks_dir, PREVIEW_BLOCK, args.out / "apercu.jpg")
    for path in sorted(args.out.rglob("*.*")):
        print(f"→ {path.relative_to(ROOT)} ({path.stat().st_size / 1e3:.0f} ko)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
