"""Prépare la démo web statique (dossier ``demo/``) et les figures du README, version 2026.

La démo relit les prédictions calculées hors ligne sur les deux rues tenues à l'écart de
l'entraînement (Lille2 et Paris, une par découpage) : vérité terrain, Point Transformer V3
(poids Utonia affinés), PointNet++ réentraîné et erreurs de PTv3. Elle peut aussi montrer des
zones d'Ajaccio et de Dijon (fichiers de test du benchmark, sans étiquettes publiques) : relevé
brut en niveaux de gris à gauche, prédiction à droite.

Le script tourne sur la machine qui a les données et les prédictions :

- il choisit des zones de 24 m de diamètre où les classes rares sont présentes, à au moins 60 m
  les unes des autres ;
- il rend ``FRAMES`` vues en rotation par zone et par mode, en planches WebP
  ``<out>/blocks/<zone>-<mode>.webp`` ;
- il écrit ``<out>/demo.json`` (comptes de points par zone, métriques lues dans les rapports
  d'évaluation) et, avec ``--docs``, ``iou_2026.png`` et ``rotation_2026.gif`` pour le README.

Aucune coordonnée de point n'est publiée : seulement des vues rendues et des comptes.

    python scripts/build_demo.py --data ~/seg3d/data/raw --runs ~/seg3d/runs --out demo/assets --docs docs
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.report_tables import REPORTS, load  # noqa: E402
from segmentation3d.npm3d import CLASS_NAMES, NUM_CLASSES, grid_subsample, palette, read_cloud  # noqa: E402

FRAMES = 24  # une vue tous les 15°
COLUMNS = 6
FRAME_SIZE = (560, 420)
ELEVATION = 28
MAX_POINTS = 30_000  # points dessinés par zone, au plus
VOXEL = 0.08  # densité uniforme : un point par cube de 8 cm, grossi si besoin
POINT_SIZE = 2.2
RADIUS = 12.0  # rayon des zones, en mètres
CORRECT, WRONG = "#d4d4d4", "#dc3c3d"
# Les deux rues de test : chacune est évaluée par les modèles entraînés sur les trois autres.
STREETS = {
    "Lille2": {"city": "Lille", "ptv3": "utonia_test-Lille2", "pn2": "pointnet2_test-Lille2"},
    "Paris": {"city": "Paris", "ptv3": "utonia_test-Paris", "pn2": "pointnet2_test-Paris"},
}
UNSEEN = {"ajaccio_2": "Ajaccio", "ajaccio_57": "Ajaccio", "dijon_9": "Dijon"}
RARE = ("poteau, panneau, feu", "potelet", "poubelle", "barrière", "piéton", "voiture")
MODEL_LABELS = {"ptv3": "Point Transformer V3", "pn2": "PointNet++ réentraîné"}
FIGURE_LABELS = {"ptv3": "PTv3 + Utonia", "scratch": "PTv3 sans pré-entraînement", "pn2": "PointNet++"}
REPORT_NAMES = {"ptv3": "utonia", "scratch": "scratch", "pn2": "pointnet2"}  # noms des fichiers de reports/2026


def hex_color(rgb) -> str:
    return "#" + "".join(f"{int(c):02x}" for c in rgb)


def pick_windows(coord: np.ndarray, label: np.ndarray, count: int, rng: np.random.Generator) -> list[np.ndarray]:
    """Centres de zones : sur une grille de 10 m, celles qui contiennent le plus de classes rares
    (au moins 300 points chacune), départagées par le nombre de points de ces classes."""
    from scipy.spatial import cKDTree

    lo, hi = coord[:, :2].min(0), coord[:, :2].max(0)
    sample = rng.choice(len(coord), min(len(coord), 2_000_000), replace=False)
    pts, lab = coord[sample, :2], label[sample]
    tree = cKDTree(pts)
    scale = len(coord) / len(sample)
    rare = [CLASS_NAMES.index(n) for n in RARE]
    scored = []
    for x in np.arange(lo[0] + RADIUS, hi[0] - RADIUS + 1, 10.0):
        for y in np.arange(lo[1] + RADIUS, hi[1] - RADIUS + 1, 10.0):
            inside = np.asarray(tree.query_ball_point((x, y), RADIUS), dtype=np.int64)
            if len(inside) * scale < 200_000:
                continue
            counts = np.bincount(lab[inside][lab[inside] >= 0], minlength=NUM_CLASSES) * scale
            kinds = sum(counts[k] >= 300 for k in rare)
            scored.append((kinds, sum(counts[k] for k in rare), np.array([x, y])))
    scored.sort(key=lambda s: (-s[0], -s[1]))
    chosen: list[np.ndarray] = []
    for _, _, c in scored:
        if all(np.linalg.norm(c - o) > 60 for o in chosen):
            chosen.append(c)
        if len(chosen) == count:
            break
    return chosen


def project(points: np.ndarray, azimuth: float, elevation: float) -> tuple[np.ndarray, np.ndarray]:
    a, e = np.radians(azimuth), np.radians(elevation)
    horizontal = np.array([-np.sin(a), np.cos(a), 0.0])
    vertical = np.array([-np.cos(a) * np.sin(e), -np.sin(a) * np.sin(e), np.cos(e)])
    towards_eye = np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)])
    return np.stack([points @ horizontal, points @ vertical], axis=1), points @ towards_eye


def render_turntable(
    points: np.ndarray,
    colors: dict[str, np.ndarray],
    out_dir: Path,
    name: str,
    thumb_mode: str,
    on_top: dict[str, np.ndarray] | None = None,
) -> None:
    """Une planche WebP de ``FRAMES`` vues par mode ; même échelle pour toutes les vues d'une zone.

    ``on_top[mode]`` marque les points à dessiner par-dessus les autres et plus gros (les erreurs,
    rares quand le modèle est bon, disparaîtraient sinon derrière les points justes).
    """
    lo, hi = points.min(axis=0), points.max(axis=0)
    centered = points - (lo + hi) / 2
    e = np.radians(ELEVATION)
    radius = np.linalg.norm(centered[:, :2], axis=1)
    half_width = float(radius.max())
    bottom = float((centered[:, 2] * np.cos(e) - radius * np.sin(e)).min())
    top = float((centered[:, 2] * np.cos(e) + radius * np.sin(e)).max())
    w, h = FRAME_SIZE
    span_x, span_y = 2 * half_width * 1.04, (top - bottom) * 1.04
    if span_x / span_y < w / h:
        span_x = span_y * w / h
    else:
        span_y = span_x * h / w
    mid_y = (top + bottom) / 2
    rows = math.ceil(FRAMES / COLUMNS)
    fig = plt.figure(figsize=(w / 100, h / 100), dpi=100, facecolor="white")
    ax = fig.add_axes((0, 0, 1, 1))
    views = [project(centered, -60 + f * 360 / FRAMES, ELEVATION) for f in range(FRAMES)]
    for mode, rgb in colors.items():
        atlas = np.full((rows * h, COLUMNS * w, 3), 255, dtype=np.uint8)
        top = (on_top or {}).get(mode)
        for frame, (xy, depth) in enumerate(views):
            order = np.argsort(depth, kind="stable")
            size: float | np.ndarray = POINT_SIZE
            if top is not None:
                order = np.concatenate([order[~top[order]], order[top[order]]])
                size = np.where(top[order], POINT_SIZE * 2.5, POINT_SIZE)
            ax.cla()
            ax.set_axis_off()
            ax.set_xlim(-span_x / 2, span_x / 2)
            ax.set_ylim(mid_y - span_y / 2, mid_y + span_y / 2)
            ax.scatter(xy[order, 0], xy[order, 1], c=rgb[order], s=size, linewidths=0)
            fig.canvas.draw()
            r, c = divmod(frame, COLUMNS)
            atlas[r * h : (r + 1) * h, c * w : (c + 1) * w] = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
        Image.fromarray(atlas).save(out_dir / f"{name}-{mode}.webp", "WEBP", quality=66, method=6)
        if mode in ("truth", "ptv3"):  # vue d'ouverture, affichée avant la planche entière
            Image.fromarray(atlas[:h, :w]).save(out_dir / f"{name}-{mode}-first.webp", "WEBP", quality=80, method=6)
        if mode == thumb_mode:
            Image.fromarray(atlas[:h, :w]).resize((w // 2, h // 2), Image.LANCZOS).save(
                out_dir / f"{name}-thumb.webp", "WEBP", quality=85, method=6
            )
    plt.close(fig)


def counts(label: np.ndarray) -> list[int]:
    return np.bincount(label[label >= 0], minlength=NUM_CLASSES).tolist()


def zone_stats(truth: np.ndarray, preds: dict[str, np.ndarray]) -> dict:
    valid = truth >= 0
    out = {"points": int(len(truth)), "ignored": int((~valid).sum()), "truth_counts": counts(truth), "models": {}}
    for key, pred in preds.items():
        t, p = truth[valid], pred[valid]
        conf = np.bincount(t * NUM_CLASSES + p, minlength=NUM_CLASSES**2).reshape(NUM_CLASSES, NUM_CLASSES)
        err = conf.copy()
        np.fill_diagonal(err, 0)
        top = np.unravel_index(int(err.argmax()), err.shape)
        out["models"][key] = {
            "accuracy": float(np.trace(conf) / max(1, conf.sum())),
            "pred_counts": counts(pred),
            "main_error": {"truth": int(top[0]), "pred": int(top[1]), "points": int(err[top])} if err.max() else None,
        }
    return out


def zone_note(stats: dict) -> str:
    """Phrase factuelle tirée des comptes : précision de chaque modèle et erreur principale de PTv3."""
    m = stats["models"]

    def pct(x: float) -> str:
        return f"{x * 100:.1f}".replace(".", ",") + " %"

    parts = [f"{MODEL_LABELS[k]} : {pct(v['accuracy'])} de points justes" for k, v in m.items()]
    e = m["ptv3"]["main_error"]
    if e:
        n = f"{e['points']:,}".replace(",", "\u202f")
        truth, pred = (f"«\u00a0{CLASS_NAMES[e[k]]}\u00a0»" for k in ("truth", "pred"))
        parts.append(f"erreur la plus fréquente de PTv3 : {n} points de {truth} classés en {pred}")
    return " ; ".join(parts) + "."


def thin(coord: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Indices d'un sous-ensemble de densité uniforme (un point tiré par voxel), au plus ``MAX_POINTS``."""
    size = VOXEL
    while True:
        idx, _ = grid_subsample(coord, size, rng)
        if len(idx) <= MAX_POINTS:
            return np.sort(idx)
        size *= 1.2


def summary(runs: list[dict]) -> dict:
    """Moyenne et écart-type d'échantillon des graines d'un modèle sur une rue ; ``sd`` est nul avec une seule graine.
    La matrice de confusion est la moyenne des matrices, arrondie au point près."""
    def both(get):
        vals = [get(r) for r in runs]
        return round(mean(vals), 6), round(stdev(vals), 6) if len(vals) > 1 else None

    out, sd = {"seeds": len(runs)}, {}
    for key in ("mean_iou", "overall_accuracy", "mean_class_accuracy"):
        out[key], sd[key] = both(lambda r, key=key: r[key])
    pairs = {c: both(lambda r, c=c: r["iou"][c]) for c in CLASS_NAMES}
    out["iou"], sd["iou"] = {c: m for c, (m, _) in pairs.items()}, {c: d for c, (_, d) in pairs.items()}
    confusion = np.mean([r["confusion"] for r in runs], axis=0).round().astype(int).tolist()
    return out | {"sd": sd if len(runs) > 1 else None, "support": runs[0]["support"], "confusion": confusion,
                  "points": runs[0]["points"]}


def street_results(reports: Path) -> dict:
    """Scores affichés par la démo et par la figure du README, lus dans ``reports/2026``."""
    runs = load(reports)
    return {street: {"city": spec["city"], "train": runs["utonia", street][0]["train"],
                     "models": {k: summary(runs[name, street]) for k, name in REPORT_NAMES.items()}}
            for street, spec in STREETS.items()}


def iou_figure(results: dict, out: Path) -> None:
    """IoU par classe, une rangée par rue de test ; trait noir : écart-type entre graines."""
    fig, axes = plt.subplots(len(results), 1, figsize=(9, 4 * len(results)), dpi=120, sharex=True)
    for ax, (street, res) in zip(np.atleast_1d(axes), results.items(), strict=True):
        y = np.arange(NUM_CLASSES)
        for j, (key, color) in enumerate((("ptv3", "#2370cd"), ("scratch", "#8db4e6"), ("pn2", "#b9c4d0"))):
            m = res["models"][key]
            vals = [m["iou"][n] for n in CLASS_NAMES]
            sd = [m["sd"]["iou"][n] for n in CLASS_NAMES] if m["sd"] else None
            spread = f" ± {m['sd']['mean_iou'] * 100:.1f}" if m["sd"] else ""
            label = f"{FIGURE_LABELS[key]} (mIoU {m['mean_iou'] * 100:.1f}{spread} %)".replace(".", ",")
            ax.barh(y + (j - 1) * 0.27, vals, height=0.25, color=color, label=label, xerr=sd,
                    error_kw={"elinewidth": 1, "ecolor": "#191919"})
        ax.set_yticks(y, CLASS_NAMES)
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        where = street if street == res["city"] else f"{street} ({res['city']})"
        ax.set_title(f"Rue de test : {where}", loc="left", fontsize=11, pad=18)
        ax.legend(loc="lower right", bbox_to_anchor=(1, 1), ncol=3, fontsize=7.5, frameon=False)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v * 100:.0f} %"))
        ax.spines[["top", "right"]].set_visible(False)
    np.atleast_1d(axes)[-1].set_xlabel("IoU sur la rue entière (points non classés exclus)")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def rotation_gif(blocks_dir: Path, name: str, out: Path) -> None:
    """GIF vérité terrain | prédiction PTv3 à partir des planches d'une zone."""
    w, h = FRAME_SIZE
    sheets = {m: Image.open(blocks_dir / f"{name}-{m}.webp").convert("RGB") for m in ("truth", "ptv3")}
    frames = []
    for f in range(FRAMES):
        r, c = divmod(f, COLUMNS)
        box = (c * w, r * h, (c + 1) * w, (r + 1) * h)
        pair = Image.new("RGB", (2 * w, h), "white")
        pair.paste(sheets["truth"].crop(box), (0, 0))
        pair.paste(sheets["ptv3"].crop(box), (w, 0))
        frames.append(pair.resize((w, h // 2), Image.LANCZOS))
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=150, loop=0, optimize=True)


def render_preview(blocks_dir: Path, name: str, out: Path) -> None:
    """Image d'aperçu 1200 × 630 pour les partages : vérité terrain et prédiction PTv3 d'une zone."""
    from PIL import ImageDraw, ImageFont

    w, h = FRAME_SIZE
    frames = {m: Image.open(blocks_dir / f"{name}-{m}.webp").convert("RGB").crop((0, 0, w, h)) for m in ("truth", "ptv3")}
    ink = np.any(np.stack([np.asarray(f) for f in frames.values()]) < 245, axis=(0, 3))
    rows, cols = np.flatnonzero(ink.any(axis=1)), np.flatnonzero(ink.any(axis=0))
    box = (max(0, cols[0] - 12), max(0, rows[0] - 12), min(w, cols[-1] + 13), min(h, rows[-1] + 13))
    scale = min(560 / (box[2] - box[0]), 440 / (box[3] - box[1]))
    size = (round((box[2] - box[0]) * scale), round((box[3] - box[1]) * scale))
    canvas = Image.new("RGB", (1200, 630), "white")
    font_path = matplotlib.font_manager.findfont("DejaVu Sans")
    font, title_font = ImageFont.truetype(font_path, 26), ImageFont.truetype(font_path, 38)
    draw = ImageDraw.Draw(canvas)
    for i, (mode, title) in enumerate((("truth", "Vérité terrain"), ("ptv3", "Point Transformer V3"))):
        frame = frames[mode].crop(box).resize(size, Image.LANCZOS)
        canvas.paste(frame, (20 + i * 600 + (560 - size[0]) // 2, 160 + (440 - size[1]) // 2))
        draw.text((40 + i * 600, 110), title, fill="#191919", font=font)
    draw.text((40, 36), "Segmentation sémantique 3D de rues", fill="#191919", font=title_font)
    canvas.save(out, "JPEG", quality=88, optimize=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, help="dossier contenant training_10_classes/ et test_10_classes/")
    ap.add_argument("--runs", type=Path, help="entraînements de la graine 0, dont les prédictions sont dessinées")
    ap.add_argument("--reports", type=Path, default=REPORTS, help="rapports d'évaluation de toutes les graines")
    ap.add_argument("--results-only", action="store_true",
                    help="ne refait que les scores de demo.json et la figure du README, sans les nuages ni les vues")
    ap.add_argument("--out", type=Path, default=ROOT / "demo/assets")
    ap.add_argument("--docs", type=Path, default=None)
    ap.add_argument("--zones", type=int, default=3, help="zones par rue de test")
    ap.add_argument("--streets", nargs="+", default=list(STREETS), choices=list(STREETS))
    ap.add_argument("--unseen-run", default="utonia_all", help="modèle entraîné sur les 4 rues, pour Ajaccio et Dijon")
    args = ap.parse_args(argv)
    results = street_results(args.reports)
    if args.results_only:
        path = args.out / "demo.json"
        demo = json.loads(path.read_text(encoding="utf-8")) | {"results": results}
        path.write_text(json.dumps(demo, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        if args.docs:
            iou_figure(results, args.docs / "iou_2026.png")
        return 0
    if not args.data or not args.runs:
        ap.error("--data et --runs sont nécessaires, sauf avec --results-only")
    rng = np.random.default_rng(0)
    pal = palette()
    blocks_dir = args.out / "blocks"
    blocks_dir.mkdir(parents=True, exist_ok=True)
    blocks = []

    for street in args.streets:
        spec = STREETS[street]
        cloud = read_cloud(args.data / "training_10_classes" / f"{street}.ply")
        preds = {k: np.load(args.runs / spec[k] / f"{street}_pred.npy").astype(np.int64) - 1 for k in ("ptv3", "pn2")}
        for z, center in enumerate(pick_windows(cloud.coord, cloud.label, args.zones, rng)):
            inside = np.flatnonzero(((cloud.coord[:, :2] - center) ** 2).sum(1) < RADIUS**2)
            truth = cloud.label[inside]
            zp = {k: p[inside] for k, p in preds.items()}
            stats = zone_stats(truth, zp)
            name = f"{street.lower()}-{z + 1}"
            blocks.append({"id": name, "street": street, "city": spec["city"], "number": z + 1, "left": "truth",
                           "right": ["ptv3", "pn2", "errors"], "note": zone_note(stats), **stats})
            print(name, zone_note(stats), flush=True)
            idx = thin(cloud.coord[inside], rng)
            t = truth[idx]
            wrong = (t != zp["ptv3"][idx]) & (t >= 0)
            colors = {
                "truth": np.where((t >= 0)[:, None], pal[np.clip(t, 0, None)] / 255, pal[-1] / 255),
                "ptv3": pal[zp["ptv3"][idx]] / 255,
                "pn2": pal[zp["pn2"][idx]] / 255,
                "errors": np.where(wrong[:, None], matplotlib.colors.to_rgb(WRONG), matplotlib.colors.to_rgb(CORRECT)),
            }
            render_turntable(cloud.coord[inside][idx], colors, blocks_dir, name, "ptv3", on_top={"errors": wrong})

    unseen_dir = args.runs / args.unseen_run
    for test, city in UNSEEN.items():
        pred_path = unseen_dir / f"{test}_pred.npy"
        if not pred_path.exists():
            continue
        cloud = read_cloud(args.data / "test_10_classes" / f"{test}.ply", with_labels=False)
        pred = np.load(pred_path).astype(np.int64) - 1
        center = pick_windows(cloud.coord, pred, 1, rng)[0]
        inside = np.flatnonzero(((cloud.coord[:, :2] - center) ** 2).sum(1) < RADIUS**2)
        idx = thin(cloud.coord[inside], rng)
        refl = cloud.reflectance[inside][idx]
        lo, hi = np.percentile(refl, (2, 98))
        gray = np.clip((refl - lo) / max(hi - lo, 1e-6), 0, 1) * 0.75 + 0.1
        name = test.replace("_", "-")
        blocks.append({"id": name, "street": test, "city": city, "number": None, "left": "refl", "right": ["ptv3"],
                       "unseen": True, "points": int(len(inside)), "models": {"ptv3": {"pred_counts": counts(pred[inside])}}})
        render_turntable(cloud.coord[inside][idx], {"refl": np.repeat(gray[:, None], 3, 1), "ptv3": pal[pred[inside][idx]] / 255},
                         blocks_dir, name, "ptv3")
        print(name, "zone de", len(inside), "points", flush=True)

    demo = {
        "source": "scripts/build_demo.py",
        "frames": FRAMES, "columns": COLUMNS, "frame_size": list(FRAME_SIZE),
        "classes": [{"index": i, "name": n, "color": hex_color(pal[i])} for i, n in enumerate(CLASS_NAMES)],
        "colors": {"correct": CORRECT, "wrong": WRONG, "ignored": hex_color(pal[-1])},
        "models": MODEL_LABELS,
        "results": results,
        "blocks": blocks,
    }
    (args.out / "demo.json").write_text(json.dumps(demo, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    render_preview(blocks_dir, blocks[0]["id"], args.out / "apercu.jpg")
    if args.docs:
        args.docs.mkdir(parents=True, exist_ok=True)
        iou_figure(results, args.docs / "iou_2026.png")
        rotation_gif(blocks_dir, blocks[0]["id"], args.docs / "rotation_2026.gif")
    for path in sorted(args.out.rglob("*.*")):
        print(f"→ {path} ({path.stat().st_size / 1e3:.0f} ko)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
