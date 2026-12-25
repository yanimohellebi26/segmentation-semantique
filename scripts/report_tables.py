"""Tableaux Markdown du README, lus dans les rapports d'évaluation de ``reports/2026``.

    python scripts/report_tables.py [--reports reports/2026]

Un rapport par entraînement : ``<modèle>_test-<rue>.json`` pour la graine 0, puis
``<modèle>_test-<rue>_seed<n>.json``. Avec plusieurs graines, les tableaux donnent la moyenne et
l'écart-type d'échantillon (n - 1) ; un modèle sans rapport est simplement absent.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports/2026"
STREETS = {"Lille2": "Lille2 (Lille)", "Paris": "Paris"}
MODELS = {
    "utonia": ("Point Transformer V3 + Utonia", "PTv3"),
    "scratch": ("Point Transformer V3 sans pré-entraînement", "PTv3 sans pré-entraînement"),
    "pointnet2": ("PointNet++ réentraîné", "PointNet++"),
}


def number(x: float) -> str:
    return f"{x * 100:.1f}".replace(".", ",")


def pct(values: list[float]) -> str:
    """``91,0 %`` pour une graine, ``91,0 ± 0,4 %`` pour plusieurs."""
    if len(values) == 1:
        return f"{number(values[0])} %"
    return f"{number(mean(values))} ± {number(stdev(values))} %"


def count(n: int) -> str:
    return f"{n:,}".replace(",", "\u202f")


def exact_iou(cloud: dict) -> dict[str, float]:
    """IoU recalculé depuis la matrice de confusion : celui des rapports est déjà arrondi à 4 décimales,
    et l'arrondir une seconde fois décale certaines cases de 0,1 point."""
    conf = cloud.get("confusion")
    if not conf:
        return cloud["iou"]
    out = {}
    for i, cls in enumerate(cloud["iou"]):
        union = sum(conf[i]) + sum(row[i] for row in conf) - conf[i][i]
        out[cls] = conf[i][i] / union if union else 0.0
    return out


def load(reports: Path = REPORTS) -> dict[tuple[str, str], list[dict]]:
    """Résultats de chaque (modèle, rue), un par graine. Refuse deux graines de rues d'entraînement
    différentes : leur moyenne n'aurait pas de sens."""
    out = {}
    for model in MODELS:
        for street in STREETS:
            stem = f"{model}_test-{street}"
            paths = [p for p in [reports / f"{stem}.json"] if p.exists()] + sorted(reports.glob(f"{stem}_seed*.json"))
            runs = []
            for path in paths:
                report = json.loads(path.read_text(encoding="utf-8"))
                cloud = report["clouds"][street]
                runs.append(cloud | {"iou": exact_iou(cloud), "train": report["train"]})
                if runs[-1]["train"] != runs[0]["train"]:
                    raise ValueError(f"{path.name} : rues d'entraînement différentes de {paths[0].name}")
            if runs:
                out[model, street] = runs
    return out


def values(runs: list[dict], key: str) -> list[float]:
    return [r[key] for r in runs]


def summary_table(r: dict[tuple[str, str], list[dict]]) -> list[str]:
    lines = [
        "| Rue de test | Rues d'entraînement | Points | Modèle | Graines | mIoU | Précision globale | Précision moyenne par classe |",
        "|---|---|---:|---|---:|---:|---:|---:|",
    ]
    for street, label in STREETS.items():
        for model, (name, _) in MODELS.items():
            runs = r.get((model, street))
            if runs:
                lines.append(
                    f"| {label} | {', '.join(runs[0]['train'])} | {count(runs[0]['points'])} | {name} | {len(runs)} "
                    f"| **{pct(values(runs, 'mean_iou'))}** | {pct(values(runs, 'overall_accuracy'))} "
                    f"| {pct(values(runs, 'mean_class_accuracy'))} |"
                )
    return lines


def class_table(r: dict[tuple[str, str], list[dict]]) -> list[str]:
    columns = [(m, s) for s in STREETS for m in MODELS if (m, s) in r]
    streets = [s for s in STREETS if any(col[1] == s for col in columns)]
    first = {s: next(r[col][0] for col in columns if col[1] == s) for s in streets}
    head = " | ".join([f"{s} : {MODELS[m][1]}" for m, s in columns] + [f"Points {s}" for s in streets])
    lines = [f"| Classe | {head} |", "|---|" + "---:|" * (len(columns) + len(streets))]
    for cls in first[streets[0]]["iou"]:
        cells = [pct([run["iou"][cls] for run in r[col]]) for col in columns]
        lines.append(f"| {cls} | " + " | ".join(cells + [count(first[s]["support"][cls]) for s in streets]) + " |")
    return lines


def gaps(r: dict[tuple[str, str], list[dict]]) -> list[str]:
    """Écarts de mIoU moyen, en points : apport des poids Utonia, puis reste face à PointNet++."""
    lines = []
    for street in STREETS:
        if any((m, street) not in r for m in MODELS):
            continue
        miou = {m: mean(values(r[m, street], "mean_iou")) for m in MODELS}
        points = {"utonia": miou["utonia"] - miou["scratch"], "reste": miou["scratch"] - miou["pointnet2"]}
        text = {k: f"{v * 100:+.1f}".replace(".", ",") for k, v in points.items()}
        lines.append(
            f"- {street} : poids Utonia {text['utonia']} points de mIoU à budget égal ; PTv3 sans pré-entraînement "
            f"contre PointNet++ {text['reste']} points (architecture et taille des zones mêlées)."
        )
    return lines


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--reports", type=Path, default=REPORTS)
    r = load(ap.parse_args(argv).reports)
    if not r:
        raise SystemExit("aucun rapport trouvé")
    blocks = [summary_table(r), class_table(r), gaps(r)]
    print("\n\n".join("\n".join(block) for block in blocks if block))


if __name__ == "__main__":
    main()
