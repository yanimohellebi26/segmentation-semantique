"""Tableaux Markdown du README, lus dans les rapports d'évaluation de ``reports/2026``.

    python scripts/report_tables.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports/2026"
STREETS = {"Lille2": "Lille2 (Lille)", "Paris": "Paris"}
MODELS = {"utonia": "Point Transformer V3 + Utonia", "pointnet2": "PointNet++ réentraîné"}


def pct(x: float) -> str:
    return f"{x * 100:.1f} %".replace(".", ",")


def count(n: int) -> str:
    return f"{n:,}".replace(",", " ")


def load() -> dict[tuple[str, str], dict]:
    out = {}
    for model in MODELS:
        for street in STREETS:
            report = json.loads((REPORTS / f"{model}_test-{street}.json").read_text())
            out[model, street] = report["clouds"][street] | {"train": report["train"]}
    return out


def main() -> None:
    r = load()
    print("| Rue de test | Rues d'entraînement | Points | Modèle | mIoU | Précision globale | Précision moyenne par classe |")
    print("|---|---|---:|---|---:|---:|---:|")
    for street, label in STREETS.items():
        for model, name in MODELS.items():
            c = r[model, street]
            print(f"| {label} | {', '.join(c['train'])} | {count(c['points'])} | {name} | **{pct(c['mean_iou'])}** "
                  f"| {pct(c['overall_accuracy'])} | {pct(c['mean_class_accuracy'])} |")
    print()
    head = " | ".join(f"{s} : PTv3 | {s} : PointNet++" for s in STREETS)
    print(f"| Classe | {head} | Points Lille2 | Points Paris |")
    print("|---|" + "---:|" * (2 * len(STREETS) + len(STREETS)))
    for cls in r["utonia", "Lille2"]["iou"]:
        cells = [pct(r[m, s]["iou"][cls]) for s in STREETS for m in MODELS]
        support = [count(r["utonia", s]["support"][cls]) for s in STREETS]
        print(f"| {cls} | " + " | ".join(cells + support) + " |")


if __name__ == "__main__":
    main()
