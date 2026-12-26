"""Tableaux du README : lecture des rapports, moyenne et écart-type entre graines."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.report_tables import class_table, exact_iou, gaps, load, pct, summary_table


def write(folder: Path, name: str, street: str, miou: float, train=("Lille1_1",)) -> None:
    info = {"points": 1234567, "mean_iou": miou, "overall_accuracy": 0.9, "mean_class_accuracy": 0.8,
            "iou": {"sol": miou}, "support": {"sol": 1000}}
    (folder / f"{name}.json").write_text(json.dumps({"train": list(train), "clouds": {street: info}}), encoding="utf-8")


def test_pct():
    assert pct([0.912]) == "91,2 %"
    assert pct([0.90, 0.92, 0.94]) == "92,0 ± 2,0 %"


def test_rapports_publies_lisibles():
    r = load()
    for street in ("Lille2", "Paris"):
        assert r["utonia", street] and r["pointnet2", street]
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    for line in summary_table(r) + class_table(r):
        assert line in readme  # le README cite exactement les rapports


def test_iou_sans_double_arrondi():
    # 98 448 / 100 000 = 0,98448 devient 0,9845, que l'affichage monterait à 98,5 %.
    cloud = {"iou": {"sol": 0.9845, "voiture": 0.0}, "confusion": [[98448, 1552], [0, 0]]}
    iou = exact_iou(cloud)
    assert iou["sol"] == pytest.approx(0.98448) and iou["voiture"] == 0
    assert pct([iou["sol"]]) == "98,4 %"


def test_graines_et_apport_du_preentrainement(tmp_path):
    for name, miou in (("utonia_test-Paris", 0.90), ("utonia_test-Paris_seed1", 0.92), ("utonia_test-Paris_seed2", 0.94),
                       ("scratch_test-Paris", 0.80), ("pointnet2_test-Paris", 0.60)):
        write(tmp_path, name, "Paris", miou)
    r = load(tmp_path)
    assert len(r["utonia", "Paris"]) == 3
    table = "\n".join(summary_table(r))
    assert "| 3 | **92,0 ± 2,0 %** |" in table and "sans pré-entraînement | 1 | **80,0 %** |" in table
    assert "Lille2" not in table and "Lille2" not in "\n".join(class_table(r))
    (line,) = gaps(r)
    assert "+12,0 points" in line and "+20,0 points" in line


def test_refuse_des_decoupages_differents(tmp_path):
    write(tmp_path, "utonia_test-Paris", "Paris", 0.9)
    write(tmp_path, "utonia_test-Paris_seed1", "Paris", 0.9, train=("Paris",))
    with pytest.raises(ValueError):
        load(tmp_path)


def test_scores_de_la_demo_a_jour():
    """demo.json suit les rapports : ``python scripts/build_demo.py --results-only`` après un nouvel entraînement."""
    pytest.importorskip("matplotlib")
    from scripts.build_demo import REPORTS, street_results

    demo = json.loads((Path(__file__).resolve().parents[1] / "demo/assets/demo.json").read_text(encoding="utf-8"))
    assert demo["results"] == street_results(REPORTS)
