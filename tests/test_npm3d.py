"""Préparation des données Paris-Lille-3D et perte de Lovász : CPU seul, sans le modèle PTv3."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from segmentation3d.lovasz import lovasz_softmax
from segmentation3d.npm3d import (
    IGNORE,
    NUM_CLASSES,
    class_counts,
    grid_subsample,
    local_frame,
    nearest_xy,
    read_cloud,
    to_train_labels,
    voxel_keys,
)
from segmentation3d.ptv3_model import GRID, SCALE, collate, inference_crop, training_crop


@pytest.fixture
def street():
    rng = np.random.default_rng(0)
    pts = rng.uniform(0, 30, (60_000, 3)).astype(np.float32)
    pts[:, 2] = pts[:, 2] * 0.3 + 40.0  # altitude arbitraire, comme dans les fichiers
    label = rng.integers(-1, NUM_CLASSES, len(pts))
    refl = rng.uniform(0, 1, len(pts)).astype(np.float32)
    return pts, refl, label


def test_labels_benchmark_vers_entrainement():
    assert to_train_labels(np.array([0, 1, 9])).tolist() == [IGNORE, 0, 8]
    with pytest.raises(ValueError):
        to_train_labels(np.array([10]))


def test_read_cloud_ply_benchmark(tmp_path):
    # même en-tête que training_10_classes : float x, y, z, uchar reflectance, int class
    path = tmp_path / "rue.ply"
    table = np.zeros(2, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("reflectance", "u1"), ("class", "<i4")])
    table["x"], table["y"], table["z"] = [650.0, 651.5], [860.0, 862.0], [30.0, 31.0]
    table["reflectance"], table["class"] = [0, 255], [0, 2]
    header = ["ply", "format binary_little_endian 1.0", "element vertex 2", "property float x", "property float y",
              "property float z", "property uchar reflectance", "property int class", "end_header"]
    with open(path, "wb") as handle:
        handle.write(("\n".join(header) + "\n").encode("ascii"))
        table.tofile(handle)
    cloud = read_cloud(path)
    assert cloud.label.tolist() == [IGNORE, 1]
    assert cloud.reflectance.tolist() == [0.0, 1.0]
    assert cloud.coord.min() == 0.0 and np.allclose(cloud.coord[1], [1.5, 2.0, 1.0])
    assert np.allclose(cloud.offset, [650.0, 860.0, 30.0])


def test_grid_subsample_inverse(street):
    pts, _, _ = street
    for rng in (None, np.random.default_rng(1)):
        index, inverse = grid_subsample(pts, 0.5, rng)
        _, keys = voxel_keys(pts, 0.5)
        assert len(np.unique(keys)) == len(index)
        assert (keys[index][inverse] == keys).all()  # chaque point retrouve sa cellule


def test_local_frame_et_voisins(street):
    pts, _, _ = street
    local = local_frame(pts, np.array([15.0, 15.0]))
    assert abs(np.quantile(local[:, 2], 0.02)) < 1e-4
    near = nearest_xy(local, np.zeros(2, np.float32), 100)
    far = np.setdiff1d(np.arange(len(local)), near)
    d = np.linalg.norm(local[:, :2], axis=1)
    assert d[near].max() <= d[far].min()


def test_training_crop_cellules_uniques(street):
    pts, refl, label = street
    s = training_crop(pts, refl, label, np.array([15.0, 15.0], np.float32), np.random.default_rng(2), 5_000, feat="refl")
    assert len(s["coord"]) == 5_000
    assert len(np.unique(s["grid_coord"], axis=0)) == 5_000
    assert s["grid_coord"].min() == 0
    assert s["feat"].shape == (5_000, 9)
    assert np.allclose(s["feat"][:, :3], s["coord"]) and np.allclose(s["feat"][:, 3], s["feat"][:, 5])
    assert np.abs(s["coord"][:, :2]).max() < 30 * SCALE * 1.1 * 1.5


def test_inference_crop_garde_la_grille_globale(street):
    pts, refl, _ = street
    cells, _ = voxel_keys((pts * SCALE).astype(np.float32), GRID)
    _, first = np.unique(cells, axis=0, return_index=True)
    crop = inference_crop(pts[first], refl[first], cells[first], np.array([3.0, 4.0]), angle=0.7)
    assert len(np.unique(crop["grid_coord"], axis=0)) == len(first)
    batch = collate([crop, crop])
    assert batch["offset"].tolist() == [len(first), 2 * len(first)]


def test_class_counts_ignore():
    assert class_counts(np.array([-1, 0, 0, 8])).tolist() == [2] + [0] * 7 + [1]


def test_lovasz_parfait_et_ignore():
    labels = torch.tensor([0, 1, 2, -1])
    perfect = torch.nn.functional.one_hot(labels.clamp(min=0), 3).float() * 50
    assert lovasz_softmax(perfect, labels).item() < 1e-6
    wrong = perfect.roll(1, dims=1)
    assert lovasz_softmax(wrong, labels).item() > 0.9
    assert lovasz_softmax(perfect, torch.full((4,), -1)).item() == 0.0
