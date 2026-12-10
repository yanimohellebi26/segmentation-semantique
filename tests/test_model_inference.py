from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from segmentation3d import infer  # noqa: E402
from segmentation3d.classes import RAW_TO_INDEX  # noqa: E402
from segmentation3d.inference import chunk_indices, predict_labels, predict_proba, tile_xy  # noqa: E402
from segmentation3d.model import PointNet2, PointNet2SemSeg, architecture_for, load_checkpoint  # noqa: E402
from segmentation3d.plyio import read_ply, read_points, write_ply  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REAL_CHECKPOINT = ROOT / "models" / "best_pointnet2_final_100epochs.pth"


def street(n: int = 3000, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.column_stack([rng.uniform(0, 25, n), rng.uniform(0, 12, n), rng.uniform(0, 8, n)]) + [651000, 6862000, 30]


def save_random_checkpoint(path: Path, arch=PointNet2, num_classes: int = 12) -> torch.nn.Module:
    torch.manual_seed(0)
    model = arch(num_classes)
    torch.save({"model_state_dict": model.state_dict(), "num_classes": num_classes, "label_to_idx": RAW_TO_INDEX}, path)
    return model.eval()


@pytest.mark.parametrize("arch", [PointNet2, PointNet2SemSeg])
def test_forward_returns_log_probabilities_per_point(arch):
    torch.manual_seed(0)
    model = arch(12).eval()
    with torch.no_grad():
        out = model(torch.randn(2, 1024, 3))
    assert out.shape == (2, 1024, 12)
    torch.testing.assert_close(out.exp().sum(-1), torch.ones(2, 1024))


def test_checkpoint_roundtrip_detects_architecture(tmp_path):
    for arch in (PointNet2, PointNet2SemSeg):
        reference = save_random_checkpoint(tmp_path / "ckpt.pth", arch, num_classes=5)
        model, meta = load_checkpoint(str(tmp_path / "ckpt.pth"))
        assert type(model) is arch and architecture_for(model.state_dict()) is arch
        assert meta["num_classes"] == 5 and "model_state_dict" not in meta
        x = torch.randn(1, 1024, 3)
        with torch.no_grad():
            torch.testing.assert_close(model(x), reference(x))


def test_tiles_partition_the_cloud():
    points = street()
    tiles = tile_xy(points, 10.0)
    assert len(tiles) == 3 * 2
    np.testing.assert_array_equal(np.sort(np.concatenate(tiles)), np.arange(len(points)))
    for tile in tiles:
        extent = points[tile, :2].max(0) - points[tile, :2].min(0)
        assert (extent <= 10.0).all()
    assert len(tile_xy(points, None)) == 1


def test_chunks_cover_every_point():
    rng = np.random.default_rng(0)
    chunks = chunk_indices(2500, 1024, rng)
    assert chunks.shape == (3, 1024)
    assert set(chunks.ravel()) == set(range(2500))
    assert chunk_indices(10, 1024, rng).shape == (1, 1024)  # petit bloc : points répétés


class RecordingModel(torch.nn.Module):
    """Modèle factice : mémorise les paquets reçus, prédit la classe 1 au-dessus du centre du paquet."""

    def __init__(self):
        super().__init__()
        self.batches = []

    def forward(self, xyz):
        self.batches.append(xyz.clone())
        logits = torch.stack([-xyz[..., 2], xyz[..., 2]], dim=-1) * 100
        return torch.log_softmax(logits, dim=-1)


def test_chunks_are_centered_but_not_rescaled():
    points = street(2000)
    model = RecordingModel()
    proba = predict_proba(model, points, 2, num_points=512, block_size=10.0, batch_size=4)
    batch = torch.cat(model.batches)
    assert batch.shape[1:] == (512, 3) and batch.dtype == torch.float32
    torch.testing.assert_close(batch.mean(dim=1), torch.zeros(len(batch), 3), atol=1e-3, rtol=0)
    assert batch[..., 2].abs().max() > 3.0  # en mètres : pas de normalisation dans la sphère unité
    np.testing.assert_allclose(proba.sum(1), 1.0)


def test_predictions_are_reproducible_with_a_seed(tmp_path):
    model = save_random_checkpoint(tmp_path / "ckpt.pth")
    points = street(2500)
    first = predict_labels(model, points, 12, num_points=1024, seed=3)
    second = predict_labels(model, points, 12, num_points=1024, seed=3)
    assert first.shape == (len(points),) and first.min() >= 0 and first.max() < 12
    np.testing.assert_array_equal(first, second)


def test_cli_writes_colored_ply_and_labels(tmp_path, capsys):
    save_random_checkpoint(tmp_path / "ckpt.pth")
    write_ply(tmp_path / "scene.ply", street(1500))
    code = infer.main(
        [str(tmp_path / "scene.ply"), "--checkpoint", str(tmp_path / "ckpt.pth"), "--output", str(tmp_path / "out"), "--device", "cpu"]
    )
    assert code == 0
    labels = np.load(tmp_path / "out" / "scene_labels.npy")
    vertex = read_ply(tmp_path / "out" / "scene_segmented.ply")
    assert len(labels) == len(vertex["x"]) == 1500
    np.testing.assert_array_equal(vertex["label"], labels)
    assert {"red", "green", "blue"} <= vertex.keys()
    assert "1500 points segmentés" in capsys.readouterr().out


def test_cli_explains_missing_checkpoint(tmp_path):
    with pytest.raises(SystemExit, match="checkpoint introuvable"):
        infer.main([str(ROOT / "examples" / "rue_synthetique.ply"), "--checkpoint", str(tmp_path / "absent.pth")])


@pytest.mark.skipif(not REAL_CHECKPOINT.exists(), reason="poids non versionnés (voir README)")
def test_real_checkpoint_on_example_scene():
    model, meta = load_checkpoint(str(REAL_CHECKPOINT))
    assert type(model) is PointNet2 and meta["num_classes"] == 12
    labels = predict_labels(model, read_points(ROOT / "examples" / "rue_synthetique.ply"), 12)
    # Scène synthétique hors distribution : le modèle (biaisé vers la classe dominante) prédit « arbre » partout.
    assert np.bincount(labels, minlength=12).argmax() == RAW_TO_INDEX[304020000]
