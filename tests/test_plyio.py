import numpy as np
import pytest

from segmentation3d.plyio import read_ply, read_points, write_ply


def test_binary_roundtrip_keeps_points_colors_and_labels(tmp_path):
    rng = np.random.default_rng(0)
    points = rng.normal(size=(50, 3)) * 10
    colors = rng.integers(0, 256, size=(50, 3), dtype=np.uint8)
    labels = rng.integers(0, 12, size=50)
    path = tmp_path / "cloud.ply"

    write_ply(path, points, colors=colors, extra={"label": labels})
    vertex = read_ply(path)

    np.testing.assert_allclose(read_points(path), points.astype(np.float32), rtol=0, atol=0)
    np.testing.assert_array_equal(np.stack([vertex["red"], vertex["green"], vertex["blue"]], axis=1), colors)
    np.testing.assert_array_equal(vertex["label"], labels)


def test_float_colors_are_scaled_to_uint8(tmp_path):
    path = tmp_path / "cloud.ply"
    write_ply(path, np.zeros((2, 3)), colors=np.array([[0.0, 0.5, 1.0], [1.0, 1.0, 1.0]]))
    vertex = read_ply(path)
    assert vertex["red"].dtype == np.uint8
    assert vertex["green"].tolist() == [128, 255]
    assert vertex["blue"].tolist() == [255, 255]


def test_reads_ascii_ply_with_extra_elements(tmp_path):
    path = tmp_path / "ascii.ply"
    path.write_text(
        "ply\nformat ascii 1.0\ncomment exporté par CloudCompare\n"
        "element vertex 2\nproperty float x\nproperty float y\nproperty float z\nproperty int class\n"
        "element face 0\nproperty list uchar int vertex_indices\nend_header\n"
        "1.5 2.5 3.5 7\n-1 0 1 11\n",
        encoding="utf-8",  # commentaire non ASCII : l'en-tête doit rester lisible
    )
    np.testing.assert_allclose(read_points(path), [[1.5, 2.5, 3.5], [-1, 0, 1]])
    assert read_ply(path)["class"].tolist() == [7, 11]


def test_rejects_invalid_and_truncated_files(tmp_path):
    bad = tmp_path / "bad.ply"
    bad.write_bytes(b"not a ply\n")
    with pytest.raises(ValueError, match="ply"):
        read_ply(bad)

    truncated = tmp_path / "truncated.ply"
    write_ply(truncated, np.zeros((10, 3)))
    truncated.write_bytes(truncated.read_bytes()[:-12])
    with pytest.raises(ValueError, match="tronqué"):
        read_ply(truncated)


def test_write_rejects_mismatched_lengths(tmp_path):
    with pytest.raises(ValueError):
        write_ply(tmp_path / "x.ply", np.zeros((3, 3)), extra={"label": np.zeros(2, dtype=int)})
    with pytest.raises(ValueError):
        write_ply(tmp_path / "x.ply", np.zeros((3, 2)))
