"""Les opérateurs PyTorch pur doivent reproduire le comportement de l'extension CUDA pointnet2_ops."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from segmentation3d import ops  # noqa: E402


def naive_fps(xyz: np.ndarray, npoint: int) -> list[int]:
    min_dist = np.full(len(xyz), 1e10)
    chosen = [0]
    for _ in range(npoint - 1):
        min_dist = np.minimum(min_dist, ((xyz - xyz[chosen[-1]]) ** 2).sum(1))
        chosen.append(int(min_dist.argmax()))
    return chosen


def naive_ball_query(xyz: np.ndarray, centers: np.ndarray, radius: float, nsample: int) -> np.ndarray:
    out = np.zeros((len(centers), nsample), dtype=np.int64)
    for i, c in enumerate(centers):
        inside = [j for j in range(len(xyz)) if ((xyz[j] - c) ** 2).sum() < radius**2][:nsample]
        first = inside[0] if inside else 0
        out[i] = inside + [first] * (nsample - len(inside))
    return out


@pytest.fixture
def cloud():
    rng = np.random.default_rng(0)
    return rng.uniform(1.0, 3.0, size=(200, 3)).astype(np.float32)  # loin de l'origine : tous sélectionnables


def test_furthest_point_sample_matches_reference(cloud):
    idx = ops.furthest_point_sample(torch.from_numpy(cloud)[None], 16)
    assert idx.dtype == torch.int32
    assert idx[0].tolist() == naive_fps(cloud.astype(np.float64), 16)


def test_furthest_point_sample_skips_points_at_origin_like_cuda():
    xyz = torch.tensor([[[1.0, 0, 0], [0.0, 0, 0], [5.0, 0, 0], [3.0, 0, 0]]])
    # Le point (0,0,0) est le plus éloigné de (5,0,0) mais sa norme est sous le seuil : jamais choisi.
    assert ops.furthest_point_sample(xyz, 4)[0].tolist()[:3] == [0, 2, 3]


def test_ball_query_matches_reference(cloud):
    centers = cloud[:10]
    idx = ops.ball_query(0.5, 8, torch.from_numpy(cloud)[None], torch.from_numpy(centers)[None])
    np.testing.assert_array_equal(idx[0].numpy(), naive_ball_query(cloud, centers, 0.5, 8))


def test_ball_query_pads_when_cloud_smaller_than_nsample():
    xyz = torch.tensor([[[1.0, 1, 1], [1.1, 1, 1], [9.0, 9, 9]]])
    idx = ops.ball_query(0.5, 5, xyz, xyz[:, :1])
    assert idx[0, 0].tolist() == [0, 1, 0, 0, 0]


def test_three_nn_and_interpolation(cloud):
    unknown, known = torch.from_numpy(cloud[:20])[None], torch.from_numpy(cloud[50:90])[None]
    dist, idx = ops.three_nn(unknown, known)
    brute = torch.cdist(unknown, known)[0]
    expected_dist, expected_idx = brute.topk(3, largest=False)
    assert idx[0].long().tolist() == expected_idx.tolist()
    torch.testing.assert_close(dist[0], expected_dist, rtol=1e-4, atol=1e-5)

    features = torch.arange(40, dtype=torch.float32).reshape(1, 1, 40)  # caractéristique = indice du point
    weight = torch.full((1, 20, 3), 1 / 3)
    out = ops.three_interpolate(features, idx, weight)
    torch.testing.assert_close(out[0, 0], idx[0].float().mean(-1))


def test_gather_and_grouping_shapes():
    features = torch.arange(2 * 4 * 6, dtype=torch.float32).reshape(2, 4, 6)
    idx = torch.tensor([[5, 0], [1, 1]], dtype=torch.int32)
    gathered = ops.gather_operation(features, idx)
    assert gathered.shape == (2, 4, 2)
    torch.testing.assert_close(gathered[0, :, 0], features[0, :, 5])
    grouped = ops.grouping_operation(features, idx[:, None, :].expand(2, 3, 2).contiguous())
    assert grouped.shape == (2, 4, 3, 2)
    torch.testing.assert_close(grouped[1, :, 2, 0], features[1, :, 1])
