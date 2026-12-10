"""Architectures PointNet++ (segmentation sémantique) compatibles avec les checkpoints du projet.

Deux variantes ont été entraînées en 2025 :

- ``PointNet2`` : 4 niveaux d'abstraction (sa1 → sa4) et 4 niveaux de
  propagation (fp4 → fp1) ; c'est l'architecture de ``entrainement.py``.
- ``PointNet2SemSeg`` : 3 niveaux, le dernier regroupant tout le nuage
  (``group_all``) ; c'est l'architecture de ``visualize_pointnet2.py``.

Les noms de couches (``mlp_convs``, ``mlp_bns``, ``conv1``, ``bn1``, ``conv2``)
sont ceux des checkpoints, ce qui permet un ``load_state_dict(strict=True)``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import pairwise
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from . import ops


class SetAbstraction(nn.Module):
    """Échantillonnage FPS, regroupement par boule, MLP partagé puis max-pooling."""

    def __init__(
        self,
        npoint: int | None,
        radius: float | None,
        nsample: int | None,
        in_channels: int,
        mlp: Sequence[int],
        group_all: bool = False,
    ) -> None:
        super().__init__()
        self.npoint, self.radius, self.nsample, self.group_all = npoint, radius, nsample, group_all
        channels = [in_channels, *mlp]
        self.mlp_convs = nn.ModuleList(nn.Conv2d(c_in, c_out, 1) for c_in, c_out in pairwise(channels))
        self.mlp_bns = nn.ModuleList(nn.BatchNorm2d(c) for c in mlp)

    def forward(self, xyz: torch.Tensor, points: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        if self.group_all:
            new_xyz = xyz[:, :1, :]
            grouped = xyz if points is None else torch.cat([xyz, points], dim=2)
            grouped = grouped.permute(0, 2, 1).unsqueeze(2)  # (B, C, 1, N)
        else:
            xyz_t = xyz.transpose(1, 2).contiguous()
            centers = ops.furthest_point_sample(xyz, self.npoint)
            new_xyz = ops.gather_operation(xyz_t, centers).transpose(1, 2).contiguous()
            neighbours = ops.ball_query(self.radius, self.nsample, xyz, new_xyz)
            grouped = ops.grouping_operation(xyz_t, neighbours) - new_xyz.transpose(1, 2).unsqueeze(-1)
            if points is not None:
                grouped_points = ops.grouping_operation(points.transpose(1, 2).contiguous(), neighbours)
                grouped = torch.cat([grouped, grouped_points], dim=1)
        for conv, bn in zip(self.mlp_convs, self.mlp_bns, strict=True):
            grouped = F.relu(bn(conv(grouped)))
        return new_xyz, grouped.max(dim=-1).values.transpose(1, 2)


class FeaturePropagation(nn.Module):
    """Interpolation inverse-distance sur 3 voisins, concaténation, MLP partagé."""

    def __init__(self, in_channels: int, mlp: Sequence[int]) -> None:
        super().__init__()
        channels = [in_channels, *mlp]
        self.mlp_convs = nn.ModuleList(nn.Conv1d(c_in, c_out, 1) for c_in, c_out in pairwise(channels))
        self.mlp_bns = nn.ModuleList(nn.BatchNorm1d(c) for c in mlp)

    def forward(
        self,
        xyz1: torch.Tensor,
        xyz2: torch.Tensor,
        points1: torch.Tensor | None,
        points2: torch.Tensor,
    ) -> torch.Tensor:
        if xyz2.shape[1] == 1:
            interpolated = points2.repeat(1, xyz1.shape[1], 1)
        else:
            dist, idx = ops.three_nn(xyz1, xyz2)
            weight = 1.0 / (dist + 1e-8)
            weight = weight / weight.sum(dim=2, keepdim=True)
            interpolated = ops.three_interpolate(points2.transpose(1, 2).contiguous(), idx, weight).transpose(1, 2)
        new_points = interpolated if points1 is None else torch.cat([points1, interpolated], dim=-1)
        new_points = new_points.transpose(1, 2)
        for conv, bn in zip(self.mlp_convs, self.mlp_bns, strict=True):
            new_points = F.relu(bn(conv(new_points)))
        return new_points.transpose(1, 2)


class _SegmentationHead(nn.Module):
    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(128, 128, 1)
        self.bn1 = nn.BatchNorm1d(128)
        self.drop1 = nn.Dropout(0.5)
        self.conv2 = nn.Conv1d(128, num_classes, 1)

    def classify(self, features: torch.Tensor) -> torch.Tensor:
        """``(B, N, 128)`` -> log-probabilités ``(B, N, num_classes)``."""
        x = self.drop1(F.relu(self.bn1(self.conv1(features.transpose(1, 2)))))
        return F.log_softmax(self.conv2(x), dim=1).transpose(1, 2)


class PointNet2(_SegmentationHead):
    """PointNet++ à 4 niveaux (``entrainement.py``). Entrée ``(B, N, 3)``, N ≥ 1024."""

    def __init__(self, num_classes: int) -> None:
        super().__init__(num_classes)
        self.num_classes = num_classes
        self.sa1 = SetAbstraction(1024, 0.1, 32, 3, [32, 32, 64])
        self.sa2 = SetAbstraction(256, 0.2, 32, 64 + 3, [64, 64, 128])
        self.sa3 = SetAbstraction(64, 0.4, 32, 128 + 3, [128, 128, 256])
        self.sa4 = SetAbstraction(16, 0.8, 32, 256 + 3, [256, 256, 512])
        self.fp4 = FeaturePropagation(256 + 512, [256, 256])
        self.fp3 = FeaturePropagation(128 + 256, [256, 256])
        self.fp2 = FeaturePropagation(64 + 256, [256, 128])
        self.fp1 = FeaturePropagation(128, [128, 128, 128])

    def forward(self, xyz: torch.Tensor) -> torch.Tensor:
        l1_xyz, l1 = self.sa1(xyz, None)
        l2_xyz, l2 = self.sa2(l1_xyz, l1)
        l3_xyz, l3 = self.sa3(l2_xyz, l2)
        l4_xyz, l4 = self.sa4(l3_xyz, l3)
        l3 = self.fp4(l3_xyz, l4_xyz, l3, l4)
        l2 = self.fp3(l2_xyz, l3_xyz, l2, l3)
        l1 = self.fp2(l1_xyz, l2_xyz, l1, l2)
        l0 = self.fp1(xyz, l1_xyz, None, l1)
        return self.classify(l0)


class PointNet2SemSeg(_SegmentationHead):
    """PointNet++ à 3 niveaux avec regroupement global (``visualize_pointnet2.py``)."""

    def __init__(self, num_classes: int) -> None:
        super().__init__(num_classes)
        self.num_classes = num_classes
        self.sa1 = SetAbstraction(512, 0.2, 32, 3, [64, 64, 128])
        self.sa2 = SetAbstraction(128, 0.4, 64, 128 + 3, [128, 128, 256])
        self.sa3 = SetAbstraction(None, None, None, 256 + 3, [256, 512, 1024], group_all=True)
        self.fp3 = FeaturePropagation(1024 + 256, [256, 256])
        self.fp2 = FeaturePropagation(256 + 128, [256, 128])
        self.fp1 = FeaturePropagation(128, [128, 128, 128])

    def forward(self, xyz: torch.Tensor) -> torch.Tensor:
        l1_xyz, l1 = self.sa1(xyz, None)
        l2_xyz, l2 = self.sa2(l1_xyz, l1)
        l3_xyz, l3 = self.sa3(l2_xyz, l2)
        l2 = self.fp3(l2_xyz, l3_xyz, l2, l3)
        l1 = self.fp2(l1_xyz, l2_xyz, l1, l2)
        l0 = self.fp1(xyz, l1_xyz, None, l1)
        return self.classify(l0)


def architecture_for(state_dict: Mapping[str, torch.Tensor]) -> type[nn.Module]:
    """Déduit l'architecture à partir des clés d'un ``state_dict``."""
    return PointNet2 if "sa4.mlp_convs.0.weight" in state_dict else PointNet2SemSeg


def load_checkpoint(path: str, device: str | torch.device = "cpu") -> tuple[nn.Module, dict[str, Any]]:
    """Charge un checkpoint du projet et retourne ``(modèle en mode eval, métadonnées)``.

    Les checkpoints sont des dictionnaires Python (``model_state_dict``,
    ``num_classes``, ``label_to_idx``, ``label_descriptions``...) sérialisés avec
    ``torch.save`` : ils contiennent des scalaires NumPy, d'où
    ``weights_only=False``. Ne chargez que des fichiers de confiance.
    """
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    state_dict = checkpoint["model_state_dict"]
    num_classes = int(checkpoint.get("num_classes", state_dict["conv2.weight"].shape[0]))
    model = architecture_for(state_dict)(num_classes)
    model.load_state_dict(state_dict, strict=True)
    model.to(device).eval()
    metadata = {k: v for k, v in checkpoint.items() if not k.endswith("state_dict")}
    metadata["num_classes"] = num_classes
    return model, metadata
