"""Opérateurs PointNet++ en PyTorch pur.

Même interface que ``pointnet2_ops.pointnet2_utils`` (extension CUDA de
https://github.com/erikwijmans/Pointnet2_PyTorch, utilisée pour l'entraînement),
mais sans compilation : ces fonctions tournent sur CPU comme sur GPU.

Conventions de forme (identiques à l'extension) :

- ``xyz`` : ``(B, N, 3)`` ;
- caractéristiques (*features*) : ``(B, C, N)`` ;
- indices : entiers ``int32`` (convertis en ``int64`` pour l'indexation).
"""

from __future__ import annotations

import torch

# L'extension CUDA ignore, lors de l'échantillonnage FPS, les points dont la norme
# au carré est inférieure à ce seuil (voir sampling_gpu.cu). On reproduit ce
# comportement pour obtenir les mêmes centres qu'à l'entraînement.
_FPS_MIN_SQUARED_NORM = 1e-3


def furthest_point_sample(xyz: torch.Tensor, npoint: int) -> torch.Tensor:
    """Échantillonnage par point le plus éloigné (FPS).

    Part du point d'indice 0, puis ajoute à chaque itération le point le plus
    éloigné de l'ensemble déjà choisi. Retourne des indices ``(B, npoint)``.
    """
    batch, n_points, _ = xyz.shape
    device = xyz.device
    selectable = (xyz * xyz).sum(-1) > _FPS_MIN_SQUARED_NORM
    min_dist = torch.full((batch, n_points), 1e10, device=device, dtype=xyz.dtype)
    min_dist = torch.where(selectable, min_dist, torch.full_like(min_dist, -1.0))
    idx = torch.zeros(batch, npoint, dtype=torch.long, device=device)
    farthest = torch.zeros(batch, dtype=torch.long, device=device)
    batch_arange = torch.arange(batch, device=device)
    for i in range(npoint):
        idx[:, i] = farthest
        centroid = xyz[batch_arange, farthest].unsqueeze(1)
        dist = ((xyz - centroid) ** 2).sum(-1)
        min_dist = torch.where(selectable, torch.minimum(min_dist, dist), min_dist)
        farthest = min_dist.argmax(-1)
    return idx.int()


def gather_operation(features: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """``(B, C, N)`` + indices ``(B, M)`` -> ``(B, C, M)``."""
    idx = idx.long().unsqueeze(1).expand(-1, features.shape[1], -1)
    return torch.gather(features, 2, idx)


def ball_query(radius: float, nsample: int, xyz: torch.Tensor, new_xyz: torch.Tensor) -> torch.Tensor:
    """Voisins dans une boule de rayon ``radius`` autour de chaque centre.

    Pour chaque centre, retourne les ``nsample`` premiers indices (ordre croissant)
    des points situés strictement à moins de ``radius`` ; s'il y en a moins, on
    complète avec le premier trouvé (comportement de l'extension CUDA).
    Retourne des indices ``(B, M, nsample)``.
    """
    n_points = xyz.shape[1]
    sq_dist = torch.cdist(new_xyz, xyz) ** 2  # (B, M, N)
    candidates = torch.arange(n_points, device=xyz.device).expand_as(sq_dist).clone()
    candidates[sq_dist >= radius * radius] = n_points
    candidates = candidates.sort(dim=-1).values[..., :nsample]
    if candidates.shape[-1] < nsample:  # moins de points que nsample dans le nuage
        pad = candidates.new_full((*candidates.shape[:-1], nsample - candidates.shape[-1]), n_points)
        candidates = torch.cat([candidates, pad], dim=-1)
    first = candidates[..., :1].expand_as(candidates)
    candidates = torch.where(candidates == n_points, first, candidates)
    # Un centre sans voisin (impossible si le centre appartient au nuage) pointe sur 0.
    candidates[candidates == n_points] = 0
    return candidates.int()


def grouping_operation(features: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """``(B, C, N)`` + indices ``(B, M, K)`` -> ``(B, C, M, K)``."""
    batch, channels, _ = features.shape
    _, n_centers, n_samples = idx.shape
    flat = idx.long().reshape(batch, 1, n_centers * n_samples).expand(-1, channels, -1)
    return torch.gather(features, 2, flat).reshape(batch, channels, n_centers, n_samples)


def three_nn(unknown: torch.Tensor, known: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Trois plus proches voisins de chaque point de ``unknown`` parmi ``known``.

    Retourne ``(dist, idx)`` de forme ``(B, n, 3)`` ; ``dist`` est la distance
    euclidienne (racine de la distance au carré), comme dans l'extension.
    """
    sq_dist = torch.cdist(unknown, known) ** 2
    sq_dist, idx = sq_dist.topk(3, dim=-1, largest=False)
    return torch.sqrt(sq_dist.clamp_min(0)), idx.int()


def three_interpolate(features: torch.Tensor, idx: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Interpolation pondérée : ``(B, C, m)`` + ``(B, n, 3)`` -> ``(B, C, n)``."""
    batch, channels, _ = features.shape
    n_points = idx.shape[1]
    flat = idx.long().reshape(batch, 1, n_points * 3).expand(-1, channels, -1)
    neighbours = torch.gather(features, 2, flat).reshape(batch, channels, n_points, 3)
    return (neighbours * weight.unsqueeze(1)).sum(-1)
