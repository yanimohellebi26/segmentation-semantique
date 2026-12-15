"""Perte de Lovász-softmax (Berman, Triki et Blaschko, CVPR 2018) : une approximation convexe de
1 - IoU, moyennée sur les classes présentes. Ajoutée à l'entropie croisée, elle tire vers le haut
les classes rares, que l'entropie croisée seule sacrifie à la classe majoritaire."""

from __future__ import annotations

import torch


def _lovasz_grad(gt_sorted: torch.Tensor) -> torch.Tensor:
    """Gradient de l'extension de Lovász de l'indice de Jaccard, pour des erreurs triées."""
    gts = gt_sorted.sum()
    intersection = gts - gt_sorted.cumsum(0)
    union = gts + (1.0 - gt_sorted).cumsum(0)
    jaccard = 1.0 - intersection / union
    if len(gt_sorted) > 1:
        jaccard[1:] = jaccard[1:] - jaccard[:-1]
    return jaccard


def lovasz_softmax(logits: torch.Tensor, labels: torch.Tensor, ignore_index: int = -1) -> torch.Tensor:
    """``logits`` ``(N, C)``, ``labels`` ``(N,)`` ; moyenne sur les classes présentes dans ``labels``."""
    keep = labels != ignore_index
    if not keep.any():
        return logits.sum() * 0.0
    probs = logits[keep].float().softmax(dim=1)
    labels = labels[keep]
    losses = []
    for c in labels.unique():
        fg = (labels == c).float()
        errors = (fg - probs[:, c]).abs()
        errors_sorted, perm = torch.sort(errors, descending=True)
        losses.append(torch.dot(errors_sorted, _lovasz_grad(fg[perm])))
    return torch.stack(losses).mean()
