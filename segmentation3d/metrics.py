"""Métriques de segmentation : matrice de confusion, IoU par classe, mIoU, précision globale."""

from __future__ import annotations

import numpy as np


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    """Matrice ``(C, C)`` : ligne = vérité terrain, colonne = prédiction. Les étiquettes < 0 sont ignorées."""
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    keep = (y_true >= 0) & (y_true < num_classes)
    flat = y_true[keep] * num_classes + y_pred[keep]
    return np.bincount(flat, minlength=num_classes * num_classes).reshape(num_classes, num_classes)


def iou_per_class(conf: np.ndarray) -> np.ndarray:
    """IoU = TP / (TP + FP + FN) ; ``nan`` pour une classe absente de la vérité terrain."""
    tp = np.diag(conf).astype(np.float64)
    support = conf.sum(axis=1)
    union = support + conf.sum(axis=0) - tp
    with np.errstate(invalid="ignore", divide="ignore"):
        iou = tp / union
    iou[support == 0] = np.nan
    return iou


def summarize(conf: np.ndarray) -> dict[str, float]:
    """Précision globale (OA), mIoU et précision moyenne par classe, sur les classes présentes."""
    iou = iou_per_class(conf)
    support = conf.sum(axis=1)
    present = support > 0
    recall = np.diag(conf)[present] / support[present]
    return {
        "overall_accuracy": float(np.trace(conf) / conf.sum()),
        "mean_iou": float(np.nanmean(iou)),
        "mean_class_accuracy": float(recall.mean()),
        "classes_present": int(present.sum()),
    }
