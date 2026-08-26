"""Loss functions and evaluation metrics for flood segmentation.

Sen1Floods11 hand-labels use {-1: no data, 0: not water, 1: water}. All
functions here accept an `ignore_index` so no-data pixels never contribute
to the loss or the reported metrics.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_IGNORE_INDEX = -1


def _valid_mask(target: torch.Tensor, ignore_index: int) -> torch.Tensor:
    return target != ignore_index


class BCEDiceLoss(nn.Module):
    """Binary cross-entropy + soft Dice, both masked to valid (non-ignored) pixels.

    BCE handles per-pixel calibration while Dice directly optimizes overlap,
    which matters here because flood water is typically a small, imbalanced
    minority class within a chip.
    """

    def __init__(
        self,
        ignore_index: int = DEFAULT_IGNORE_INDEX,
        dice_weight: float = 1.0,
        bce_weight: float = 1.0,
        smooth: float = 1.0,
    ):
        super().__init__()
        self.ignore_index = ignore_index
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # logits: (B, 1, H, W); target: (B, H, W) with values in {-1, 0, 1}.
        target = target.float()
        mask = _valid_mask(target, self.ignore_index).float()
        logits = logits.squeeze(1)

        safe_target = torch.where(mask.bool(), target, torch.zeros_like(target))
        bce = F.binary_cross_entropy_with_logits(logits, safe_target, reduction="none")
        bce = (bce * mask).sum() / mask.sum().clamp_min(1.0)

        probs = torch.sigmoid(logits) * mask
        safe_target = safe_target * mask
        intersection = (probs * safe_target).sum(dim=(1, 2))
        union = probs.sum(dim=(1, 2)) + safe_target.sum(dim=(1, 2))
        dice = (2 * intersection + self.smooth) / (union + self.smooth)
        dice_loss = 1 - dice.mean()

        return self.bce_weight * bce + self.dice_weight * dice_loss


@torch.no_grad()
def confusion_counts(
    logits: torch.Tensor,
    target: torch.Tensor,
    threshold: float = 0.5,
    ignore_index: int = DEFAULT_IGNORE_INDEX,
) -> tuple[float, float, float, float]:
    """Returns (TP, FP, FN, TN) over valid pixels only."""
    preds = (torch.sigmoid(logits.squeeze(1)) > threshold).float()
    target = target.float()
    mask = _valid_mask(target, ignore_index)

    preds = preds[mask]
    target = target[mask]

    tp = (preds * target).sum().item()
    fp = (preds * (1 - target)).sum().item()
    fn = ((1 - preds) * target).sum().item()
    tn = ((1 - preds) * (1 - target)).sum().item()
    return tp, fp, fn, tn


def iou_score(tp: float, fp: float, fn: float, eps: float = 1e-7) -> float:
    return tp / (tp + fp + fn + eps)


def f1_score(tp: float, fp: float, fn: float, eps: float = 1e-7) -> float:
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    return 2 * precision * recall / (precision + recall + eps)


def precision_recall(tp: float, fp: float, fn: float, eps: float = 1e-7) -> tuple[float, float]:
    return tp / (tp + fp + eps), tp / (tp + fn + eps)
