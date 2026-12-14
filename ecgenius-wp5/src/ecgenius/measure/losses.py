"""Class-imbalance-aware loss for P/QRS/T segmentation.

Plain cross-entropy lets the background class (the vast majority of samples)
dominate the gradient, which is why the first ResUNet run plateaued early and
under-predicted the narrow P/QRS peaks. Weighted CE rebalances per-class
gradient magnitude; Dice directly rewards region overlap, which matters more
than per-pixel accuracy for a wave that might only be 20-40 samples wide.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from ecgenius.measure.mask_codec import N_CLASSES


def compute_class_weights(masks: list[np.ndarray], n_classes: int = N_CLASSES) -> torch.Tensor:
    """Inverse-frequency class weights (normalized to mean 1), from training masks."""
    counts = np.zeros(n_classes, dtype=np.int64)
    for mask in masks:
        values, freqs = np.unique(mask, return_counts=True)
        counts[values.astype(int)] += freqs
    weights = counts.sum() / (n_classes * np.clip(counts, 1, None))
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Soft multi-class Dice loss. logits: (N, C, L), target: (N, L) int64.

    Averages only over classes actually present in `target`. A class absent
    from the whole batch (e.g. no P-wave labels in a window of pure AF, which
    has no true P wave) would otherwise count as trivial "both predict and
    target agree it's absent" agreement, inflating the average and masking
    real disagreement on the classes that *are* present.
    """
    n_classes = logits.shape[1]
    probs = torch.softmax(logits, dim=1)
    target_onehot = F.one_hot(target, num_classes=n_classes).permute(0, 2, 1).float()
    dims = (0, 2)
    intersection = (probs * target_onehot).sum(dims)
    union = probs.sum(dims) + target_onehot.sum(dims)
    dice_per_class = (2.0 * intersection + eps) / (union + eps)

    present = target_onehot.sum(dims) > 0
    if present.any():
        return 1.0 - dice_per_class[present].mean()
    return 1.0 - dice_per_class.mean()


def segmentation_loss(
    logits: torch.Tensor, target: torch.Tensor, class_weights: torch.Tensor | None = None
) -> torch.Tensor:
    """Weighted cross-entropy + Dice. logits: (N, C, L), target: (N, L) int64."""
    ce = F.cross_entropy(logits, target, weight=class_weights)
    dice = dice_loss(logits, target)
    return ce + dice
