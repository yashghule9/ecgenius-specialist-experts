import numpy as np
import pytest
import torch

from ecgenius.measure.losses import compute_class_weights, dice_loss, segmentation_loss


def test_compute_class_weights_gives_rare_classes_larger_weight():
    # class 0 is 90% of samples, classes 1-3 share the rest evenly
    mask = np.array([0] * 900 + [1] * 33 + [2] * 33 + [3] * 34)
    weights = compute_class_weights([mask])

    assert weights[0] < weights[1]
    assert weights[0] < weights[2]
    assert weights[0] < weights[3]
    assert weights.mean().item() == pytest.approx(1.0, abs=1e-5)


def test_dice_loss_is_near_zero_for_a_confident_correct_prediction():
    target = torch.tensor([[0, 0, 1, 1, 2, 2, 3, 3]])
    logits = torch.full((1, 4, 8), -10.0)
    for i, c in enumerate(target[0]):
        logits[0, c, i] = 10.0  # confidently correct at every position

    loss = dice_loss(logits, target)
    assert loss.item() < 0.05


def test_dice_loss_is_large_for_a_confidently_wrong_prediction():
    target = torch.tensor([[2, 2, 2, 2]])
    logits = torch.full((1, 4, 4), -10.0)
    logits[0, 0, :] = 10.0  # confidently predicts background everywhere, target is class 2

    loss = dice_loss(logits, target)
    assert loss.item() > 0.9


def test_segmentation_loss_is_finite_and_applies_class_weights():
    target = torch.randint(0, 4, (2, 50))
    logits = torch.randn(2, 4, 50, requires_grad=True)
    weights = torch.tensor([0.1, 1.0, 1.0, 1.0])

    loss = segmentation_loss(logits, target, class_weights=weights)
    assert torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None
