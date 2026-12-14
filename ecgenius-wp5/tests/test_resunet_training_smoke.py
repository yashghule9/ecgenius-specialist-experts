"""Fast smoke tests for the training pipeline's shapes/wiring -- not a real training run."""

import pytest
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ecgenius.datasets.ludb import DEFAULT_LUDB_ROOT, list_record_ids
from ecgenius.measure.losses import compute_class_weights, segmentation_loss
from ecgenius.measure.ludb_segmentation_dataset import (
    LudbSegmentationDataset,
    LudbSingleLeadSegmentationDataset,
)
from ecgenius.measure.mask_codec import N_CLASSES
from ecgenius.measure.resunet import ResUNet1D

pytestmark = pytest.mark.skipif(
    not DEFAULT_LUDB_ROOT.exists(),
    reason=f"LUDB not found at {DEFAULT_LUDB_ROOT}; copy your download there to run these tests",
)


def test_dataset_item_shapes_and_dtypes():
    record_ids = list_record_ids()[:2]
    ds = LudbSegmentationDataset(record_ids)
    signal, mask = ds[0]

    assert signal.shape == (12, 5000)
    assert signal.dtype == torch.float32
    assert mask.shape == (12, 5000)
    assert mask.dtype == torch.int64
    assert mask.min() >= 0 and mask.max() < N_CLASSES


def test_one_training_step_runs_and_produces_a_finite_loss():
    record_ids = list_record_ids()[:4]
    ds = LudbSegmentationDataset(record_ids)
    loader = DataLoader(ds, batch_size=2, shuffle=False)

    model = ResUNet1D(n_leads=12, base_channels=4, n_stages=2)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    signal, mask = next(iter(loader))
    logits = model(signal)
    assert logits.shape == (2, 12, N_CLASSES, 5000)

    b, n_leads, n_classes, length = logits.shape
    loss = F.cross_entropy(logits.reshape(b * n_leads, n_classes, length), mask.reshape(b * n_leads, length))
    assert torch.isfinite(loss)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()  # just confirm gradients flow without error


def test_single_lead_dataset_expands_each_record_into_twelve_items():
    record_ids = list_record_ids()[:3]
    ds = LudbSingleLeadSegmentationDataset(record_ids)

    assert len(ds) == 3 * 12
    assert len(ds.index) == len(ds)
    assert ds.index[0] == (record_ids[0], "i")
    assert ds.index[11] == (record_ids[0], "v6")
    assert ds.index[12] == (record_ids[1], "i")

    signal, mask = ds[0]
    assert signal.shape == (1, 5000)
    assert mask.shape == (1, 5000)
    assert signal.dtype == torch.float32
    assert mask.dtype == torch.int64


def test_single_lead_training_step_with_weighted_dice_loss_runs():
    record_ids = list_record_ids()[:2]
    ds = LudbSingleLeadSegmentationDataset(record_ids)
    loader = DataLoader(ds, batch_size=4, shuffle=False)

    class_weights = compute_class_weights([mask.numpy()[0] for _, mask in ds])
    assert class_weights.shape == (N_CLASSES,)

    model = ResUNet1D(n_leads=1, base_channels=4, n_stages=2)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    signal, mask = next(iter(loader))
    logits = model(signal)
    assert logits.shape == (signal.shape[0], 1, N_CLASSES, 5000)

    b, n_leads, n_classes, length = logits.shape
    loss = segmentation_loss(
        logits.reshape(b * n_leads, n_classes, length),
        mask.reshape(b * n_leads, length),
        class_weights=class_weights,
    )
    assert torch.isfinite(loss)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
