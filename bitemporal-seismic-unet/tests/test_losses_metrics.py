import pytest
import torch

from bitemporal_seismic_unet.losses import (
    BCEDiceLoss,
    confusion_counts,
    f1_score,
    iou_score,
)


def test_ignored_pixels_do_not_affect_loss():
    criterion = BCEDiceLoss()
    logits = torch.zeros(1, 1, 2, 2)

    target_all_ignored = torch.full((1, 2, 2), -1.0)
    target_ignored_then_matching = torch.tensor([[[-1.0, -1.0], [0.0, 0.0]]])

    # sigmoid(0) = 0.5 everywhere; loss should only be driven by the two
    # non-ignored pixels, identical between the two targets below since the
    # ignored pixels are masked out in both cases.
    loss_a = criterion(logits, target_ignored_then_matching)

    logits_b = torch.zeros(1, 1, 2, 2)
    target_b = torch.tensor([[[7.0, 7.0], [0.0, 0.0]]])  # bogus values where ignored
    target_b = torch.where(target_ignored_then_matching == -1, target_ignored_then_matching, target_b)
    loss_b = criterion(logits_b, target_b)

    assert torch.allclose(loss_a, loss_b)
    assert not torch.isnan(criterion(logits, target_all_ignored))


def test_confusion_counts_perfect_prediction():
    # Large positive/negative logits -> confident sigmoid predictions.
    logits = torch.tensor([[[[10.0, -10.0], [10.0, -10.0]]]])
    target = torch.tensor([[[1.0, 0.0], [1.0, 0.0]]])

    tp, fp, fn, tn = confusion_counts(logits, target)
    assert (tp, fp, fn, tn) == (2.0, 0.0, 0.0, 2.0)
    assert iou_score(tp, fp, fn) == pytest.approx(1.0)
    assert f1_score(tp, fp, fn) == pytest.approx(1.0)


def test_confusion_counts_excludes_ignored_pixels():
    logits = torch.tensor([[[[10.0, 10.0], [10.0, 10.0]]]])
    target = torch.tensor([[[1.0, -1.0], [-1.0, -1.0]]])

    tp, fp, fn, tn = confusion_counts(logits, target)
    assert (tp, fp, fn, tn) == (1.0, 0.0, 0.0, 0.0)
