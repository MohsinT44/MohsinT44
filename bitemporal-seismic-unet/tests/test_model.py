import torch

from bitemporal_seismic_unet.model import BiTemporalSeismicUNet


def test_forward_shape_default():
    model = BiTemporalSeismicUNet(t0_channels=1, t1_channels=2, base_channels=8, depth=3)
    t0 = torch.randn(2, 1, 64, 64)
    t1 = torch.randn(2, 2, 64, 64)
    out = model(t0, t1)
    assert out.shape == (2, 1, 64, 64)


def test_forward_shape_matching_channels():
    # Genuine two-date SAR case: both branches have the same band count.
    model = BiTemporalSeismicUNet(t0_channels=2, t1_channels=2, base_channels=8, depth=2, num_classes=1)
    t0 = torch.randn(3, 2, 32, 32)
    t1 = torch.randn(3, 2, 32, 32)
    out = model(t0, t1)
    assert out.shape == (3, 1, 32, 32)


def test_backward_pass_updates_params():
    model = BiTemporalSeismicUNet(t0_channels=1, t1_channels=2, base_channels=8, depth=2)
    t0 = torch.randn(2, 1, 32, 32)
    t1 = torch.randn(2, 2, 32, 32)
    out = model(t0, t1)
    loss = out.mean()
    loss.backward()

    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert len(grads) > 0
    assert all(g is not None for g in grads)
    assert any(g.abs().sum() > 0 for g in grads)


def test_multiclass_head():
    model = BiTemporalSeismicUNet(t0_channels=1, t1_channels=2, base_channels=8, depth=2, num_classes=3)
    t0 = torch.randn(1, 1, 32, 32)
    t1 = torch.randn(1, 2, 32, 32)
    out = model(t0, t1)
    assert out.shape == (1, 3, 32, 32)


def test_invalid_depth_raises():
    try:
        BiTemporalSeismicUNet(depth=0)
    except ValueError:
        return
    raise AssertionError("expected ValueError for depth=0")
