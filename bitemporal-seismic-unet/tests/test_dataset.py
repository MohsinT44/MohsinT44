import csv

import numpy as np
import pytest
import torch

rasterio = pytest.importorskip("rasterio")

from bitemporal_seismic_unet.dataset import BandStats, BiTemporalFloodDataset


def _write_tif(path, array):
    # array: (bands, H, W)
    bands, h, w = array.shape
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=h,
        width=w,
        count=bands,
        dtype=array.dtype,
    ) as dst:
        dst.write(array)


@pytest.fixture
def manifest(tmp_path):
    t0 = np.full((1, 4, 4), 50.0, dtype=np.float32)  # JRC-style 0-100 layer
    t1 = np.full((2, 4, 4), -10.0, dtype=np.float32)  # S1 dB VV/VH
    label = np.zeros((1, 4, 4), dtype=np.float32)
    label[0, 0, 0] = 1.0
    label[0, 1, 1] = -1.0  # no-data pixel

    t0_path = tmp_path / "t0.tif"
    t1_path = tmp_path / "t1.tif"
    label_path = tmp_path / "label.tif"
    _write_tif(t0_path, t0)
    _write_tif(t1_path, t1)
    _write_tif(label_path, label)

    manifest_path = tmp_path / "manifest.csv"
    with open(manifest_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["t0_path", "t1_path", "label_path"])
        writer.writeheader()
        writer.writerow({"t0_path": str(t0_path), "t1_path": str(t1_path), "label_path": str(label_path)})

    return manifest_path


def test_dataset_loads_and_normalizes(manifest):
    ds = BiTemporalFloodDataset(str(manifest))
    assert len(ds) == 1

    t0, t1, label = ds[0]
    assert t0.shape == (1, 4, 4)
    assert t1.shape == (2, 4, 4)
    assert label.shape == (4, 4)

    # 50 in a [0, 100] clip range normalizes to 0.5.
    assert torch.allclose(t0, torch.full_like(t0, 0.5), atol=1e-5)
    # -10 dB in a [-30, 0] clip range normalizes to 2/3.
    assert torch.allclose(t1, torch.full_like(t1, 2 / 3), atol=1e-4)

    assert label[0, 0].item() == 1.0
    assert label[1, 1].item() == -1.0


def test_band_stats_clips_out_of_range_values():
    stats = BandStats(clip_min=0.0, clip_max=10.0)
    out = stats.normalize(np.array([-5.0, 0.0, 5.0, 15.0]))
    assert np.allclose(out, [0.0, 0.0, 0.5, 1.0])
