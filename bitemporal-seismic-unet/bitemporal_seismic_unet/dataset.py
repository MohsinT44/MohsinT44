"""Manifest-driven bi-temporal flood dataset.

The dataset is deliberately decoupled from any one directory layout: it
reads a CSV manifest with the columns `t0_path,t1_path,label_path` and
loads each as a GeoTIFF via rasterio. `scripts/build_sen1floods11_manifest.py`
builds such a manifest from an on-disk Sen1Floods11 checkout, but any other
bi-temporal SAR/optical archive that can be described the same way (e.g. a
genuine pre-flood and post-flood Sentinel-1 pair) works with this same
loader.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

try:
    import rasterio
except ImportError:  # pragma: no cover - exercised only when rasterio is absent
    rasterio = None


@dataclass(frozen=True)
class BandStats:
    """Clip-then-rescale normalization parameters for one raster layer."""

    clip_min: float
    clip_max: float

    def normalize(self, array: np.ndarray) -> np.ndarray:
        clipped = np.clip(array, self.clip_min, self.clip_max)
        return (clipped - self.clip_min) / (self.clip_max - self.clip_min + 1e-12)


# Sentinel-1 GRD backscatter in Sen1Floods11 is stored in dB; -30/0 dB is the
# clip range used by the dataset's own baseline pre-processing.
S1_BAND_STATS = BandStats(clip_min=-30.0, clip_max=0.0)

# JRC permanent-water layers used here as the pre-flood (t0) reference encode
# either a 0/1 water mask or a 0-100 seasonality/occurrence percentage.
JRC_BAND_STATS = BandStats(clip_min=0.0, clip_max=100.0)


def read_raster(path: str) -> np.ndarray:
    if rasterio is None:
        raise ImportError("rasterio is required to read GeoTIFF chips (pip install rasterio)")
    with rasterio.open(path) as src:
        return src.read().astype(np.float32)  # (bands, H, W)


def read_manifest(manifest_path: str) -> list[dict]:
    with open(manifest_path, newline="") as f:
        rows = list(csv.DictReader(f))
    required = {"t0_path", "t1_path", "label_path"}
    missing = required - set(rows[0].keys()) if rows else required
    if missing:
        raise ValueError(f"manifest {manifest_path} is missing columns: {sorted(missing)}")
    return rows


class BiTemporalFloodDataset(Dataset):
    """Loads (t0, t1, label) triples described by a manifest CSV.

    Parameters
    ----------
    manifest_path:
        CSV file with columns `t0_path,t1_path,label_path`.
    t0_stats, t1_stats:
        Per-band clip/rescale stats applied to the t0 and t1 rasters. Default
        to the JRC permanent-water layer and Sentinel-1 dB conventions used
        by Sen1Floods11.
    transform:
        Optional callable applied to the (t0, t1, label) numpy triple before
        conversion to tensors, e.g. for joint random flips/rotations.
    """

    def __init__(
        self,
        manifest_path: str,
        t0_stats: BandStats = JRC_BAND_STATS,
        t1_stats: BandStats = S1_BAND_STATS,
        transform=None,
    ):
        self.rows = read_manifest(manifest_path)
        if not self.rows:
            raise ValueError(f"manifest {manifest_path} contains no rows")
        self.t0_stats = t0_stats
        self.t1_stats = t1_stats
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        t0 = self.t0_stats.normalize(read_raster(row["t0_path"]))
        t1 = self.t1_stats.normalize(read_raster(row["t1_path"]))
        label = read_raster(row["label_path"])[0]  # single-band ground truth

        if self.transform is not None:
            t0, t1, label = self.transform(t0, t1, label)

        return (
            torch.from_numpy(np.ascontiguousarray(t0)).float(),
            torch.from_numpy(np.ascontiguousarray(t1)).float(),
            torch.from_numpy(np.ascontiguousarray(label)).float(),
        )


def random_flip_rotate(t0: np.ndarray, t1: np.ndarray, label: np.ndarray):
    """Joint augmentation: random horizontal/vertical flip + 90-degree rotation."""
    if np.random.rand() < 0.5:
        t0, t1, label = t0[..., ::-1], t1[..., ::-1], label[..., ::-1]
    if np.random.rand() < 0.5:
        t0, t1, label = t0[..., ::-1, :], t1[..., ::-1, :], label[..., ::-1, :]
    k = np.random.randint(4)
    if k:
        t0 = np.rot90(t0, k, axes=(-2, -1))
        t1 = np.rot90(t1, k, axes=(-2, -1))
        label = np.rot90(label, k, axes=(-2, -1))
    return t0, t1, label
