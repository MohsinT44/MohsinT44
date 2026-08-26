"""Run a trained BiTemporal Seismic U-Net over a manifest and write predicted masks.

Usage:
    python -m bitemporal_seismic_unet.predict \
        --manifest manifests/test.csv \
        --checkpoint runs/exp1/best_model.pt \
        --out-dir predictions/
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from .dataset import JRC_BAND_STATS, S1_BAND_STATS, read_manifest, read_raster
from .model import BiTemporalSeismicUNet

try:
    import rasterio
except ImportError:  # pragma: no cover
    rasterio = None


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--base-channels", type=int, default=32)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--t0-channels", type=int, default=1)
    p.add_argument("--t1-channels", type=int, default=2)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main():
    args = parse_args()
    if rasterio is None:
        raise ImportError("rasterio is required to write predicted GeoTIFF masks")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = BiTemporalSeismicUNet(
        t0_channels=args.t0_channels,
        t1_channels=args.t1_channels,
        base_channels=args.base_channels,
        depth=args.depth,
    ).to(args.device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=args.device))
    model.eval()

    rows = read_manifest(args.manifest)
    with torch.no_grad():
        for row in rows:
            t0 = JRC_BAND_STATS.normalize(read_raster(row["t0_path"]))
            t1 = S1_BAND_STATS.normalize(read_raster(row["t1_path"]))
            t0_tensor = torch.from_numpy(t0).float().unsqueeze(0).to(args.device)
            t1_tensor = torch.from_numpy(t1).float().unsqueeze(0).to(args.device)

            logits = model(t0_tensor, t1_tensor)
            pred = (torch.sigmoid(logits) > args.threshold).squeeze().cpu().numpy().astype(
                np.uint8
            )

            with rasterio.open(row["t1_path"]) as src:
                profile = src.profile

            profile.update(count=1, dtype="uint8", nodata=None)
            out_path = out_dir / (Path(row["t1_path"]).stem + "_pred.tif")
            with rasterio.open(out_path, "w", **profile) as dst:
                dst.write(pred, 1)
            print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
