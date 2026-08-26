"""Build a t0/t1/label manifest CSV from a Sen1Floods11 checkout.

Sen1Floods11 (Bonafilia et al., 2020) is single-date per event: one
Sentinel-1 GRD acquisition and its hand-labeled flood mask per chip, plus a
hand-labeled JRC permanent-water layer for the same footprint. There is no
second Sentinel-1 date in the public "HandLabeled" release, so this script
treats the JRC permanent-water layer as the pre-flood reference (t0) and the
event Sentinel-1 scene as the post-flood observation (t1) -- i.e. "did this
pixel become water that historically wasn't" rather than "did water move
between two SAR dates". This mirrors common practice in operational flood
mapping, where a permanent-water baseline stands in for a genuine pre-event
image.

If you have your own two-date Sentinel-1 archive (a real pre-flood and
post-flood acquisition pair), point --t0-dir at the pre-flood S1 GeoTIFFs
and --t0-layer at their suffix instead of the JRC layer; the rest of the
pipeline (dataset.py, model.py) is agnostic to which sensor/date t0 comes
from.

Expected directory layout (matches the official repo's `v1.1/data/flood_events/HandLabeled/`):
    <root>/S1Hand/<EVENT>_<CHIP>_S1Hand.tif
    <root>/JRCWaterHand/<EVENT>_<CHIP>_JRCWaterHand.tif
    <root>/LabelHand/<EVENT>_<CHIP>_LabelHand.tif

Split files list one "<EVENT>_<CHIP>" per line, matching the official
`splits/flood_handlabeled/flood_{train,valid,test}_data.txt` files.

Usage:
    python scripts/build_sen1floods11_manifest.py \
        --root /data/sen1floods11/v1.1/data/flood_events/HandLabeled \
        --split-file /data/sen1floods11/v1.1/splits/flood_handlabeled/flood_train_data.txt \
        --out manifests/train.csv
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, help="Path to the HandLabeled data root")
    p.add_argument("--split-file", required=True, help="Text file with one EVENT_CHIP id per line")
    p.add_argument("--out", required=True, help="Output manifest CSV path")
    p.add_argument("--t0-dir", default="JRCWaterHand")
    p.add_argument("--t0-layer", default="JRCWaterHand")
    p.add_argument("--t1-dir", default="S1Hand")
    p.add_argument("--t1-layer", default="S1Hand")
    p.add_argument("--label-dir", default="LabelHand")
    p.add_argument("--label-layer", default="LabelHand")
    return p.parse_args()


def main():
    args = parse_args()
    root = Path(args.root)
    chip_ids = [line.strip() for line in Path(args.split_file).read_text().splitlines() if line.strip()]

    rows = []
    skipped = []
    for chip_id in chip_ids:
        t0_path = root / args.t0_dir / f"{chip_id}_{args.t0_layer}.tif"
        t1_path = root / args.t1_dir / f"{chip_id}_{args.t1_layer}.tif"
        label_path = root / args.label_dir / f"{chip_id}_{args.label_layer}.tif"

        if not (t0_path.exists() and t1_path.exists() and label_path.exists()):
            skipped.append(chip_id)
            continue

        rows.append(
            {"t0_path": str(t0_path), "t1_path": str(t1_path), "label_path": str(label_path)}
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["t0_path", "t1_path", "label_path"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"wrote {len(rows)} rows to {out_path}")
    if skipped:
        print(f"skipped {len(skipped)} chips with missing files, e.g. {skipped[:5]}")


if __name__ == "__main__":
    main()
