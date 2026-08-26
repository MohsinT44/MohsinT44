"""Training loop for the BiTemporal Seismic U-Net.

Usage:
    python -m bitemporal_seismic_unet.train \
        --train-manifest manifests/train.csv \
        --val-manifest manifests/valid.csv \
        --out-dir runs/exp1
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .dataset import BiTemporalFloodDataset, JRC_BAND_STATS, S1_BAND_STATS, random_flip_rotate
from .losses import BCEDiceLoss, confusion_counts, iou_score, f1_score
from .model import BiTemporalSeismicUNet


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-manifest", required=True)
    p.add_argument("--val-manifest", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--base-channels", type=int, default=32)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--t0-channels", type=int, default=1)
    p.add_argument("--t1-channels", type=int, default=2)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def run_epoch(model, loader, criterion, device, optimizer=None):
    is_train = optimizer is not None
    model.train(is_train)

    total_loss, tp_sum, fp_sum, fn_sum = 0.0, 0.0, 0.0, 0.0
    for t0, t1, label in loader:
        t0, t1, label = t0.to(device), t1.to(device), label.to(device)

        with torch.set_grad_enabled(is_train):
            logits = model(t0, t1)
            loss = criterion(logits, label)
            if is_train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        total_loss += loss.item() * t0.size(0)
        tp, fp, fn, _ = confusion_counts(logits.detach(), label)
        tp_sum += tp
        fp_sum += fp
        fn_sum += fn

    n = len(loader.dataset)
    return {
        "loss": total_loss / n,
        "iou": iou_score(tp_sum, fp_sum, fn_sum),
        "f1": f1_score(tp_sum, fp_sum, fn_sum),
    }


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_ds = BiTemporalFloodDataset(
        args.train_manifest, JRC_BAND_STATS, S1_BAND_STATS, transform=random_flip_rotate
    )
    val_ds = BiTemporalFloodDataset(args.val_manifest, JRC_BAND_STATS, S1_BAND_STATS)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers
    )

    model = BiTemporalSeismicUNet(
        t0_channels=args.t0_channels,
        t1_channels=args.t1_channels,
        base_channels=args.base_channels,
        depth=args.depth,
    ).to(args.device)

    criterion = BCEDiceLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    history = []
    best_iou = -1.0
    for epoch in range(args.epochs):
        train_metrics = run_epoch(model, train_loader, criterion, args.device, optimizer)
        val_metrics = run_epoch(model, val_loader, criterion, args.device, optimizer=None)
        scheduler.step()

        record = {"epoch": epoch, "train": train_metrics, "val": val_metrics}
        history.append(record)
        print(
            f"epoch {epoch:03d} | train loss {train_metrics['loss']:.4f} iou {train_metrics['iou']:.4f} "
            f"| val loss {val_metrics['loss']:.4f} iou {val_metrics['iou']:.4f} f1 {val_metrics['f1']:.4f}"
        )

        if val_metrics["iou"] > best_iou:
            best_iou = val_metrics["iou"]
            torch.save(model.state_dict(), out_dir / "best_model.pt")

        (out_dir / "history.json").write_text(json.dumps(history, indent=2))

    torch.save(model.state_dict(), out_dir / "last_model.pt")


if __name__ == "__main__":
    main()
