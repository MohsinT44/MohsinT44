# BiTemporal Seismic U-Net for Flood Mapping (Sen1Floods11)

A PyTorch implementation of a bi-temporal, Siamese U-Net for flood-water
segmentation from Sentinel-1 SAR imagery, built around the
[Sen1Floods11](https://github.com/cloudtostreet/Sen1Floods11) dataset. The
encoder/decoder blocks use a multi-dilation residual design borrowed from
seismic image segmentation networks (fault and facies detection), hence
"Seismic U-Net" — see [References](#references).

## Why "bi-temporal" on a single-date dataset?

Sen1Floods11's hand-labeled release pairs *one* Sentinel-1 GRD acquisition
per flood event with its ground-truth flood mask — it is not a genuine
two-date SAR archive. It does, however, ship a hand-labeled **JRC permanent
water layer** for the same footprint (a pre-existing, multi-year water
occurrence baseline derived from the Landsat-based JRC Global Surface Water
dataset). This project treats that permanent-water layer as the **t0
(pre-flood) reference** and the event Sentinel-1 scene as the **t1
(post-flood) observation**, framing flood mapping as a change-detection
problem: "did this pixel become water that historically wasn't?"

The network and data loader are not hard-wired to that choice, though. If
you have a genuine two-date Sentinel-1 archive (a real pre-flood and
post-flood acquisition pair, matched channel counts), you can swap `t0` for
that pre-event scene with no code changes — only the manifest CSV and the
`--t0-channels` flag change.

## Dataset

- **Bonafilia, D., Tellman, B., Anderson, T., Issenberg, E. (2020).**
  *Sen1Floods11: A Georeferenced Dataset to Train and Test Deep Learning
  Flood Algorithms for Sentinel-1.* CVPR Workshops, pp. 210–211.
  https://github.com/cloudtostreet/Sen1Floods11

Layers used here (from `v1.1/data/flood_events/HandLabeled/`):

| Layer            | Role in this project        | Content                                             |
|------------------|------------------------------|------------------------------------------------------|
| `JRCWaterHand`   | `t0` (pre-flood reference)  | JRC permanent-water occurrence, 1 band              |
| `S1Hand`         | `t1` (post-flood/event)     | Sentinel-1 GRD, VV+VH, dB units, 2 bands            |
| `LabelHand`      | ground truth                | `{-1: no data, 0: not water, 1: water}`, 1 band     |

Download the raw data with `gsutil` (see the dataset repo for the current
bucket path), then build a manifest CSV with:

```bash
python scripts/build_sen1floods11_manifest.py \
    --root /data/sen1floods11/v1.1/data/flood_events/HandLabeled \
    --split-file /data/sen1floods11/v1.1/splits/flood_handlabeled/flood_train_data.txt \
    --out manifests/train.csv
```

Repeat for the validation/test split files. The dataset loader
(`bitemporal_seismic_unet/dataset.py`) only ever reads a manifest CSV with
columns `t0_path,t1_path,label_path`, so any other bi-temporal archive
described the same way works without touching the loader.

## Architecture

`BiTemporalSeismicUNet` (`bitemporal_seismic_unet/model.py`):

1. **Per-modality stems** (`SiameseStem`) lift `t0` and `t1` — which may
   have different band counts (1-band JRC vs. 2-band S1) — to a common
   channel width.
2. **Weight-shared Siamese encoder**: both temporal branches are pushed
   through the *same* stack of `SeismicResDilatedBlock` + `Down` modules.
   Each block runs three parallel 3x3 convolutions at dilation rates
   (1, 2, 4), fuses them with a 1x1 convolution, adds a residual
   projection, and applies a squeeze-and-excitation gate. This
   atrous-pyramid + residual pattern is the same one used by seismic fault
   and facies segmentation U-Nets to recover thin, multi-scale linear
   structures out of noisy data — a shape shared with flood-boundary
   detection in SAR speckle.
3. **Temporal fusion at every scale** (`TemporalFusion`): concatenates the
   t0/t1 feature maps with their absolute difference, then projects and
   gates the result with squeeze-and-excitation, so the network can learn
   which channels encode genuine temporal change.
4. **Decoder**: standard U-Net upsampling path (transpose convolutions +
   skip connections from the fused encoder features), reusing the same
   residual-dilated blocks.
5. **Head**: 1x1 convolution to `num_classes` logits (1 for binary
   flood/not-flood, trained with a masked BCE + Dice loss).

## References

- Ronneberger, O., Fischer, P., Brox, T. (2015). *U-Net: Convolutional
  Networks for Biomedical Image Segmentation.* MICCAI.
- Wu, X., Liang, L., Shi, Y., Fomel, S. (2019). *FaultSeg3D: Using
  synthetic data sets to train an end-to-end convolutional neural network
  for 3D seismic fault segmentation.* Geophysics, 84(3).
- Alaudah, Y., Michałowicz, P., Alfarraj, M., AlRegib, G. (2019). *A
  Machine-Learning Benchmark for Facies Classification.* Interpretation,
  7(3).
- Gao, K., Huang, K., Zhang, S., et al. (2022). *Fault Imaging of Seismic
  Data Based on a Modified U-Net with Dilated Convolution.* Applied
  Sciences, 12(5), 2451. https://doi.org/10.3390/app12052451
- (Nested-residual U-Net for fault detection on seismic structural images,
  IEEE, 2021) — multi-scale residual U-Net nesting for fine fault features.
- Daudt, R. C., Le Saux, B., Boulch, A. (2018). *Fully Convolutional
  Siamese Networks for Change Detection.* ICIP. (Source of the
  concatenation + absolute-difference temporal fusion strategy used here.)
- Hu, J., Shen, L., Sun, G. (2018). *Squeeze-and-Excitation Networks.*
  CVPR. (Channel-attention gating used throughout the encoder/decoder and
  the temporal fusion module.)
- Bonafilia, D., Tellman, B., Anderson, T., Issenberg, E. (2020).
  *Sen1Floods11: A Georeferenced Dataset to Train and Test Deep Learning
  Flood Algorithms for Sentinel-1.* CVPR Workshops.

## Usage

```bash
pip install -e .

# 1. Build manifests (see Dataset section above)
python scripts/build_sen1floods11_manifest.py --root ... --split-file ... --out manifests/train.csv
python scripts/build_sen1floods11_manifest.py --root ... --split-file ... --out manifests/valid.csv

# 2. Train
python -m bitemporal_seismic_unet.train \
    --train-manifest manifests/train.csv \
    --val-manifest manifests/valid.csv \
    --out-dir runs/exp1

# 3. Predict
python -m bitemporal_seismic_unet.predict \
    --manifest manifests/test.csv \
    --checkpoint runs/exp1/best_model.pt \
    --out-dir predictions/
```

## Tests

```bash
pip install -e . pytest
pytest tests/
```

Tests cover the model's forward/backward pass (including mismatched t0/t1
channel counts), the masked loss/metric functions (no-data pixels must not
influence gradients or scores), and the dataset loader's normalization
against synthetic GeoTIFF chips. They do not require the actual
Sen1Floods11 data to be downloaded.
