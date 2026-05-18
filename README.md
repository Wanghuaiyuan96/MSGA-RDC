# MSGA-RDC

Unofficial PyTorch reproduction of **Multi-Scale Graph Attention with Reconstruction and Deep Clustering (MSGA-RDC)** for skeleton-based video anomaly detection.

This repository contains only the core source code. Datasets, extracted poses, checkpoints, logs, and training outputs are intentionally excluded.

## What Is Included

- MSGA-RDC model with patch embedding, token positional encoding, dynamic graph attention, weak skeleton-temporal adjacency prior, AAN masking, reconstruction decoder, and deep clustering.
- Training CLI with deterministic seeding, AMP, validation evaluation, checkpoint resume, score statistics, and ablation switches.
- Evaluation CLI with frame-level AUC/AP/F1, score normalization, temporal smoothing, CSV summaries, and optional score plots.
- Pose preprocessing utilities for OpenPose/AlphaPose-style JSON, generic `.npy`, and `.npz` pose arrays.
- Data inspection CLI for checking split sizes, label ratios, sequence lengths, and window counts.
- Synthetic-data smoke test that does not require private datasets.

## Installation

```bash
pip install -e .
```

For development:

```bash
pip install -e ".[dev]"
```

## Data Format

The model expects pose sequences shaped as:

```text
[T, K, C]
```

where `T` is the number of frames, `K` is the number of joints, and `C>=2` contains `x,y` coordinates plus optional confidence.

Supported inputs:

- `--dataset asd`: a metadata-driven OpenPose/AlphaPose JSON layout:

```text
data/asd/pose/
  meta/train.json
  meta/val.json
  meta/test.json
  normal/*.json
  abnormal/*.json
```

- `--dataset npy-dir`: a directory or split directory containing one `.npy` file per video.
- `--dataset npz`: one `.npz` file containing `sequences` and optional `labels`.
- `--dataset synthetic`: generated data for smoke testing.

## Smoke Test

```bash
python scripts/smoke_test.py
```

Or run the unit test:

```bash
pytest
```

## Inspect Data

Before training, inspect a split and verify that labels and window counts are sensible:

```bash
python -m msga_rdc.inspect_data \
  --dataset asd \
  --data-root data/asd/pose \
  --split train \
  --out outputs/asd_train_summary.json
```

## Training

```bash
python -m msga_rdc.train \
  --dataset asd \
  --data-root data/asd/pose \
  --split train \
  --eval-split val \
  --out-dir outputs/asd \
  --epochs 100 \
  --batch-size 64 \
  --seed 7
```

Training filters to normal videos by default, following the one-class setting used by skeleton-based video anomaly detection methods.

Useful options:

```bash
--amp                         # CUDA mixed precision
--resume outputs/asd/checkpoint_last.pt
--noise-std 0.005             # conservative coordinate jitter
--joint-dropout 0.05          # conservative joint masking
--adjacency-prior-weight 0.1  # weak COCO-17 + temporal prior
```

## Evaluation

```bash
python -m msga_rdc.evaluate \
  --dataset asd \
  --data-root data/asd/pose \
  --split test \
  --checkpoint outputs/asd/checkpoint_last.pt \
  --out-dir outputs/asd_test \
  --score-normalization zscore \
  --smooth-window 5
```

Evaluation writes:

- `summary.json`: record/window counts and frame-level AUC when labels contain both classes.
- `frame_scores.csv`: per-frame anomaly score and label.
- `video_summary.csv`: per-video score statistics.
- `window_scores.json`: raw window scores.

## Ablations

```bash
--disable-aan
--disable-clustering
--disable-contrastive
--topk-ratio 0.3
--topk-ratio 0.7
```

To print or run a small ablation suite:

```bash
python scripts/run_ablation.py --dry-run
```

## Implementation Notes

The paper does not specify every engineering detail. This reproduction uses stable defaults:

- temporal window `T=64`, patch length `16`, patch stride `4`
- dynamic adjacency from feature self-attention mixed with a weak skeleton-temporal prior
- AAN top-k as a straight-through hard mask while preserving fixed tensor shapes
- DEC-style sharpened clustering targets
- centroid-based N-pair contrastive loss
- frame score from reconstruction error plus cluster-confidence penalty

## License

MIT License. See `LICENSE`.
