from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .cli import add_data_args, build_dataset_from_args
from .config import MSGARDCConfig
from .eval_utils import compute_metrics, score_dataset, score_statistics, write_frame_scores
from .metrics import normalize_score_dict, smooth_score_dict
from .model import MSGARDC
from .utils import write_json
from .visualization import plot_score_curve, write_video_score_summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate MSGA-RDC and report frame-level AUC when labels exist.")
    add_data_args(parser, default_split="test")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/eval"))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--cluster-weight", type=float, default=1.0)
    parser.add_argument("--score-normalization", choices=["none", "zscore", "minmax"], default="none")
    parser.add_argument("--smooth-window", type=int, default=1)
    parser.add_argument("--plot-top-k", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = MSGARDCConfig.from_dict(checkpoint["config"])
    config.validate()

    dataset = build_dataset_from_args(
        args,
        window_size=args.window_size or config.window_size,
        window_stride=args.window_stride or config.window_stride,
        num_joints=config.num_joints,
        split=args.split,
        normal_only=False,
    )
    device = torch.device(args.device)
    model = MSGARDC(config).to(device)
    model.load_state_dict(checkpoint["model"], strict=True)

    frame_scores, labels, rows = score_dataset(
        model,
        dataset,
        batch_size=args.batch_size,
        device=device,
        num_workers=args.num_workers,
        cluster_weight=args.cluster_weight,
    )
    norm_stats = checkpoint.get("score_stats", {}).get("total")
    frame_scores = normalize_score_dict(frame_scores, args.score_normalization, stats=norm_stats)
    frame_scores = smooth_score_dict(frame_scores, args.smooth_window)
    metrics = compute_metrics(frame_scores, labels)
    stats = score_statistics(frame_scores, labels)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_frame_scores(args.out_dir / "frame_scores.csv", dataset, frame_scores, labels)
    write_video_score_summary(args.out_dir / "video_summary.csv", dataset, frame_scores, labels)
    (args.out_dir / "window_scores.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    summary = {
        "checkpoint": str(args.checkpoint),
        "split": args.split,
        "records": len(dataset.records),
        "windows": len(dataset),
        "score_normalization": args.score_normalization,
        "smooth_window": args.smooth_window,
        **metrics,
        **stats,
    }
    if args.plot_top_k > 0:
        ranked = sorted(frame_scores, key=lambda idx: float(np.max(frame_scores[idx])), reverse=True)[: args.plot_top_k]
        for idx in ranked:
            plot_score_curve(
                args.out_dir / "plots" / f"{dataset.records[idx].video_id}.png",
                frame_scores[idx],
                labels[idx],
                title=dataset.records[idx].video_id,
            )
    write_json(args.out_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
