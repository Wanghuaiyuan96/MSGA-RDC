from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .cli import add_data_args, build_dataset_from_args
from .config import MSGARDCConfig
from .eval_utils import compute_auc, score_dataset, write_frame_scores
from .model import MSGARDC


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate MSGA-RDC and report frame-level AUC when labels exist.")
    add_data_args(parser, default_split="test")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/eval"))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--cluster-weight", type=float, default=1.0)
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
    auc = compute_auc(frame_scores, labels)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_frame_scores(args.out_dir / "frame_scores.csv", dataset, frame_scores, labels)
    (args.out_dir / "window_scores.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    summary = {
        "checkpoint": str(args.checkpoint),
        "split": args.split,
        "records": len(dataset.records),
        "windows": len(dataset),
        "frame_auc": auc,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
