from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from .cli import add_data_args, build_dataset_from_args, build_records_from_args
from .utils import write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect pose records and window counts before training.")
    add_data_args(parser, default_split="train")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--normal-only", action="store_true")
    return parser.parse_args()


def summarize_records(args: argparse.Namespace) -> dict:
    records = build_records_from_args(args, args.split)
    if args.normal_only:
        records = [record for record in records if record.file_label <= 0.0]
    lengths = np.asarray([record.length for record in records], dtype=np.float32)
    labels = np.asarray([record.file_label for record in records], dtype=np.float32)
    sources = Counter(record.source for record in records)
    summary = {
        "dataset": args.dataset,
        "split": args.split,
        "records": len(records),
        "sources": dict(sources),
        "file_positive_ratio": float(labels.mean()) if labels.size else 0.0,
        "length_min": int(lengths.min()) if lengths.size else 0,
        "length_mean": float(lengths.mean()) if lengths.size else 0.0,
        "length_max": int(lengths.max()) if lengths.size else 0,
        "examples": [
            {
                "video_id": record.video_id,
                "path": str(record.path) if record.path else None,
                "length": record.length,
                "file_label": record.file_label,
                "source": record.source,
            }
            for record in records[:10]
        ],
    }
    return summary


def main() -> None:
    args = parse_args()
    window_size = args.window_size or 64
    window_stride = args.window_stride or 16
    summary = summarize_records(args)
    dataset = build_dataset_from_args(
        args,
        window_size=window_size,
        window_stride=window_stride,
        num_joints=args.num_joints,
        split=args.split,
        normal_only=args.normal_only,
    )
    summary.update(
        {
            "window_size": window_size,
            "window_stride": window_stride,
            "num_joints": dataset.num_joints,
            "windows": len(dataset),
            "normal_only": args.normal_only,
        }
    )
    if args.out:
        write_json(args.out, summary)
    print(summary)


if __name__ == "__main__":
    main()
