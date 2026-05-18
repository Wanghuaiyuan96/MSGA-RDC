from __future__ import annotations

import argparse
from pathlib import Path

from .data import (
    PoseRecord,
    PoseWindowDataset,
    infer_num_joints_from_records,
    make_synthetic_records,
    records_from_asd,
    records_from_npy_dir,
    records_from_npz,
)


def add_data_args(parser: argparse.ArgumentParser, default_split: str) -> None:
    parser.add_argument("--dataset", choices=["asd", "npy-dir", "npz", "synthetic"], default="asd")
    parser.add_argument("--data-root", type=Path, default=Path("data/asd/pose"))
    parser.add_argument("--split", default=default_split)
    parser.add_argument("--npz-sequence-key", default="sequences")
    parser.add_argument("--npz-label-key", default="labels")
    parser.add_argument("--window-size", type=int, default=None)
    parser.add_argument("--window-stride", type=int, default=None)
    parser.add_argument("--num-joints", default="auto")
    parser.add_argument("--no-normalize", action="store_true")
    parser.add_argument("--conf-threshold", type=float, default=0.05)
    parser.add_argument("--cache-size", type=int, default=16)
    parser.add_argument("--synthetic-count", type=int, default=24)
    parser.add_argument("--synthetic-length", type=int, default=96)
    parser.add_argument("--synthetic-anomaly-fraction", type=float, default=None)
    parser.add_argument("--seed", type=int, default=7)


def build_records_from_args(args: argparse.Namespace, split: str | None = None) -> list[PoseRecord]:
    split = split or args.split
    if args.dataset == "asd":
        return records_from_asd(args.data_root, split)
    if args.dataset == "npy-dir":
        return records_from_npy_dir(args.data_root, split)
    if args.dataset == "npz":
        return records_from_npz(args.data_root, args.npz_sequence_key, args.npz_label_key)
    if args.dataset == "synthetic":
        frac = args.synthetic_anomaly_fraction
        if frac is None:
            frac = 0.0 if split == "train" else 0.5
        joints = 17 if args.num_joints == "auto" else int(args.num_joints)
        return make_synthetic_records(args.synthetic_count, args.synthetic_length, joints, frac, args.seed)
    raise ValueError(f"unsupported dataset {args.dataset}")


def build_dataset_from_args(
    args: argparse.Namespace,
    window_size: int,
    window_stride: int,
    num_joints: int | str,
    split: str | None = None,
    normal_only: bool = False,
) -> PoseWindowDataset:
    records = build_records_from_args(args, split)
    if normal_only:
        records = [record for record in records if record.file_label <= 0.0]
    if not records:
        raise ValueError("no records left after filtering; check split and normal_only")
    if num_joints == "auto":
        num_joints = infer_num_joints_from_records(records)
    return PoseWindowDataset(
        records=records,
        window_size=window_size,
        window_stride=window_stride,
        num_joints=int(num_joints),
        normalize=not args.no_normalize,
        conf_threshold=args.conf_threshold,
        cache_size=args.cache_size,
    )
