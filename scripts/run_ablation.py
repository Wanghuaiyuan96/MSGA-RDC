from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path


ABLATIONS = {
    "baseline": ["--disable-aan", "--disable-clustering", "--disable-contrastive"],
    "aan_only": ["--disable-clustering", "--disable-contrastive"],
    "dc_only": ["--disable-aan", "--disable-contrastive"],
    "full": [],
    "no_contrastive": ["--disable-contrastive"],
    "topk_030": ["--topk-ratio", "0.3"],
    "topk_070": ["--topk-ratio", "0.7"],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run or print MSGA-RDC ablation commands.")
    parser.add_argument("--dataset", default="asd")
    parser.add_argument("--data-root", default="data/asd/pose")
    parser.add_argument("--out-root", type=Path, default=Path("outputs/ablations"))
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--names", nargs="*", default=list(ABLATIONS))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for name in args.names:
        if name not in ABLATIONS:
            raise ValueError(f"unknown ablation {name}; choices: {sorted(ABLATIONS)}")
        cmd = [
            sys.executable,
            "-m",
            "msga_rdc.train",
            "--dataset",
            args.dataset,
            "--data-root",
            args.data_root,
            "--split",
            "train",
            "--eval-split",
            "val",
            "--out-dir",
            str(args.out_root / name),
            "--epochs",
            str(args.epochs),
            "--batch-size",
            str(args.batch_size),
            "--device",
            args.device,
            *ABLATIONS[name],
        ]
        print(" ".join(shlex.quote(part) for part in cmd), flush=True)
        if not args.dry_run:
            subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
