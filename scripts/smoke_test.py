from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def run(cmd: list[str]) -> None:
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    out_dir = Path("outputs/smoke")
    run(
        [
            sys.executable,
            "-m",
            "msga_rdc.train",
            "--dataset",
            "synthetic",
            "--out-dir",
            str(out_dir),
            "--epochs",
            "2",
            "--warmup-epochs",
            "1",
            "--batch-size",
            "4",
            "--hidden-dim",
            "16",
            "--num-layers",
            "1",
            "--num-clusters",
            "4",
            "--synthetic-count",
            "8",
            "--synthetic-length",
            "80",
            "--window-stride",
            "32",
            "--device",
            "cpu",
        ]
    )
    run(
        [
            sys.executable,
            "-m",
            "msga_rdc.evaluate",
            "--dataset",
            "synthetic",
            "--checkpoint",
            str(out_dir / "checkpoint_last.pt"),
            "--out-dir",
            str(out_dir / "eval"),
            "--batch-size",
            "4",
            "--synthetic-count",
            "8",
            "--synthetic-length",
            "80",
            "--window-stride",
            "32",
            "--device",
            "cpu",
        ]
    )


if __name__ == "__main__":
    main()
