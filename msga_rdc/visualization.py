from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from .data import PoseWindowDataset


def write_video_score_summary(
    out_path: str | Path,
    dataset: PoseWindowDataset,
    frame_scores: dict[int, np.ndarray],
    frame_labels: dict[int, np.ndarray],
) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["video_id", "frames", "score_mean", "score_max", "label_ratio", "file_label"])
        for idx, record in enumerate(dataset.records):
            scores = frame_scores[idx]
            labels = frame_labels[idx][: scores.shape[0]]
            writer.writerow(
                [
                    record.video_id,
                    int(scores.shape[0]),
                    float(scores.mean()),
                    float(scores.max()),
                    float(labels.mean()) if labels.size else float(record.file_label),
                    float(record.file_label),
                ]
            )


def plot_score_curve(
    out_path: str | Path,
    scores: np.ndarray,
    labels: np.ndarray | None = None,
    title: str | None = None,
) -> None:
    """Write a score curve image.

    Matplotlib is imported lazily so the core package stays lightweight. Install
    matplotlib only when visual diagnostics are needed.
    """

    import matplotlib.pyplot as plt

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    x = np.arange(len(scores))
    fig, ax = plt.subplots(figsize=(12, 3))
    ax.plot(x, scores, color="#1f77b4", linewidth=1.5, label="score")
    if labels is not None and labels.size:
        lo = float(np.min(scores))
        hi = float(np.max(scores))
        height = max(hi - lo, 1e-6)
        ax.fill_between(x[: labels.shape[0]], lo, lo + labels[: scores.shape[0]] * height, color="#d62728", alpha=0.18, label="label")
    ax.set_xlabel("frame")
    ax.set_ylabel("anomaly score")
    if title:
        ax.set_title(title)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def export_attention_summary(
    out_path: str | Path,
    attention: dict[str, np.ndarray],
    num_joints: int,
    num_patches: int,
) -> None:
    """Export per-joint and per-patch AAN mask/gate averages for inspection."""

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    gate = attention.get("gate")
    mask = attention.get("mask")
    if gate is None and mask is None:
        raise ValueError("attention must contain gate or mask arrays")
    with out_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["joint", "patch", "mask_mean", "gate_mean"])
        for joint in range(num_joints):
            for patch in range(num_patches):
                idx = joint * num_patches + patch
                mask_mean = float(mask[:, idx].mean()) if mask is not None else ""
                gate_mean = float(gate[:, idx].mean()) if gate is not None else ""
                writer.writerow([joint, patch, mask_mean, gate_mean])
