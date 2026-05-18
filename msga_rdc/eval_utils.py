from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import PoseWindowDataset
from .losses import anomaly_score
from .metrics import flatten_scores, frame_metrics


@torch.no_grad()
def score_dataset(
    model: torch.nn.Module,
    dataset: PoseWindowDataset,
    batch_size: int,
    device: torch.device,
    num_workers: int = 0,
    cluster_weight: float = 1.0,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray], list[dict[str, float | int | str]]]:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    model.eval()
    sums = {idx: np.zeros(record.length, dtype=np.float64) for idx, record in enumerate(dataset.records)}
    counts = {idx: np.zeros(record.length, dtype=np.float64) for idx, record in enumerate(dataset.records)}
    labels = {
        idx: (
            record.frame_labels.astype(np.float32)
            if record.frame_labels is not None and record.frame_labels.size
            else np.full(record.length, record.file_label, dtype=np.float32)
        )
        for idx, record in enumerate(dataset.records)
    }
    rows: list[dict[str, float | int | str]] = []

    for batch in loader:
        x = batch["x"].to(device)
        scores = anomaly_score(model(x), cluster_weight=cluster_weight)
        total = scores["total"].detach().cpu().numpy()
        rec = scores["rec"].detach().cpu().numpy()
        cluster = scores["cluster_nll"].detach().cpu().numpy()
        seq_idx = batch["seq_idx"].numpy()
        starts = batch["start"].numpy()
        ends = batch["end"].numpy()
        video_ids = batch["video_id"]
        for i, score in enumerate(total):
            idx = int(seq_idx[i])
            start = int(starts[i])
            end = int(ends[i])
            if end <= start:
                continue
            sums[idx][start:end] += float(score)
            counts[idx][start:end] += 1.0
            rows.append(
                {
                    "video_id": str(video_ids[i]),
                    "seq_idx": idx,
                    "start": start,
                    "end": end,
                    "score": float(score),
                    "rec": float(rec[i]),
                    "cluster_nll": float(cluster[i]),
                }
            )

    frame_scores: dict[int, np.ndarray] = {}
    for idx in sums:
        denom = np.maximum(counts[idx], 1.0)
        frame_scores[idx] = (sums[idx] / denom).astype(np.float32)
    return frame_scores, labels, rows


def compute_auc(frame_scores: dict[int, np.ndarray], frame_labels: dict[int, np.ndarray]) -> float | None:
    return frame_metrics(frame_scores, frame_labels)["frame_auc"]


def compute_metrics(frame_scores: dict[int, np.ndarray], frame_labels: dict[int, np.ndarray]) -> dict[str, float | None]:
    return frame_metrics(frame_scores, frame_labels)


def score_statistics(frame_scores: dict[int, np.ndarray], frame_labels: dict[int, np.ndarray]) -> dict[str, float]:
    scores, labels = flatten_scores(frame_scores, frame_labels)
    return {
        "score_mean": float(scores.mean()),
        "score_std": float(scores.std() + 1e-8),
        "score_min": float(scores.min()),
        "score_max": float(scores.max()),
        "positive_frame_ratio": float(labels.mean()) if labels.size else 0.0,
    }


def write_frame_scores(
    out_path: str | Path,
    dataset: PoseWindowDataset,
    frame_scores: dict[int, np.ndarray],
    frame_labels: dict[int, np.ndarray],
) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["video_id", "frame", "score", "label"])
        for idx, record in enumerate(dataset.records):
            scores = frame_scores[idx]
            labels = frame_labels[idx]
            for frame, score in enumerate(scores):
                label = float(labels[frame]) if frame < labels.shape[0] else float(record.file_label)
                writer.writerow([record.video_id, frame, float(score), label])
