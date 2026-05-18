from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score


@dataclass
class ScoreStats:
    mean: float
    std: float
    minimum: float
    maximum: float


def flatten_scores(
    frame_scores: dict[int, np.ndarray],
    frame_labels: dict[int, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    keys = sorted(frame_scores)
    scores = np.concatenate([np.asarray(frame_scores[idx], dtype=np.float32) for idx in keys])
    labels = np.concatenate(
        [
            np.asarray(frame_labels[idx], dtype=np.float32)[: frame_scores[idx].shape[0]]
            for idx in keys
        ]
    )
    return scores, labels


def describe_scores(scores: np.ndarray) -> ScoreStats:
    values = np.asarray(scores, dtype=np.float32)
    return ScoreStats(
        mean=float(values.mean()),
        std=float(values.std() + 1e-8),
        minimum=float(values.min()),
        maximum=float(values.max()),
    )


def normalize_array(scores: np.ndarray, mode: str, stats: ScoreStats | dict | None = None) -> np.ndarray:
    values = np.asarray(scores, dtype=np.float32)
    if mode == "none":
        return values
    if stats is None:
        stats = describe_scores(values)
    if isinstance(stats, dict):
        stats = ScoreStats(
            mean=float(stats.get("mean", 0.0)),
            std=float(stats.get("std", 1.0)),
            minimum=float(stats.get("minimum", stats.get("min", 0.0))),
            maximum=float(stats.get("maximum", stats.get("max", 1.0))),
        )
    if mode == "zscore":
        return (values - stats.mean) / max(stats.std, 1e-8)
    if mode == "minmax":
        return (values - stats.minimum) / max(stats.maximum - stats.minimum, 1e-8)
    raise ValueError(f"unsupported normalization mode: {mode}")


def normalize_score_dict(
    frame_scores: dict[int, np.ndarray],
    mode: str,
    stats: ScoreStats | dict | None = None,
) -> dict[int, np.ndarray]:
    if mode == "none":
        return frame_scores
    if stats is None:
        stats = describe_scores(np.concatenate(list(frame_scores.values())))
    return {idx: normalize_array(values, mode, stats).astype(np.float32) for idx, values in frame_scores.items()}


def moving_average(scores: np.ndarray, window: int) -> np.ndarray:
    values = np.asarray(scores, dtype=np.float32)
    if window <= 1 or values.size == 0:
        return values
    pad_left = window // 2
    pad_right = window - 1 - pad_left
    padded = np.pad(values, (pad_left, pad_right), mode="edge")
    kernel = np.ones(window, dtype=np.float32) / float(window)
    return np.convolve(padded, kernel, mode="valid").astype(np.float32)


def smooth_score_dict(frame_scores: dict[int, np.ndarray], window: int) -> dict[int, np.ndarray]:
    return {idx: moving_average(values, window) for idx, values in frame_scores.items()}


def best_f1_threshold(labels: np.ndarray, scores: np.ndarray) -> dict[str, float | None]:
    if np.unique(labels).size < 2:
        return {"threshold": None, "precision": None, "recall": None, "f1": None}
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    f1 = 2.0 * precision * recall / np.maximum(precision + recall, 1e-8)
    best_idx = int(np.nanargmax(f1))
    threshold = float(thresholds[min(best_idx, thresholds.size - 1)]) if thresholds.size else None
    return {
        "threshold": threshold,
        "precision": float(precision[best_idx]),
        "recall": float(recall[best_idx]),
        "f1": float(f1[best_idx]),
    }


def frame_metrics(frame_scores: dict[int, np.ndarray], frame_labels: dict[int, np.ndarray]) -> dict[str, float | None]:
    scores, labels = flatten_scores(frame_scores, frame_labels)
    positive_classes = np.unique(labels)
    summary: dict[str, float | None] = {
        "frame_auc": None,
        "frame_ap": None,
        "best_f1": None,
        "best_threshold": None,
    }
    if positive_classes.size < 2:
        return summary
    best = best_f1_threshold(labels, scores)
    summary.update(
        {
            "frame_auc": float(roc_auc_score(labels, scores)),
            "frame_ap": float(average_precision_score(labels, scores)),
            "best_f1": best["f1"],
            "best_threshold": best["threshold"],
        }
    )
    return summary
