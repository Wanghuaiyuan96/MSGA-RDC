from __future__ import annotations

import numpy as np

from msga_rdc.metrics import frame_metrics, moving_average, normalize_score_dict


def test_frame_metrics_and_post_processing() -> None:
    scores = {0: np.asarray([0.1, 0.2, 0.8, 0.9], dtype=np.float32)}
    labels = {0: np.asarray([0, 0, 1, 1], dtype=np.float32)}

    metrics = frame_metrics(scores, labels)
    normalized = normalize_score_dict(scores, mode="minmax")
    smoothed = moving_average(scores[0], window=3)

    assert metrics["frame_auc"] == 1.0
    assert metrics["frame_ap"] == 1.0
    assert np.isclose(normalized[0].min(), 0.0)
    assert np.isclose(normalized[0].max(), 1.0)
    assert smoothed.shape == scores[0].shape
