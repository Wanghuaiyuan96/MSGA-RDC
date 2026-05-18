from __future__ import annotations

import numpy as np

from msga_rdc.preprocess import fit_num_joints, interpolate_missing, normalize_pose


def test_preprocess_interpolates_and_normalizes() -> None:
    seq = np.zeros((5, 3, 3), dtype=np.float32)
    seq[:, :, 2] = 1.0
    seq[:, 0, :2] = np.asarray([[0, 0], [1, 1], [0, 0], [3, 3], [4, 4]], dtype=np.float32)
    seq[:, 1, :2] = np.asarray([[1, 0], [2, 1], [3, 2], [4, 3], [5, 4]], dtype=np.float32)
    seq[:, 2, :2] = np.asarray([[0, 1], [1, 2], [2, 3], [3, 4], [4, 5]], dtype=np.float32)

    xy = interpolate_missing(seq, conf_threshold=0.05)
    normed = normalize_pose(xy)
    fitted = fit_num_joints(normed, num_joints=5)

    assert xy.shape == (5, 3, 2)
    assert fitted.shape == (5, 5, 2)
    assert np.isfinite(fitted).all()
