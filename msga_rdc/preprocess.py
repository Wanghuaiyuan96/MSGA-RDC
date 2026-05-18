from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np


def coerce_pose_array(array: np.ndarray) -> np.ndarray:
    """Return a pose sequence as [T, K, C]."""

    arr = np.asarray(array)
    if arr.ndim == 2:
        if arr.shape[1] % 3 == 0:
            arr = arr.reshape(arr.shape[0], arr.shape[1] // 3, 3)
        elif arr.shape[1] % 2 == 0:
            arr = arr.reshape(arr.shape[0], arr.shape[1] // 2, 2)
        else:
            raise ValueError(f"cannot infer joint layout from shape {arr.shape}")
    if arr.ndim != 3 or arr.shape[-1] < 2:
        raise ValueError(f"expected pose shape [T, K, C>=2], got {arr.shape}")
    return arr.astype(np.float32, copy=False)


def interpolate_missing(sequence: np.ndarray, conf_threshold: float = 0.05) -> np.ndarray:
    """Interpolate missing xy points and return [T, K, 2]."""

    seq = coerce_pose_array(sequence)
    xy = seq[..., :2].astype(np.float32, copy=True)
    valid = np.isfinite(xy).all(axis=-1) & ~np.all(np.isclose(xy, 0.0), axis=-1)
    if seq.shape[-1] >= 3:
        valid &= seq[..., 2] >= conf_threshold

    frames = np.arange(seq.shape[0], dtype=np.float32)
    for joint in range(seq.shape[1]):
        joint_valid = valid[:, joint]
        if not joint_valid.any():
            xy[:, joint, :] = 0.0
            continue
        for coord in range(2):
            values = xy[:, joint, coord]
            xy[:, joint, coord] = np.interp(
                frames,
                frames[joint_valid],
                values[joint_valid],
            )
    return xy


def normalize_pose(sequence_xy: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Normalize every frame by bbox center and scale.

    This keeps the reproduction independent of camera resolution and works for both
    17-joint body poses and 68-point face landmarks.
    """

    xy = np.asarray(sequence_xy, dtype=np.float32)
    valid = np.isfinite(xy).all(axis=-1) & ~np.all(np.isclose(xy, 0.0), axis=-1)
    out = np.zeros_like(xy, dtype=np.float32)
    nonzero_scales: list[float] = []

    for t in range(xy.shape[0]):
        frame = xy[t]
        mask = valid[t]
        if mask.any():
            pts = frame[mask]
            lo = pts.min(axis=0)
            hi = pts.max(axis=0)
            center = (lo + hi) * 0.5
            scale = float(np.linalg.norm(hi - lo))
            if scale > eps:
                nonzero_scales.append(scale)
        else:
            center = np.zeros(2, dtype=np.float32)
            scale = 1.0
        if scale <= eps:
            scale = float(np.median(nonzero_scales)) if nonzero_scales else 1.0
        out[t] = (frame - center) / max(scale, eps)
    return np.nan_to_num(out, copy=False)


def fit_num_joints(sequence_xy: np.ndarray, num_joints: int) -> np.ndarray:
    """Trim or zero-pad a sequence to the configured joint count."""

    seq = np.asarray(sequence_xy, dtype=np.float32)
    if seq.shape[1] == num_joints:
        return seq
    if seq.shape[1] > num_joints:
        return seq[:, :num_joints, :]
    pad = np.zeros((seq.shape[0], num_joints - seq.shape[1], seq.shape[2]), dtype=seq.dtype)
    return np.concatenate([seq, pad], axis=1)


def load_npy_sequence(path: str | Path) -> np.ndarray:
    return coerce_pose_array(np.load(path, allow_pickle=False))


def _sorted_frame_items(data: dict) -> Iterable[tuple[str, dict]]:
    def key(item: tuple[str, dict]) -> int:
        try:
            return int(item[0])
        except ValueError:
            return 0

    return sorted(data.items(), key=key)


def load_pose_json_sequences(path: str | Path) -> list[tuple[str, np.ndarray]]:
    """Load a video-level OpenPose/AlphaPose-style JSON file.

    The ASD files in this workspace use:
    {"instance": {"1": {"data": {"0000": {"data": [[x, y, c], ...]}}}}}
    """

    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    sequences: list[tuple[str, np.ndarray]] = []

    if isinstance(payload, dict) and isinstance(payload.get("instance"), dict):
        for person_id, person in payload["instance"].items():
            frames = person.get("data", {})
            pose_frames = [frame["data"] for _, frame in _sorted_frame_items(frames)]
            if pose_frames:
                sequences.append((str(person_id), coerce_pose_array(np.asarray(pose_frames))))
        return sequences

    if isinstance(payload, list):
        by_image: dict[str, list[float]] = {}
        for item in payload:
            image_id = str(item.get("image_id", item.get("frame_id", len(by_image))))
            keypoints = item.get("keypoints")
            if keypoints is not None and image_id not in by_image:
                by_image[image_id] = keypoints
        if by_image:
            frames = [np.asarray(points, dtype=np.float32).reshape(-1, 3) for _, points in _sorted_frame_items(by_image)]
            sequences.append(("1", coerce_pose_array(np.asarray(frames))))
            return sequences

    if isinstance(payload, dict) and isinstance(payload.get("people"), list):
        people = payload["people"]
        if people:
            keypoints = people[0].get("pose_keypoints_2d")
            if keypoints:
                sequences.append(("1", coerce_pose_array(np.asarray(keypoints, dtype=np.float32).reshape(1, -1, 3))))
                return sequences

    raise ValueError(f"unsupported pose JSON format: {path}")


def choose_best_sequence(sequences: list[tuple[str, np.ndarray]]) -> tuple[str, np.ndarray]:
    if not sequences:
        raise ValueError("empty sequence list")
    if len(sequences) == 1:
        return sequences[0]

    def mean_conf(item: tuple[str, np.ndarray]) -> float:
        seq = item[1]
        if seq.shape[-1] < 3:
            return 1.0
        return float(np.nanmean(seq[..., 2]))

    return max(sequences, key=mean_conf)
