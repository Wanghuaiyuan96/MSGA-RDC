from __future__ import annotations

import json
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from .preprocess import (
    choose_best_sequence,
    fit_num_joints,
    interpolate_missing,
    load_npy_sequence,
    load_pose_json_sequences,
    normalize_pose,
)


@dataclass
class PoseRecord:
    path: Optional[Path]
    video_id: str
    length: int
    file_label: float = 0.0
    frame_labels: Optional[np.ndarray] = None
    source: str = "json"
    array: Optional[np.ndarray] = None


def infer_file_label(name: str) -> float:
    stem = Path(name).stem.lower()
    if "nonsleepy" in stem or "normal" in stem or stem.endswith("_0"):
        return 0.0
    abnormal_tokens = ("abnormal", "sleepy", "yawning", "slowblink", "nodding")
    if any(token in stem for token in abnormal_tokens):
        return 1.0
    if stem.endswith("_5") or stem.endswith("_10") or "_10_" in stem:
        return 1.0
    return 0.0


def records_from_asd(root: str | Path, split: str) -> list[PoseRecord]:
    root = Path(root)
    meta_path = root / "meta" / f"{split}.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    labels_by_video = meta.get("metainfo", {}).get("video_label", {})
    records: list[PoseRecord] = []
    for item in meta.get("data_list", []):
        video_id = str(item["file_info"])
        labels = np.asarray(labels_by_video.get(video_id, []), dtype=np.float32)
        file_label = float(labels.max()) if labels.size else infer_file_label(item.get("file_type", video_id))
        records.append(
            PoseRecord(
                path=root / item["filepath"],
                video_id=video_id,
                length=int(labels.size) if labels.size else 0,
                file_label=file_label,
                frame_labels=labels if labels.size else None,
                source="json",
            )
        )
    return records


def records_from_npy_dir(root: str | Path, split: str | None = None) -> list[PoseRecord]:
    base = Path(root)
    if split and (base / split).exists():
        base = base / split
    records: list[PoseRecord] = []
    for path in sorted(base.glob("*.npy")):
        arr = np.load(path, mmap_mode="r", allow_pickle=False)
        if arr.ndim < 2:
            continue
        records.append(
            PoseRecord(
                path=path,
                video_id=path.stem,
                length=int(arr.shape[0]),
                file_label=infer_file_label(path.name),
                source="npy",
            )
        )
    return records


def records_from_npz(path: str | Path, sequence_key: str = "sequences", label_key: str = "labels") -> list[PoseRecord]:
    data = np.load(path, allow_pickle=False)
    sequences = data[sequence_key]
    labels = data[label_key] if label_key in data else None
    records: list[PoseRecord] = []
    for idx, seq in enumerate(sequences):
        frame_labels = None
        file_label = 0.0
        if labels is not None:
            label_arr = np.asarray(labels[idx], dtype=np.float32)
            if label_arr.ndim == 0:
                file_label = float(label_arr)
            else:
                frame_labels = label_arr.reshape(-1)
                file_label = float(frame_labels.max()) if frame_labels.size else 0.0
        records.append(
            PoseRecord(
                path=None,
                video_id=f"seq_{idx:05d}",
                length=int(seq.shape[0]),
                file_label=file_label,
                frame_labels=frame_labels,
                source="array",
                array=np.asarray(seq, dtype=np.float32),
            )
        )
    return records


def make_synthetic_records(
    count: int,
    length: int,
    num_joints: int = 17,
    anomaly_fraction: float = 0.0,
    seed: int = 7,
) -> list[PoseRecord]:
    rng = np.random.default_rng(seed)
    records: list[PoseRecord] = []
    base_x = np.linspace(-0.25, 0.25, num_joints, dtype=np.float32)
    base_y = np.linspace(-0.45, 0.45, num_joints, dtype=np.float32)
    for idx in range(count):
        t = np.linspace(0, 4 * np.pi, length, dtype=np.float32)
        seq = np.zeros((length, num_joints, 3), dtype=np.float32)
        seq[..., 0] = base_x[None, :] + 0.02 * np.sin(t[:, None] + base_y[None, :] * 5)
        seq[..., 1] = base_y[None, :] + 0.02 * np.cos(t[:, None] + base_x[None, :] * 5)
        seq[..., :2] += rng.normal(0.0, 0.004, size=seq[..., :2].shape).astype(np.float32)
        seq[..., 2] = 1.0
        labels = np.zeros(length, dtype=np.float32)
        if rng.random() < anomaly_fraction:
            start = int(length * 0.45)
            end = int(length * 0.70)
            seq[start:end, :, 1] += np.linspace(0.0, 0.35, end - start, dtype=np.float32)[:, None]
            seq[start:end, ::3, 0] += 0.15
            labels[start:end] = 1.0
        records.append(
            PoseRecord(
                path=None,
                video_id=f"synthetic_{idx:04d}",
                length=length,
                file_label=float(labels.max()),
                frame_labels=labels,
                source="array",
                array=seq,
            )
        )
    return records


class PoseWindowDataset(Dataset):
    def __init__(
        self,
        records: list[PoseRecord],
        window_size: int = 64,
        window_stride: int = 16,
        num_joints: int = 17,
        normalize: bool = True,
        conf_threshold: float = 0.05,
        cache_size: int = 16,
    ) -> None:
        if not records:
            raise ValueError("no pose records were found")
        self.records = records
        self.window_size = window_size
        self.window_stride = window_stride
        self.num_joints = num_joints
        self.normalize = normalize
        self.conf_threshold = conf_threshold
        self.cache_size = cache_size
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self.index: list[tuple[int, int, int]] = []
        self._fix_missing_lengths()
        self._build_index()

    def _fix_missing_lengths(self) -> None:
        for idx, record in enumerate(self.records):
            if record.length > 0:
                continue
            seq = self._load_sequence_uncached(record)
            record.length = int(seq.shape[0])

    def _build_index(self) -> None:
        for record_idx, record in enumerate(self.records):
            length = max(1, record.length)
            if length <= self.window_size:
                self.index.append((record_idx, 0, length))
                continue
            starts = list(range(0, length - self.window_size + 1, self.window_stride))
            tail = length - self.window_size
            if starts[-1] != tail:
                starts.append(tail)
            for start in starts:
                self.index.append((record_idx, start, min(start + self.window_size, length)))

    def __len__(self) -> int:
        return len(self.index)

    def _load_sequence_uncached(self, record: PoseRecord) -> np.ndarray:
        if record.source == "array":
            if record.array is None:
                raise ValueError(f"array record {record.video_id} has no array")
            raw = record.array
        elif record.source == "npy":
            raw = load_npy_sequence(record.path)
        elif record.source == "json":
            _, raw = choose_best_sequence(load_pose_json_sequences(record.path))
        else:
            raise ValueError(f"unsupported source {record.source}")

        xy = interpolate_missing(raw, conf_threshold=self.conf_threshold)
        if self.normalize:
            xy = normalize_pose(xy)
        return fit_num_joints(xy, self.num_joints)

    def load_sequence(self, record_idx: int) -> np.ndarray:
        if record_idx in self._cache:
            seq = self._cache.pop(record_idx)
            self._cache[record_idx] = seq
            return seq
        seq = self._load_sequence_uncached(self.records[record_idx])
        self._cache[record_idx] = seq
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return seq

    def __getitem__(self, item: int) -> dict:
        record_idx, start, end = self.index[item]
        record = self.records[record_idx]
        seq = self.load_sequence(record_idx)
        window = seq[start:end]
        valid_len = end - start
        if valid_len < self.window_size:
            pad = np.zeros((self.window_size - valid_len, self.num_joints, 2), dtype=np.float32)
            window = np.concatenate([window, pad], axis=0)

        if record.frame_labels is not None and record.frame_labels.size:
            labels = record.frame_labels[start:end].astype(np.float32)
            if labels.size < self.window_size:
                labels = np.pad(labels, (0, self.window_size - labels.size), constant_values=record.file_label)
        else:
            labels = np.full(self.window_size, record.file_label, dtype=np.float32)

        return {
            "x": torch.from_numpy(window.astype(np.float32)),
            "label": torch.tensor(float(labels.max()), dtype=torch.float32),
            "frame_labels": torch.from_numpy(labels.astype(np.float32)),
            "seq_idx": torch.tensor(record_idx, dtype=torch.long),
            "start": torch.tensor(start, dtype=torch.long),
            "end": torch.tensor(end, dtype=torch.long),
            "length": torch.tensor(record.length, dtype=torch.long),
            "video_id": record.video_id,
        }


def infer_num_joints_from_records(records: list[PoseRecord]) -> int:
    record = records[0]
    if record.source == "array":
        if record.array is None:
            raise ValueError(f"array record {record.video_id} has no array")
        return int(record.array.shape[1])
    if record.source == "npy":
        return int(load_npy_sequence(record.path).shape[1])
    if record.source == "json":
        _, raw = choose_best_sequence(load_pose_json_sequences(record.path))
        return int(raw.shape[1])
    raise ValueError(f"unsupported source {record.source}")
