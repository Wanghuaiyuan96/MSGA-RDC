from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class PoseAugmentConfig:
    noise_std: float = 0.0
    joint_dropout: float = 0.0
    time_reverse_prob: float = 0.0


class PoseAugmenter:
    """Lightweight augmentations for normal pose windows.

    These augmentations are deliberately conservative because anomaly detection is
    sensitive to destroying small motion cues.
    """

    def __init__(self, config: PoseAugmentConfig) -> None:
        self.config = config

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if self.config.noise_std > 0.0:
            x = x + torch.randn_like(x) * self.config.noise_std
        if self.config.joint_dropout > 0.0:
            keep = torch.rand(x.shape[0], 1, x.shape[2], 1, device=x.device) >= self.config.joint_dropout
            x = x * keep.to(x.dtype)
        if self.config.time_reverse_prob > 0.0:
            reverse = torch.rand((), device=x.device) < self.config.time_reverse_prob
            if bool(reverse):
                x = torch.flip(x, dims=(1,))
        return x
