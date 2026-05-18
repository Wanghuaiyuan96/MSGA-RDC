from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class MSGARDCConfig:
    """Configuration for the engineering reproduction of MSGA-RDC."""

    num_joints: int = 17
    coord_dim: int = 2
    window_size: int = 64
    window_stride: int = 16
    patch_len: int = 16
    patch_stride: int = 4
    hidden_dim: int = 64
    num_layers: int = 3
    num_clusters: int = 10
    reduction_ratio: int = 4
    topk_ratio: float = 0.5
    dropout: float = 0.1
    mlp_ratio: float = 2.0
    adjacency_prior_weight: float = 0.1
    use_positional_encoding: bool = True
    use_aan: bool = True
    use_clustering: bool = True
    use_contrastive: bool = True

    @property
    def num_patches(self) -> int:
        if self.window_size < self.patch_len:
            return 1
        return 1 + (self.window_size - self.patch_len) // self.patch_stride

    @property
    def num_nodes(self) -> int:
        return self.num_joints * self.num_patches

    def validate(self) -> None:
        if self.num_joints <= 0:
            raise ValueError("num_joints must be positive")
        if self.coord_dim != 2:
            raise ValueError("this implementation expects normalized xy coordinates")
        if self.window_size <= 0 or self.window_stride <= 0:
            raise ValueError("window_size and window_stride must be positive")
        if self.patch_len <= 0 or self.patch_stride <= 0:
            raise ValueError("patch_len and patch_stride must be positive")
        if self.patch_len > self.window_size:
            raise ValueError("patch_len cannot exceed window_size")
        if not 0.0 < self.topk_ratio <= 1.0:
            raise ValueError("topk_ratio must be in (0, 1]")
        if self.hidden_dim <= 0 or self.num_layers <= 0:
            raise ValueError("hidden_dim and num_layers must be positive")
        if self.num_clusters <= 1:
            raise ValueError("num_clusters must be greater than one")
        if self.mlp_ratio <= 0:
            raise ValueError("mlp_ratio must be positive")
        if not 0.0 <= self.adjacency_prior_weight <= 1.0:
            raise ValueError("adjacency_prior_weight must be in [0, 1]")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict) -> "MSGARDCConfig":
        allowed = {field.name for field in cls.__dataclass_fields__.values()}
        return cls(**{key: value for key, value in values.items() if key in allowed})
