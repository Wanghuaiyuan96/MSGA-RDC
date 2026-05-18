from __future__ import annotations

import torch

from msga_rdc.config import MSGARDCConfig
from msga_rdc.data import PoseWindowDataset, make_synthetic_records
from msga_rdc.losses import anomaly_score, total_loss
from msga_rdc.model import MSGARDC, build_token_adjacency_prior


def test_model_forward_on_synthetic_pose_window() -> None:
    records = make_synthetic_records(count=2, length=80, num_joints=17, anomaly_fraction=0.5)
    dataset = PoseWindowDataset(records, window_size=64, window_stride=32, num_joints=17)
    batch = torch.stack([dataset[0]["x"], dataset[1]["x"]], dim=0)

    config = MSGARDCConfig(
        num_joints=17,
        window_size=64,
        hidden_dim=16,
        num_layers=1,
        num_clusters=4,
    )
    model = MSGARDC(config)
    outputs = model(batch)

    loss, parts = total_loss(outputs, lambda_cluster=0.0, lambda_contrast=0.0)
    scores = anomaly_score(outputs)

    assert outputs["reconstruction"].shape == outputs["target"].shape
    assert outputs["embedding"].shape == (2, 32)
    assert torch.isfinite(loss)
    assert parts["rec"] > 0.0
    assert scores["total"].shape == (2,)


def test_token_adjacency_prior_is_row_normalized() -> None:
    prior = build_token_adjacency_prior(num_joints=17, num_patches=3)
    assert prior.shape == (51, 51)
    assert torch.allclose(prior.sum(dim=-1), torch.ones(51))
