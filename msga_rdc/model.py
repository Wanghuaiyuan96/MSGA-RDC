from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .config import MSGARDCConfig


class PatchEmbedding(nn.Module):
    def __init__(self, patch_len: int, patch_stride: int, coord_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.patch_len = patch_len
        self.patch_stride = patch_stride
        self.proj = nn.Linear(patch_len * coord_dim, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, K, 2] -> [B, K * P, D]
        patches = x.unfold(dimension=1, size=self.patch_len, step=self.patch_stride)
        patches = patches.permute(0, 2, 1, 4, 3).contiguous()
        patches = patches.flatten(start_dim=3)
        batch, joints, num_patches, _ = patches.shape
        embedded = self.proj(patches)
        return embedded.reshape(batch, joints * num_patches, -1)


class DynamicGraphConv(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.q = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.k = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.out = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.norm(x)
        q = self.q(h)
        k = self.k(h)
        v = self.v(h)
        logits = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(q.shape[-1])
        adjacency = torch.softmax(logits, dim=-1)
        h = torch.matmul(adjacency, v)
        h = F.relu(self.out(h))
        return x + self.dropout(h), adjacency


class AdaptiveAugmentedAttention(nn.Module):
    def __init__(self, hidden_dim: int, num_nodes: int, topk_ratio: float, reduction_ratio: int) -> None:
        super().__init__()
        self.num_nodes = num_nodes
        self.topk_ratio = topk_ratio
        self.ind_proj = nn.Linear(hidden_dim, 1)
        self.node_squeeze = nn.Linear(hidden_dim, 1)
        bottleneck = max(1, num_nodes // max(1, reduction_ratio))
        self.reduce = nn.Linear(num_nodes, bottleneck)
        self.expand = nn.Linear(bottleneck, num_nodes)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if x.shape[1] != self.num_nodes:
            raise ValueError(f"AAN expected {self.num_nodes} nodes, got {x.shape[1]}")

        normed = F.normalize(x, dim=-1)
        sim = torch.matmul(normed, normed.transpose(-1, -2))
        if self.num_nodes > 1:
            independence_prior = 1.0 - (sim.sum(dim=-1) - 1.0) / (self.num_nodes - 1)
        else:
            independence_prior = torch.ones_like(sim[..., 0])
        independence = torch.sigmoid(self.ind_proj(x).squeeze(-1) + independence_prior)

        k = max(1, int(math.ceil(self.num_nodes * self.topk_ratio)))
        threshold = torch.topk(independence, k=k, dim=1).values[:, -1:]
        hard_mask = (independence >= threshold).to(x.dtype)
        ste_mask = hard_mask + independence - independence.detach()
        masked = x * ste_mask.unsqueeze(-1)

        descriptor = self.node_squeeze(masked).squeeze(-1)
        gate = torch.sigmoid(self.expand(F.relu(self.reduce(descriptor))))
        out = masked * gate.unsqueeze(-1)
        return out, {"independence": independence, "mask": hard_mask, "gate": gate}


class MSGABlock(nn.Module):
    def __init__(self, config: MSGARDCConfig) -> None:
        super().__init__()
        self.graph = DynamicGraphConv(config.hidden_dim, config.dropout)
        self.use_aan = config.use_aan
        self.aan = AdaptiveAugmentedAttention(
            config.hidden_dim,
            config.num_nodes,
            config.topk_ratio,
            config.reduction_ratio,
        )
        self.norm = nn.LayerNorm(config.hidden_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        h, adjacency = self.graph(x)
        info: dict[str, torch.Tensor] = {"adjacency": adjacency}
        if self.use_aan:
            h, aan_info = self.aan(h)
            info.update(aan_info)
        return self.norm(h), info


class MultiGranularityDecoder(nn.Module):
    def __init__(self, hidden_dim: int, num_nodes: int) -> None:
        super().__init__()
        self.num_nodes = num_nodes
        self.hidden_dim = hidden_dim
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim * 2),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim * 2, num_nodes * hidden_dim),
        )

    def forward(self, aggregate: torch.Tensor) -> torch.Tensor:
        return self.fc(aggregate).reshape(aggregate.shape[0], self.num_nodes, self.hidden_dim)


class MSGARDC(nn.Module):
    def __init__(self, config: MSGARDCConfig) -> None:
        super().__init__()
        config.validate()
        self.config = config
        self.patch = PatchEmbedding(config.patch_len, config.patch_stride, config.coord_dim, config.hidden_dim)
        self.blocks = nn.ModuleList(MSGABlock(config) for _ in range(config.num_layers))
        self.decoders = nn.ModuleList(
            MultiGranularityDecoder(config.hidden_dim, config.num_nodes) for _ in range(config.num_layers)
        )
        self.cluster_centroids = nn.Parameter(torch.randn(config.num_clusters, config.hidden_dim * 2) * 0.02)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor | list[dict[str, torch.Tensor]]]:
        target = self.patch(x)
        h = target
        reconstructions = []
        aggregates = []
        attentions = []

        for block, decoder in zip(self.blocks, self.decoders):
            h, info = block(h)
            aggregate = torch.cat([h.mean(dim=1), h.max(dim=1).values], dim=-1)
            aggregates.append(aggregate)
            reconstructions.append(decoder(aggregate))
            attentions.append(info)

        embedding = torch.stack(aggregates, dim=0).mean(dim=0)
        reconstruction = torch.stack(reconstructions, dim=0).mean(dim=0)
        logits = torch.matmul(embedding, self.cluster_centroids.t())
        assignments = torch.softmax(logits, dim=-1)
        return {
            "target": target.detach(),
            "reconstruction": reconstruction,
            "embedding": embedding,
            "assignments": assignments,
            "centroids": self.cluster_centroids,
            "attentions": attentions,
        }
