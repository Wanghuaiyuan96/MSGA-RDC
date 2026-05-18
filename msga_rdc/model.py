from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .config import MSGARDCConfig


COCO_17_EDGES = (
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 4),
    (5, 6),
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (5, 11),
    (6, 12),
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
)


def build_token_adjacency_prior(num_joints: int, num_patches: int) -> torch.Tensor:
    """Build a weak spatial-temporal prior over patch tokens.

    MSGA-RDC uses a fully connected dynamic graph, but a small physical prior helps
    optimization and makes the reproduction less sensitive to early attention noise.
    """

    num_nodes = num_joints * num_patches
    prior = torch.zeros(num_nodes, num_nodes, dtype=torch.float32)

    def token(joint: int, patch: int) -> int:
        return joint * num_patches + patch

    for idx in range(num_nodes):
        prior[idx, idx] = 1.0

    if num_joints == 17:
        for patch in range(num_patches):
            for src, dst in COCO_17_EDGES:
                prior[token(src, patch), token(dst, patch)] = 1.0
                prior[token(dst, patch), token(src, patch)] = 1.0

    for joint in range(num_joints):
        for patch in range(num_patches - 1):
            src = token(joint, patch)
            dst = token(joint, patch + 1)
            prior[src, dst] = 1.0
            prior[dst, src] = 1.0

    return prior / prior.sum(dim=-1, keepdim=True).clamp_min(1.0)


class PatchEmbedding(nn.Module):
    def __init__(self, patch_len: int, patch_stride: int, coord_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.patch_len = patch_len
        self.patch_stride = patch_stride
        self.coord_dim = coord_dim
        self.proj = nn.Sequential(
            nn.Linear(patch_len * coord_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, K, 2] -> [B, K * P, D]
        patches = x.unfold(dimension=1, size=self.patch_len, step=self.patch_stride)
        patches = patches.permute(0, 2, 1, 4, 3).contiguous()
        patches = patches.flatten(start_dim=3)
        batch, joints, num_patches, _ = patches.shape
        embedded = self.proj(patches)
        return embedded.reshape(batch, joints * num_patches, -1)


class TokenPositionalEncoding(nn.Module):
    def __init__(self, num_joints: int, num_patches: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.joint_embed = nn.Embedding(num_joints, hidden_dim)
        self.patch_embed = nn.Embedding(num_patches, hidden_dim)
        joint_ids = torch.arange(num_joints).repeat_interleave(num_patches)
        patch_ids = torch.arange(num_patches).repeat(num_joints)
        self.register_buffer("joint_ids", joint_ids, persistent=False)
        self.register_buffer("patch_ids", patch_ids, persistent=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pos = self.joint_embed(self.joint_ids) + self.patch_embed(self.patch_ids)
        return self.dropout(x + pos.unsqueeze(0))


class DynamicGraphConv(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float, prior_weight: float) -> None:
        super().__init__()
        self.prior_weight = prior_weight
        self.norm = nn.LayerNorm(hidden_dim)
        self.q = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.k = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.out = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, prior: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.norm(x)
        q = self.q(h)
        k = self.k(h)
        v = self.v(h)
        logits = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(q.shape[-1])
        adjacency = torch.softmax(logits, dim=-1)
        if prior is not None and self.prior_weight > 0.0:
            adjacency = (1.0 - self.prior_weight) * adjacency + self.prior_weight * prior.unsqueeze(0)
        h = torch.matmul(adjacency, v)
        h = F.gelu(self.out(h))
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

        keep = max(1, int(math.ceil(self.num_nodes * self.topk_ratio)))
        threshold = torch.topk(independence, k=keep, dim=1).values[:, -1:]
        hard_mask = (independence >= threshold).to(x.dtype)
        ste_mask = hard_mask + independence - independence.detach()
        masked = x * ste_mask.unsqueeze(-1)

        descriptor = self.node_squeeze(masked).squeeze(-1)
        gate = torch.sigmoid(self.expand(F.gelu(self.reduce(descriptor))))
        out = masked * gate.unsqueeze(-1)
        return out, {"independence": independence, "mask": hard_mask, "gate": gate}


class FeedForward(nn.Module):
    def __init__(self, hidden_dim: int, mlp_ratio: float, dropout: float) -> None:
        super().__init__()
        inner = max(hidden_dim, int(round(hidden_dim * mlp_ratio)))
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, inner),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(inner, hidden_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MSGABlock(nn.Module):
    def __init__(self, config: MSGARDCConfig) -> None:
        super().__init__()
        self.graph = DynamicGraphConv(config.hidden_dim, config.dropout, config.adjacency_prior_weight)
        self.use_aan = config.use_aan
        self.aan = AdaptiveAugmentedAttention(
            config.hidden_dim,
            config.num_nodes,
            config.topk_ratio,
            config.reduction_ratio,
        )
        self.ffn_norm = nn.LayerNorm(config.hidden_dim)
        self.ffn = FeedForward(config.hidden_dim, config.mlp_ratio, config.dropout)
        self.out_norm = nn.LayerNorm(config.hidden_dim)

    def forward(self, x: torch.Tensor, prior: torch.Tensor | None = None) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        h, adjacency = self.graph(x, prior=prior)
        info: dict[str, torch.Tensor] = {"adjacency": adjacency}
        if self.use_aan:
            h, aan_info = self.aan(h)
            info.update(aan_info)
        h = h + self.ffn(self.ffn_norm(h))
        return self.out_norm(h), info


class MultiGranularityDecoder(nn.Module):
    def __init__(self, hidden_dim: int, num_nodes: int) -> None:
        super().__init__()
        self.num_nodes = num_nodes
        self.hidden_dim = hidden_dim
        self.fc = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, hidden_dim * 2),
            nn.GELU(),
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
        self.position = (
            TokenPositionalEncoding(config.num_joints, config.num_patches, config.hidden_dim, config.dropout)
            if config.use_positional_encoding
            else nn.Identity()
        )
        prior = build_token_adjacency_prior(config.num_joints, config.num_patches)
        self.register_buffer("adjacency_prior", prior, persistent=False)
        self.blocks = nn.ModuleList(MSGABlock(config) for _ in range(config.num_layers))
        self.decoders = nn.ModuleList(
            MultiGranularityDecoder(config.hidden_dim, config.num_nodes) for _ in range(config.num_layers)
        )
        self.cluster_centroids = nn.Parameter(torch.randn(config.num_clusters, config.hidden_dim * 2) * 0.02)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor | list[dict[str, torch.Tensor]]]:
        target = self.patch(x)
        h = self.position(target)
        reconstructions = []
        aggregates = []
        attentions = []

        for block, decoder in zip(self.blocks, self.decoders):
            h, info = block(h, prior=self.adjacency_prior)
            aggregate = torch.cat([h.mean(dim=1), h.max(dim=1).values], dim=-1)
            aggregates.append(aggregate)
            reconstructions.append(decoder(aggregate))
            attentions.append(info)

        embedding = torch.stack(aggregates, dim=0).mean(dim=0)
        reconstruction = torch.stack(reconstructions, dim=0).mean(dim=0)
        logits = torch.matmul(F.normalize(embedding, dim=-1), F.normalize(self.cluster_centroids, dim=-1).t())
        assignments = torch.softmax(logits, dim=-1)
        return {
            "target": target.detach(),
            "reconstruction": reconstruction,
            "embedding": embedding,
            "assignments": assignments,
            "centroids": self.cluster_centroids,
            "attentions": attentions,
        }
