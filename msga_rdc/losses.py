from __future__ import annotations

import torch
from torch.nn import functional as F


def target_distribution(assignments: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    weights = assignments.square() / assignments.sum(dim=0, keepdim=True).clamp_min(eps)
    return weights / weights.sum(dim=1, keepdim=True).clamp_min(eps)


def reconstruction_loss(outputs: dict) -> torch.Tensor:
    return F.mse_loss(outputs["reconstruction"], outputs["target"])


def cluster_loss(outputs: dict) -> torch.Tensor:
    p = outputs["assignments"].clamp_min(1e-8)
    q = target_distribution(p).detach()
    return F.kl_div(p.log(), q, reduction="batchmean")


def centroid_npair_loss(outputs: dict, temperature: float = 0.2) -> torch.Tensor:
    embedding = F.normalize(outputs["embedding"], dim=-1)
    centroids = F.normalize(outputs["centroids"], dim=-1)
    assignments = outputs["assignments"].detach()
    positive_idx = assignments.argmax(dim=-1)
    logits = torch.matmul(embedding, centroids.t()) / temperature
    pos = logits.gather(1, positive_idx[:, None])
    losses = torch.log1p(torch.exp(logits - pos).sum(dim=1) - 1.0)
    return losses.mean()


def scheduled_weight(base_weight: float, epoch: int, warmup_epochs: int) -> float:
    if base_weight <= 0.0:
        return 0.0
    if warmup_epochs <= 0:
        return base_weight
    if epoch <= warmup_epochs:
        return 0.0
    return base_weight * min(1.0, (epoch - warmup_epochs) / max(1, warmup_epochs))


def total_loss(
    outputs: dict,
    lambda_cluster: float,
    lambda_contrast: float,
    use_clustering: bool = True,
    use_contrastive: bool = True,
) -> tuple[torch.Tensor, dict[str, float]]:
    rec = reconstruction_loss(outputs)
    clus = cluster_loss(outputs) if use_clustering and lambda_cluster > 0 else rec.new_tensor(0.0)
    cont = centroid_npair_loss(outputs) if use_contrastive and lambda_contrast > 0 else rec.new_tensor(0.0)
    loss = rec + lambda_cluster * clus + lambda_contrast * cont
    return loss, {
        "loss": float(loss.detach().cpu()),
        "rec": float(rec.detach().cpu()),
        "cluster": float(clus.detach().cpu()),
        "contrast": float(cont.detach().cpu()),
    }


@torch.no_grad()
def anomaly_score(outputs: dict, cluster_weight: float = 1.0) -> dict[str, torch.Tensor]:
    rec = (outputs["reconstruction"] - outputs["target"]).square().mean(dim=(1, 2))
    cluster_nll = -outputs["assignments"].clamp_min(1e-8).max(dim=1).values.log()
    total = rec + cluster_weight * cluster_nll
    return {"total": total, "rec": rec, "cluster_nll": cluster_nll}
