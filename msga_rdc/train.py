from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import torch
from sklearn.cluster import KMeans
from torch.utils.data import DataLoader
from tqdm import tqdm

from .cli import add_data_args, build_dataset_from_args
from .config import MSGARDCConfig
from .eval_utils import score_dataset
from .losses import anomaly_score, scheduled_weight, total_loss
from .model import MSGARDC


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train MSGA-RDC on normal pose windows.")
    add_data_args(parser, default_split="train")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/msga_rdc"))
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup-epochs", type=int, default=20)
    parser.add_argument("--lambda-cluster", type=float, default=0.1)
    parser.add_argument("--lambda-contrast", type=float, default=0.05)
    parser.add_argument("--cluster-weight", type=float, default=1.0)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--num-clusters", type=int, default=10)
    parser.add_argument("--reduction-ratio", type=int, default=4)
    parser.add_argument("--topk-ratio", type=float, default=0.5)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--patch-len", type=int, default=16)
    parser.add_argument("--patch-stride", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--include-abnormal", action="store_true", help="Do not filter training records to normal only.")
    parser.add_argument("--disable-aan", action="store_true")
    parser.add_argument("--disable-clustering", action="store_true")
    parser.add_argument("--disable-contrastive", action="store_true")
    parser.add_argument("--init-centroids", action="store_true", default=True)
    return parser.parse_args()


@torch.no_grad()
def collect_embeddings(model: MSGARDC, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    embeddings = []
    for batch in loader:
        out = model(batch["x"].to(device))
        embeddings.append(out["embedding"].detach().cpu().numpy())
    return np.concatenate(embeddings, axis=0)


def initialize_centroids(model: MSGARDC, loader: DataLoader, device: torch.device) -> None:
    embeddings = collect_embeddings(model, loader, device)
    clusters = model.config.num_clusters
    if embeddings.shape[0] < clusters:
        repeats = int(np.ceil(clusters / embeddings.shape[0]))
        centers = np.tile(embeddings, (repeats, 1))[:clusters]
    else:
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        kmeans = KMeans(n_clusters=clusters, n_init=10, random_state=0)
        kmeans.fit(embeddings)
        centers = kmeans.cluster_centers_
    model.cluster_centroids.data.copy_(torch.as_tensor(centers, dtype=torch.float32, device=device))


@torch.no_grad()
def compute_train_score_stats(model: MSGARDC, loader: DataLoader, device: torch.device, cluster_weight: float) -> dict:
    model.eval()
    collected = {"total": [], "rec": [], "cluster_nll": []}
    for batch in loader:
        scores = anomaly_score(model(batch["x"].to(device)), cluster_weight=cluster_weight)
        for key in collected:
            collected[key].append(scores[key].detach().cpu().numpy())
    stats = {}
    for key, values in collected.items():
        merged = np.concatenate(values, axis=0)
        stats[key] = {"mean": float(merged.mean()), "std": float(merged.std() + 1e-8)}
    return stats


def main() -> None:
    args = parse_args()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    window_size = args.window_size or 64
    window_stride = args.window_stride or 16
    train_dataset = build_dataset_from_args(
        args,
        window_size=window_size,
        window_stride=window_stride,
        num_joints=args.num_joints,
        split=args.split,
        normal_only=not args.include_abnormal,
    )
    config = MSGARDCConfig(
        num_joints=train_dataset.num_joints,
        window_size=window_size,
        window_stride=window_stride,
        patch_len=args.patch_len,
        patch_stride=args.patch_stride,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        num_clusters=args.num_clusters,
        reduction_ratio=args.reduction_ratio,
        topk_ratio=args.topk_ratio,
        dropout=args.dropout,
        use_aan=not args.disable_aan,
        use_clustering=not args.disable_clustering,
        use_contrastive=not args.disable_contrastive,
    )
    config.validate()

    loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        drop_last=False,
    )
    score_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        drop_last=False,
    )

    device = torch.device(args.device)
    model = MSGARDC(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))

    (out_dir / "config.json").write_text(json.dumps(config.to_dict(), indent=2), encoding="utf-8")
    log_path = out_dir / "train_log.jsonl"
    best_loss = float("inf")

    for epoch in range(1, args.epochs + 1):
        if args.init_centroids and config.use_clustering and epoch == args.warmup_epochs + 1:
            initialize_centroids(model, score_loader, device)

        lambda_cluster = scheduled_weight(args.lambda_cluster, epoch, args.warmup_epochs)
        lambda_contrast = scheduled_weight(args.lambda_contrast, epoch, args.warmup_epochs)
        model.train()
        totals: dict[str, list[float]] = {"loss": [], "rec": [], "cluster": [], "contrast": []}
        progress = tqdm(loader, desc=f"epoch {epoch}/{args.epochs}", leave=False)
        for batch in progress:
            optimizer.zero_grad(set_to_none=True)
            outputs = model(batch["x"].to(device))
            loss, parts = total_loss(
                outputs,
                lambda_cluster=lambda_cluster,
                lambda_contrast=lambda_contrast,
                use_clustering=config.use_clustering,
                use_contrastive=config.use_contrastive,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            for key, value in parts.items():
                totals[key].append(value)
            progress.set_postfix(loss=np.mean(totals["loss"]), rec=np.mean(totals["rec"]))
        scheduler.step()

        row = {
            "epoch": epoch,
            "lr": scheduler.get_last_lr()[0],
            "lambda_cluster": lambda_cluster,
            "lambda_contrast": lambda_contrast,
            **{key: float(np.mean(value)) for key, value in totals.items()},
        }
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")

        checkpoint = {
            "model": model.state_dict(),
            "config": config.to_dict(),
            "score_stats": {},
            "train_args": vars(args),
        }
        torch.save(checkpoint, out_dir / "checkpoint_last.pt")
        if row["loss"] < best_loss:
            best_loss = row["loss"]
            torch.save(checkpoint, out_dir / "checkpoint_best.pt")

    stats = compute_train_score_stats(model, score_loader, device, cluster_weight=args.cluster_weight)
    checkpoint = {
        "model": model.state_dict(),
        "config": config.to_dict(),
        "score_stats": stats,
        "train_args": vars(args),
    }
    torch.save(checkpoint, out_dir / "checkpoint_last.pt")
    torch.save(checkpoint, out_dir / "checkpoint_best.pt")
    (out_dir / "score_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    frame_scores, labels, _ = score_dataset(model, train_dataset, args.batch_size, device, args.num_workers, args.cluster_weight)
    train_score_mean = float(np.concatenate(list(frame_scores.values())).mean())
    print(f"saved checkpoint to {out_dir / 'checkpoint_last.pt'}")
    print(f"train windows={len(train_dataset)} records={len(train_dataset.records)} mean_frame_score={train_score_mean:.6f}")


if __name__ == "__main__":
    main()
