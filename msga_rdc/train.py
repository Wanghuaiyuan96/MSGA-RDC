from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import torch
from sklearn.cluster import KMeans
from torch.utils.data import DataLoader
from tqdm import tqdm

from .augment import PoseAugmentConfig, PoseAugmenter
from .cli import add_data_args, build_dataset_from_args
from .config import MSGARDCConfig
from .eval_utils import compute_metrics, score_dataset
from .losses import anomaly_score, scheduled_weight, total_loss
from .model import MSGARDC
from .utils import MetricTracker, append_jsonl, count_parameters, set_seed, write_json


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
    parser.add_argument("--mlp-ratio", type=float, default=2.0)
    parser.add_argument("--adjacency-prior-weight", type=float, default=0.1)
    parser.add_argument("--patch-len", type=int, default=16)
    parser.add_argument("--patch-stride", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--amp", action="store_true", help="Use CUDA automatic mixed precision.")
    parser.add_argument("--noise-std", type=float, default=0.0)
    parser.add_argument("--joint-dropout", type=float, default=0.0)
    parser.add_argument("--time-reverse-prob", type=float, default=0.0)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--eval-split", default=None, help="Optional validation split, e.g. val or test.")
    parser.add_argument("--eval-every", type=int, default=1)
    parser.add_argument("--save-every", type=int, default=0)
    parser.add_argument("--include-abnormal", action="store_true", help="Do not filter training records to normal only.")
    parser.add_argument("--disable-aan", action="store_true")
    parser.add_argument("--disable-clustering", action="store_true")
    parser.add_argument("--disable-contrastive", action="store_true")
    parser.add_argument("--disable-positional-encoding", action="store_true")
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
        stats[key] = {
            "mean": float(merged.mean()),
            "std": float(merged.std() + 1e-8),
            "minimum": float(merged.min()),
            "maximum": float(merged.max()),
        }
    return stats


def make_checkpoint(
    model: MSGARDC,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    config: MSGARDCConfig,
    args: argparse.Namespace,
    epoch: int,
    best_metric: float,
    score_stats: dict | None = None,
) -> dict:
    return {
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
        "config": config.to_dict(),
        "score_stats": score_stats or {},
        "best_metric": best_metric,
        "train_args": vars(args),
    }


def main() -> None:
    args = parse_args()
    set_seed(args.seed, deterministic=args.deterministic)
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
        mlp_ratio=args.mlp_ratio,
        adjacency_prior_weight=args.adjacency_prior_weight,
        use_positional_encoding=not args.disable_positional_encoding,
        use_aan=not args.disable_aan,
        use_clustering=not args.disable_clustering,
        use_contrastive=not args.disable_contrastive,
    )
    config.validate()
    val_dataset = None
    if args.eval_split:
        val_dataset = build_dataset_from_args(
            args,
            window_size=window_size,
            window_stride=window_stride,
            num_joints=config.num_joints,
            split=args.eval_split,
            normal_only=False,
        )

    generator = torch.Generator()
    generator.manual_seed(args.seed)
    loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        drop_last=False,
        generator=generator,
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
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")
    augmenter = PoseAugmenter(
        PoseAugmentConfig(
            noise_std=args.noise_std,
            joint_dropout=args.joint_dropout,
            time_reverse_prob=args.time_reverse_prob,
        )
    )

    start_epoch = 1
    best_metric = -float("inf") if val_dataset is not None else float("inf")
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"], strict=True)
        if "optimizer" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer"])
        if "scheduler" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler"])
        if "scaler" in checkpoint:
            scaler.load_state_dict(checkpoint["scaler"])
        start_epoch = int(checkpoint.get("epoch", 0)) + 1
        best_metric = float(checkpoint.get("best_metric", best_metric))

    write_json(out_dir / "config.json", config.to_dict())
    write_json(
        out_dir / "run.json",
        {
            "train_records": len(train_dataset.records),
            "train_windows": len(train_dataset),
            "val_records": len(val_dataset.records) if val_dataset else 0,
            "val_windows": len(val_dataset) if val_dataset else 0,
            "parameters": count_parameters(model),
            "args": vars(args),
        },
    )
    log_path = out_dir / "train_log.jsonl"

    for epoch in range(start_epoch, args.epochs + 1):
        if args.init_centroids and config.use_clustering and epoch == args.warmup_epochs + 1:
            initialize_centroids(model, score_loader, device)

        lambda_cluster = scheduled_weight(args.lambda_cluster, epoch, args.warmup_epochs)
        lambda_contrast = scheduled_weight(args.lambda_contrast, epoch, args.warmup_epochs)
        model.train()
        totals = MetricTracker(["loss", "rec", "cluster", "contrast"])
        progress = tqdm(loader, desc=f"epoch {epoch}/{args.epochs}", leave=False)
        for batch in progress:
            optimizer.zero_grad(set_to_none=True)
            x = augmenter(batch["x"].to(device))
            with torch.amp.autocast("cuda", enabled=args.amp and device.type == "cuda"):
                outputs = model(x)
                loss, parts = total_loss(
                    outputs,
                    lambda_cluster=lambda_cluster,
                    lambda_contrast=lambda_contrast,
                    use_clustering=config.use_clustering,
                    use_contrastive=config.use_contrastive,
                )
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()
            totals.update(parts, n=int(batch["x"].shape[0]))
            progress.set_postfix(loss=totals.meters["loss"].avg, rec=totals.meters["rec"].avg)
        scheduler.step()

        row = {
            "epoch": epoch,
            "lr": scheduler.get_last_lr()[0],
            "lambda_cluster": lambda_cluster,
            "lambda_contrast": lambda_contrast,
            **totals.as_dict(),
        }
        if val_dataset is not None and epoch % max(1, args.eval_every) == 0:
            frame_scores, frame_labels, _ = score_dataset(
                model,
                val_dataset,
                batch_size=args.batch_size,
                device=device,
                num_workers=args.num_workers,
                cluster_weight=args.cluster_weight,
            )
            val_metrics = compute_metrics(frame_scores, frame_labels)
            row.update({f"val_{key}": value for key, value in val_metrics.items()})
        append_jsonl(log_path, row)

        checkpoint = make_checkpoint(model, optimizer, scheduler, scaler, config, args, epoch, best_metric)
        torch.save(checkpoint, out_dir / "checkpoint_last.pt")
        if args.save_every > 0 and epoch % args.save_every == 0:
            torch.save(checkpoint, out_dir / f"checkpoint_epoch_{epoch:04d}.pt")

        if val_dataset is not None and row.get("val_frame_auc") is not None:
            is_best = float(row["val_frame_auc"]) > best_metric
            metric_value = float(row["val_frame_auc"])
        else:
            loss_best = best_metric if np.isfinite(best_metric) else float("inf")
            is_best = float(row["loss"]) < loss_best
            metric_value = float(row["loss"])
        if is_best:
            best_metric = metric_value
            checkpoint["best_metric"] = best_metric
            torch.save(checkpoint, out_dir / "checkpoint_best.pt")

    stats = compute_train_score_stats(model, score_loader, device, cluster_weight=args.cluster_weight)
    checkpoint = make_checkpoint(model, optimizer, scheduler, scaler, config, args, args.epochs, best_metric, stats)
    torch.save(checkpoint, out_dir / "checkpoint_last.pt")
    if not (out_dir / "checkpoint_best.pt").exists():
        torch.save(checkpoint, out_dir / "checkpoint_best.pt")
    write_json(out_dir / "score_stats.json", stats)

    frame_scores, labels, _ = score_dataset(model, train_dataset, args.batch_size, device, args.num_workers, args.cluster_weight)
    train_score_mean = float(np.concatenate(list(frame_scores.values())).mean())
    print(f"saved checkpoint to {out_dir / 'checkpoint_last.pt'}")
    print(f"train windows={len(train_dataset)} records={len(train_dataset.records)} mean_frame_score={train_score_mean:.6f}")


if __name__ == "__main__":
    main()
