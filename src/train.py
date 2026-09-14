"""Main distributed training entrypoint.

Single GPU (debug):
    python -m src.train --config configs/config.yaml

8x A100, single DGX node:
    torchrun --standalone --nproc_per_node=8 -m src.train --config configs/config.yaml
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

from src.data.dataset import build_datasets
from src.data.sampler import DynamicClassBalancedSampler
from src.data.transforms import get_eval_transforms, get_train_transforms
from src.engine import evaluate, train_one_epoch
from src.losses.focal_loss import FocalLoss, compute_alpha_from_frequencies
from src.models.resnet_cbam import build_model
from src.utils import (
    EarlyStopping,
    cleanup_distributed,
    get_world_size,
    is_main_process,
    save_checkpoint,
    set_seed,
    setup_distributed,
    setup_logging,
)

try:
    import wandb
except ImportError:  # wandb is optional for local debugging
    wandb = None


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    return parser.parse_args()


def load_config(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def build_dataloaders(cfg: dict, rank: int, world_size: int, seed: int):
    data_cfg = cfg["data"]

    train_ds, val_ds, test_ds = build_datasets(
        raw_pickle_path=data_cfg["raw_pickle_path"],
        class_names=data_cfg["class_names"],
        image_size=data_cfg["image_size"],
        val_fraction=data_cfg["val_fraction"],
        test_fraction=data_cfg["test_fraction"],
        seed=data_cfg["seed"],
        train_transform=get_train_transforms(),
        eval_transform=get_eval_transforms(),
    )

    sampler_cfg = cfg["sampler"]
    num_classes = cfg["model"]["num_classes"]

    if sampler_cfg["strategy"] == "dynamic_balanced":
        train_sampler = DynamicClassBalancedSampler(
            labels=train_ds.get_labels(),
            num_classes=num_classes,
            num_replicas=world_size,
            rank=rank,
            seed=seed,
            min_class_weight=sampler_cfg["min_class_weight"],
            max_class_weight=sampler_cfg["max_class_weight"],
            recall_ema_momentum=sampler_cfg["recall_ema_momentum"],
        )
    else:
        train_sampler = DistributedSampler(
            train_ds, num_replicas=world_size, rank=rank, shuffle=True, seed=seed
        )

    val_sampler = DistributedSampler(val_ds, num_replicas=world_size, rank=rank, shuffle=False)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg["train"]["batch_size"],
        sampler=train_sampler,
        num_workers=data_cfg["num_workers"],
        pin_memory=True,
        drop_last=True,
        persistent_workers=data_cfg["num_workers"] > 0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg["train"]["batch_size"],
        sampler=val_sampler,
        num_workers=data_cfg["num_workers"],
        pin_memory=True,
        persistent_workers=data_cfg["num_workers"] > 0,
    )

    return train_ds, val_ds, test_ds, train_sampler, train_loader, val_loader


def build_criterion(cfg: dict, train_labels: np.ndarray, device: torch.device) -> nn.Module:
    loss_cfg = cfg["loss"]
    num_classes = cfg["model"]["num_classes"]

    if loss_cfg["type"] == "focal":
        class_counts = torch.tensor(
            np.bincount(train_labels, minlength=num_classes), dtype=torch.float32
        )
        alpha = compute_alpha_from_frequencies(class_counts, mode=loss_cfg["alpha_mode"]).to(device)
        return FocalLoss(alpha=alpha, gamma=loss_cfg["gamma"], label_smoothing=loss_cfg["label_smoothing"])

    return nn.CrossEntropyLoss(label_smoothing=loss_cfg["label_smoothing"])


def build_optimizer_and_scheduler(model: nn.Module, cfg: dict):
    train_cfg = cfg["train"]
    if train_cfg["optimizer"] == "adamw":
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=train_cfg["lr"], weight_decay=train_cfg["weight_decay"]
        )
    else:
        optimizer = torch.optim.SGD(
            model.parameters(), lr=train_cfg["lr"], momentum=0.9, weight_decay=train_cfg["weight_decay"]
        )

    warmup_epochs = train_cfg["warmup_epochs"]
    total_epochs = train_cfg["epochs"]

    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return (epoch + 1) / max(warmup_epochs, 1)
        progress = (epoch - warmup_epochs) / max(total_epochs - warmup_epochs, 1)
        return 0.5 * (1 + np.cos(np.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    return optimizer, scheduler


def main():
    args = parse_args()
    cfg = load_config(args.config)

    rank, local_rank, world_size = setup_distributed()
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    set_seed(cfg["data"]["seed"], rank=rank)
    logger = setup_logging(rank)

    logger.info(f"World size: {world_size} | rank: {rank} | local_rank: {local_rank} | device: {device}")

    use_wandb = cfg["wandb"]["enabled"] and is_main_process() and wandb is not None
    if use_wandb:
        wandb.init(
            project=cfg["wandb"]["project"],
            entity=cfg["wandb"]["entity"],
            name=cfg["wandb"]["run_name"],
            tags=cfg["wandb"]["tags"],
            config=cfg,
        )

    train_ds, val_ds, test_ds, train_sampler, train_loader, val_loader = build_dataloaders(
        cfg, rank, world_size, cfg["data"]["seed"]
    )
    logger.info(f"Train/Val/Test sizes: {len(train_ds)} / {len(val_ds)} / {len(test_ds)}")

    model_cfg = cfg["model"]
    model = build_model(
        arch=model_cfg["arch"],
        in_channels=model_cfg["in_channels"],
        num_classes=model_cfg["num_classes"],
        cbam_reduction_ratio=model_cfg["cbam_reduction_ratio"],
        dropout=model_cfg["dropout"],
    ).to(device)

    if world_size > 1:
        model = nn.SyncBatchNorm.convert_sync_batchnorm(model)
        model = DDP(model, device_ids=[local_rank], output_device=local_rank)

    criterion = build_criterion(cfg, train_ds.get_labels(), device)
    optimizer, scheduler = build_optimizer_and_scheduler(model, cfg)
    scaler = torch.cuda.amp.GradScaler(enabled=cfg["train"]["amp"])

    train_cfg = cfg["train"]
    start_epoch = 0
    best_metric = -1.0

    if train_cfg["resume_from"]:
        ckpt = torch.load(train_cfg["resume_from"], map_location=device)
        (model.module if world_size > 1 else model).load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = ckpt["epoch"] + 1
        best_metric = ckpt.get("best_metric", -1.0)
        logger.info(f"Resumed from {train_cfg['resume_from']} at epoch {start_epoch}")

    early_stopper = EarlyStopping(patience=train_cfg["early_stopping_patience"], mode="max")

    for epoch in range(start_epoch, train_cfg["epochs"]):
        if hasattr(train_sampler, "set_epoch"):
            train_sampler.set_epoch(epoch)

        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
            scaler,
            epoch,
            grad_clip_norm=train_cfg["grad_clip_norm"],
            log_interval=train_cfg["log_interval"],
            logger=logger,
            use_amp=train_cfg["amp"],
        )

        val_loss, macro_f1, per_class_recall, _, _ = evaluate(
            model, val_loader, criterion, device, model_cfg["num_classes"], use_amp=train_cfg["amp"]
        )

        scheduler.step()

        # Feed validation recall back into the dynamic sampler so next
        # epoch's batches oversample the classes the model is weakest on.
        if isinstance(train_sampler, DynamicClassBalancedSampler):
            train_sampler.update_class_recall(per_class_recall)

        if is_main_process():
            logger.info(
                f"epoch {epoch} | train_loss {train_loss:.4f} | val_loss {val_loss:.4f} "
                f"| macro_f1 {macro_f1:.4f} | lr {scheduler.get_last_lr()[0]:.2e}"
            )
            if use_wandb:
                log_dict = {
                    "epoch": epoch,
                    "train/loss": train_loss,
                    "val/loss": val_loss,
                    "val/macro_f1": macro_f1,
                    "lr": scheduler.get_last_lr()[0],
                }
                for i, r in enumerate(per_class_recall):
                    class_name = cfg["data"]["class_names"][i]
                    log_dict[f"val/recall_{class_name}"] = r
                wandb.log(log_dict)

            is_best = macro_f1 > best_metric
            best_metric = max(macro_f1, best_metric)

            state = {
                "epoch": epoch,
                "model_state_dict": (model.module if world_size > 1 else model).state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "best_metric": best_metric,
                "config": cfg,
            }
            save_checkpoint(state, train_cfg["checkpoint_dir"], filename="last.pt", is_best=is_best)

        should_stop = torch.tensor(
            int(early_stopper.step(macro_f1)) if is_main_process() else 0, device=device
        )
        if world_size > 1:
            torch.distributed.broadcast(should_stop, src=0)
        if should_stop.item():
            logger.info(f"Early stopping triggered at epoch {epoch}")
            break

    if use_wandb:
        wandb.finish()

    cleanup_distributed()


if __name__ == "__main__":
    main()
