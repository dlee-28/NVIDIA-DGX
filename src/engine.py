"""Train / evaluate loops shared by src/train.py and src/evaluate.py."""
from __future__ import annotations

from typing import List, Tuple

import numpy as np
import torch
import torch.distributed as dist
from sklearn.metrics import f1_score, recall_score
from tqdm import tqdm

from src.utils import AverageMeter, is_main_process, reduce_tensor


def train_one_epoch(
    model: torch.nn.Module,
    loader,
    optimizer,
    criterion,
    device: torch.device,
    scaler: torch.cuda.amp.GradScaler,
    epoch: int,
    grad_clip_norm: float = 5.0,
    log_interval: int = 50,
    logger=None,
    use_amp: bool = True,
) -> float:
    model.train()
    loss_meter = AverageMeter()

    iterator = tqdm(loader, disable=not is_main_process(), desc=f"train epoch {epoch}")
    for step, (images, labels) in enumerate(iterator):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(device_type="cuda", enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, labels)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
        scaler.step(optimizer)
        scaler.update()

        loss_meter.update(loss.item(), n=images.size(0))

        if is_main_process() and step % log_interval == 0:
            iterator.set_postfix(loss=loss_meter.avg)

    avg_loss = reduce_tensor(torch.tensor(loss_meter.avg, device=device)).item()
    return avg_loss


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    loader,
    criterion,
    device: torch.device,
    num_classes: int,
    use_amp: bool = True,
) -> Tuple[float, float, List[float], np.ndarray, np.ndarray]:
    """Returns (avg_loss, macro_f1, per_class_recall, all_preds, all_labels).

    Aggregates predictions/labels across all DDP ranks before computing
    metrics, so macro F1 / per-class recall reflect the full validation set
    regardless of how many GPUs are used.
    """
    model.eval()
    loss_meter = AverageMeter()

    all_preds, all_labels = [], []

    for images, labels in tqdm(loader, disable=not is_main_process(), desc="eval"):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.autocast(device_type="cuda", enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, labels)

        loss_meter.update(loss.item(), n=images.size(0))
        preds = logits.argmax(dim=1)
        all_preds.append(preds)
        all_labels.append(labels)

    all_preds = torch.cat(all_preds)
    all_labels = torch.cat(all_labels)

    if dist.is_available() and dist.is_initialized():
        world_size = dist.get_world_size()
        gathered_preds = [torch.zeros_like(all_preds) for _ in range(world_size)]
        gathered_labels = [torch.zeros_like(all_labels) for _ in range(world_size)]
        dist.all_gather(gathered_preds, all_preds)
        dist.all_gather(gathered_labels, all_labels)
        all_preds = torch.cat(gathered_preds)
        all_labels = torch.cat(gathered_labels)

    preds_np = all_preds.cpu().numpy()
    labels_np = all_labels.cpu().numpy()

    macro_f1 = f1_score(labels_np, preds_np, average="macro", labels=list(range(num_classes)), zero_division=0)
    per_class_recall = recall_score(
        labels_np, preds_np, average=None, labels=list(range(num_classes)), zero_division=0
    ).tolist()

    avg_loss = reduce_tensor(torch.tensor(loss_meter.avg, device=device)).item()

    return avg_loss, macro_f1, per_class_recall, preds_np, labels_np
