"""Standalone evaluation of a trained checkpoint on the held-out test split.

    python -m src.evaluate --config configs/config.yaml --checkpoint checkpoints/best.pt
"""
from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader

from src.data.dataset import build_datasets
from src.data.transforms import get_eval_transforms
from src.engine import evaluate as run_eval
from src.losses.focal_loss import FocalLoss, compute_alpha_from_frequencies
from src.models.resnet_cbam import build_model


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument("--output_dir", type=str, default="assets")
    return parser.parse_args()


def main():
    args = parse_args()
    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_cfg = cfg["data"]
    model_cfg = cfg["model"]

    train_ds, val_ds, test_ds = build_datasets(
        raw_pickle_path=data_cfg["raw_pickle_path"],
        class_names=data_cfg["class_names"],
        image_size=data_cfg["image_size"],
        val_fraction=data_cfg["val_fraction"],
        test_fraction=data_cfg["test_fraction"],
        seed=data_cfg["seed"],
        train_transform=None,
        eval_transform=get_eval_transforms(),
    )
    eval_ds = test_ds if args.split == "test" else val_ds
    loader = DataLoader(eval_ds, batch_size=cfg["train"]["batch_size"], shuffle=False, num_workers=data_cfg["num_workers"])

    model = build_model(
        arch=model_cfg["arch"],
        in_channels=model_cfg["in_channels"],
        num_classes=model_cfg["num_classes"],
        cbam_reduction_ratio=model_cfg["cbam_reduction_ratio"],
        dropout=model_cfg["dropout"],
    ).to(device)

    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])

    loss_cfg = cfg["loss"]
    if loss_cfg["type"] == "focal":
        import numpy as np

        class_counts = torch.tensor(
            np.bincount(train_ds.get_labels(), minlength=model_cfg["num_classes"]), dtype=torch.float32
        )
        alpha = compute_alpha_from_frequencies(class_counts, mode=loss_cfg["alpha_mode"]).to(device)
        criterion = FocalLoss(alpha=alpha, gamma=loss_cfg["gamma"])
    else:
        criterion = nn.CrossEntropyLoss()

    avg_loss, macro_f1, per_class_recall, preds, labels = run_eval(
        model, loader, criterion, device, model_cfg["num_classes"], use_amp=False
    )

    class_names = data_cfg["class_names"]
    print(f"\n{args.split} loss: {avg_loss:.4f} | macro F1: {macro_f1:.4f}\n")
    print(classification_report(labels, preds, target_names=class_names, zero_division=0))

    cm = confusion_matrix(labels, preds, labels=list(range(len(class_names))))
    plt.figure(figsize=(9, 7))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(f"Confusion Matrix ({args.split})")
    plt.tight_layout()

    from pathlib import Path

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    out_path = Path(args.output_dir) / "confusion_matrix.png"
    plt.savefig(out_path, dpi=200)
    print(f"Saved confusion matrix to {out_path}")


if __name__ == "__main__":
    main()
