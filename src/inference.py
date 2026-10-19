"""Run inference on a single wafer map (.npy file containing a 2D die-value
array with values in {0, 1, 2}).

    python -m src.inference --config configs/config.yaml \
        --checkpoint checkpoints/best.pt --wafer_map path/to/wafer.npy
"""
from __future__ import annotations

import argparse

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from src.data.dataset import _resize_wafer_map
from src.models.resnet_cbam import build_model


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--wafer_map", type=str, required=True, help="Path to a .npy wafer map")
    return parser.parse_args()


def load_model(cfg: dict, checkpoint_path: str, device: torch.device):
    model_cfg = cfg["model"]
    model = build_model(
        arch=model_cfg["arch"],
        in_channels=model_cfg["in_channels"],
        num_classes=model_cfg["num_classes"],
        cbam_reduction_ratio=model_cfg["cbam_reduction_ratio"],
        dropout=model_cfg["dropout"],
    ).to(device)
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


@torch.no_grad()
def predict(model, wafer_map: np.ndarray, image_size: int, device: torch.device):
    resized = _resize_wafer_map(wafer_map, image_size) / 2.0
    tensor = torch.from_numpy(resized).float().unsqueeze(0).unsqueeze(0).to(device)  # (1, 1, H, W)
    logits = model(tensor)
    probs = F.softmax(logits, dim=1).squeeze(0).cpu().numpy()
    pred_idx = int(probs.argmax())
    return pred_idx, probs


def main():
    args = parse_args()
    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(cfg, args.checkpoint, device)

    wafer_map = np.load(args.wafer_map)
    pred_idx, probs = predict(model, wafer_map, cfg["data"]["image_size"], device)

    class_names = cfg["data"]["class_names"]
    print(f"Predicted class: {class_names[pred_idx]} (confidence: {probs[pred_idx]:.3f})")
    print("\nFull class probabilities:")
    for name, p in sorted(zip(class_names, probs), key=lambda x: -x[1]):
        print(f"  {name:<12s} {p:.3f}")


if __name__ == "__main__":
    main()
