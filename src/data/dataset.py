"""WM-811K wafer map dataset.

The public WM-811K dataset (Wu et al., 2015, MIR Lab) ships as a pickled
pandas DataFrame (commonly distributed as `LSWMD.pkl`) with, among others,
these columns:

    waferMap    : 2D numpy array of die-level values in {0, 1, 2}
                  (0 = outside wafer, 1 = normal die, 2 = defective die)
    failureType : nested array/string label, one of the 8 known defect
                  patterns, "none", or "" for unlabeled wafers.

This module parses that raw dataframe into a fixed-size, single-channel
tensor dataset ready for training.
"""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

DEFAULT_CLASS_NAMES = [
    "Center",
    "Donut",
    "Edge-Loc",
    "Edge-Ring",
    "Loc",
    "Random",
    "Scratch",
    "Near-full",
    "none",
]


def _extract_failure_type(raw) -> Optional[str]:
    """WM-811K stores failureType as a nested array/object; normalize to a
    plain string, or None if the wafer is unlabeled."""
    if raw is None:
        return None
    if isinstance(raw, str):
        return raw if raw else None
    arr = np.asarray(raw)
    if arr.size == 0:
        return None
    val = arr.reshape(-1)[0]
    val = val.item() if hasattr(val, "item") else val
    val = str(val).strip()
    return val if val else None


def load_and_prepare_dataframe(
    raw_pickle_path: str, class_names: List[str] = DEFAULT_CLASS_NAMES
) -> pd.DataFrame:
    """Load LSWMD.pkl, extract labeled wafers, and map failureType -> class index."""
    with open(raw_pickle_path, "rb") as f:
        df = pickle.load(f)

    df = df.copy()
    df["failureType"] = df["failureType"].apply(_extract_failure_type)
    df = df[df["failureType"].isin(class_names)].reset_index(drop=True)

    label_to_idx = {name: i for i, name in enumerate(class_names)}
    df["label"] = df["failureType"].map(label_to_idx)
    return df


def stratified_split(
    df: pd.DataFrame, val_fraction: float, test_fraction: float, seed: int
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_val_df, test_df = train_test_split(
        df, test_size=test_fraction, stratify=df["label"], random_state=seed
    )
    relative_val = val_fraction / (1.0 - test_fraction)
    train_df, val_df = train_test_split(
        train_val_df, test_size=relative_val, stratify=train_val_df["label"], random_state=seed
    )
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def _resize_wafer_map(wafer_map: np.ndarray, image_size: int) -> np.ndarray:
    """Resize a variable-shape die grid to a fixed square image using
    nearest-neighbor interpolation (preserves the discrete die-value
    structure rather than blending 0/1/2 categories)."""
    wafer_map = wafer_map.astype(np.float32)
    resized = cv2.resize(
        wafer_map, (image_size, image_size), interpolation=cv2.INTER_NEAREST
    )
    return resized


class WaferMapDataset(Dataset):
    """A single train/val/test split of the WM-811K dataset."""

    def __init__(
        self,
        dataframe: pd.DataFrame,
        image_size: int = 64,
        transform=None,
        normalize: bool = True,
    ):
        self.df = dataframe.reset_index(drop=True)
        self.image_size = image_size
        self.transform = transform
        self.normalize = normalize

    def __len__(self) -> int:
        return len(self.df)

    def get_labels(self) -> np.ndarray:
        """Used by the dynamic class-balanced sampler."""
        return self.df["label"].to_numpy()

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        wafer_map = _resize_wafer_map(row["waferMap"], self.image_size)

        if self.normalize:
            # die values are in {0, 1, 2} -> normalize to [0, 1]
            wafer_map = wafer_map / 2.0

        image = torch.from_numpy(wafer_map).unsqueeze(0).float()  # (1, H, W)

        if self.transform is not None:
            image = self.transform(image)

        label = int(row["label"])
        return image, label


def build_datasets(
    raw_pickle_path: str,
    class_names: List[str],
    image_size: int,
    val_fraction: float,
    test_fraction: float,
    seed: int,
    train_transform=None,
    eval_transform=None,
) -> Tuple[WaferMapDataset, WaferMapDataset, WaferMapDataset]:
    df = load_and_prepare_dataframe(raw_pickle_path, class_names)
    train_df, val_df, test_df = stratified_split(df, val_fraction, test_fraction, seed)

    train_ds = WaferMapDataset(train_df, image_size, train_transform)
    val_ds = WaferMapDataset(val_df, image_size, eval_transform)
    test_ds = WaferMapDataset(test_df, image_size, eval_transform)
    return train_ds, val_ds, test_ds
