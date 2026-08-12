"""Augmentations for wafer die-map tensors.

Wafer maps are not natural images: standard photometric augmentations
(color jitter, blur, etc.) don't apply, and continuous-angle rotation would
introduce interpolation artifacts into what is fundamentally a discrete die
grid. Instead we restrict to augmentations that respect wafer symmetry:
90-degree rotations and flips, plus light Gaussian noise / random die dropout
to simulate sensor noise and improve robustness.
"""
import random

import torch


class RandomRotate90:
    """Randomly rotate by 0/90/180/270 degrees (wafer maps are rotationally
    arbitrary with respect to the tool's coordinate frame)."""

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        k = random.randint(0, 3)
        if k > 0:
            x = torch.rot90(x, k=k, dims=(-2, -1))
        return x


class RandomFlip:
    def __init__(self, p: float = 0.5):
        self.p = p

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if random.random() < self.p:
            x = torch.flip(x, dims=(-1,))
        if random.random() < self.p:
            x = torch.flip(x, dims=(-2,))
        return x


class RandomDieDropout:
    """Randomly zero out a small fraction of die positions, simulating
    sensor/measurement noise and encouraging robustness to missing dies."""

    def __init__(self, p: float = 0.05, max_fraction: float = 0.02):
        self.p = p
        self.max_fraction = max_fraction

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if random.random() > self.p:
            return x
        mask = torch.rand_like(x) > self.max_fraction
        return x * mask


class Compose:
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, x):
        for t in self.transforms:
            x = t(x)
        return x


def get_train_transforms() -> Compose:
    return Compose(
        [
            RandomRotate90(),
            RandomFlip(p=0.5),
            RandomDieDropout(p=0.1, max_fraction=0.02),
        ]
    )


def get_eval_transforms() -> None:
    # No augmentation at eval/test time.
    return None
