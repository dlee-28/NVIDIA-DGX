"""Dynamic class-balanced batch sampling for DDP training.

Standard `WeightedRandomSampler` fixes sampling probabilities up front from
static inverse class frequency. That helps with a fixed ~83% imbalance, but
doesn't adapt to which classes the model is *currently* struggling with as
training progresses. `DynamicClassBalancedSampler` starts from inverse-
frequency weights and, after every epoch, folds in an exponential moving
average of per-class validation recall: classes with low recall get
oversampled more aggressively in the next epoch. It remains a proper
`DistributedSampler`-style shard so each rank sees a disjoint, load-balanced
partition of indices under DDP.
"""
from __future__ import annotations

import math
from typing import List, Optional

import numpy as np
import torch
from torch.utils.data import Sampler


class DynamicClassBalancedSampler(Sampler[int]):
    def __init__(
        self,
        labels: np.ndarray,
        num_classes: int,
        num_replicas: int = 1,
        rank: int = 0,
        seed: int = 42,
        min_class_weight: float = 1.0,
        max_class_weight: float = 20.0,
        recall_ema_momentum: float = 0.6,
        shuffle: bool = True,
    ):
        self.labels = np.asarray(labels)
        self.num_classes = num_classes
        self.num_replicas = num_replicas
        self.rank = rank
        self.seed = seed
        self.min_class_weight = min_class_weight
        self.max_class_weight = max_class_weight
        self.recall_ema_momentum = recall_ema_momentum
        self.shuffle = shuffle

        self.epoch = 0
        self.num_samples_total = len(self.labels)
        self.num_samples_per_replica = int(math.ceil(self.num_samples_total / self.num_replicas))
        self.total_size = self.num_samples_per_replica * self.num_replicas

        class_counts = np.bincount(self.labels, minlength=num_classes).astype(np.float64)
        class_counts = np.clip(class_counts, 1.0, None)
        self.class_freq_inv = class_counts.sum() / (num_classes * class_counts)

        # Smoothed per-class recall; starts at 0 (=> treat all classes as
        # equally hard until the first validation pass reports real recall).
        self.recall_ema = np.zeros(num_classes, dtype=np.float64)
        self._recall_initialized = False

        self.class_weights = self._normalize(self.class_freq_inv.copy())
        self.sample_weights = self._compute_sample_weights()

    # ------------------------------------------------------------------ #
    def _normalize(self, weights: np.ndarray) -> np.ndarray:
        weights = np.clip(weights, self.min_class_weight, self.max_class_weight)
        return weights / weights.mean()

    def _compute_sample_weights(self) -> np.ndarray:
        return self.class_weights[self.labels]

    # ------------------------------------------------------------------ #
    def update_class_recall(self, per_class_recall: List[float]) -> None:
        """Called by the training loop after each validation pass with the
        latest per-class recall (values in [0, 1]) to re-weight sampling for
        the next epoch. Low-recall classes get oversampled harder."""
        recall = np.asarray(per_class_recall, dtype=np.float64)
        recall = np.clip(recall, 1e-3, 1.0)

        if not self._recall_initialized:
            self.recall_ema = recall.copy()
            self._recall_initialized = True
        else:
            m = self.recall_ema_momentum
            self.recall_ema = m * self.recall_ema + (1 - m) * recall

        # difficulty_c is high when recall is low -> oversample harder.
        difficulty = 1.0 / self.recall_ema
        dynamic_component = self._normalize(difficulty)

        # Blend static inverse-frequency weighting with dynamic recall-based
        # weighting so we never fully forget the underlying class imbalance.
        combined = 0.5 * self.class_freq_inv + 0.5 * dynamic_component
        self.class_weights = self._normalize(combined)
        self.sample_weights = self._compute_sample_weights()

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    # ------------------------------------------------------------------ #
    def __iter__(self):
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch)

        weights = torch.as_tensor(self.sample_weights, dtype=torch.double)
        # Sample with replacement across the *full* dataset, then shard by
        # rank, so every rank still sees a class-balanced stream under DDP.
        indices = torch.multinomial(
            weights, num_samples=self.total_size, replacement=True, generator=g
        ).tolist()

        # Shard for this rank.
        indices = indices[self.rank : self.total_size : self.num_replicas]
        assert len(indices) == self.num_samples_per_replica
        return iter(indices)

    def __len__(self) -> int:
        return self.num_samples_per_replica
