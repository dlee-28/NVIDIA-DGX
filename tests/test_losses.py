import numpy as np
import torch

from src.data.sampler import DynamicClassBalancedSampler
from src.losses.focal_loss import FocalLoss, compute_alpha_from_frequencies


def test_focal_loss_forward_scalar():
    criterion = FocalLoss(gamma=2.0)
    logits = torch.randn(8, 9)
    targets = torch.randint(0, 9, (8,))
    loss = criterion(logits, targets)
    assert loss.dim() == 0
    assert loss.item() >= 0


def test_focal_loss_matches_ce_when_gamma_zero_and_uniform_alpha():
    # With gamma=0 and no alpha, focal loss reduces to standard cross entropy.
    criterion_focal = FocalLoss(gamma=0.0)
    criterion_ce = torch.nn.CrossEntropyLoss()

    logits = torch.randn(16, 9)
    targets = torch.randint(0, 9, (16,))

    loss_focal = criterion_focal(logits, targets)
    loss_ce = criterion_ce(logits, targets)

    assert torch.allclose(loss_focal, loss_ce, atol=1e-5)


def test_compute_alpha_inverse_freq():
    counts = torch.tensor([1000.0, 10.0, 10.0])
    alpha = compute_alpha_from_frequencies(counts, mode="inverse_freq")
    # Rare classes should get a larger weight than the majority class.
    assert alpha[1] > alpha[0]
    assert alpha[2] > alpha[0]


def test_compute_alpha_uniform():
    counts = torch.tensor([1000.0, 10.0, 10.0])
    alpha = compute_alpha_from_frequencies(counts, mode="uniform")
    assert torch.allclose(alpha, torch.ones(3))


def test_dynamic_sampler_length_and_shard():
    labels = np.array([0] * 800 + [1] * 100 + [2] * 100)
    sampler = DynamicClassBalancedSampler(
        labels=labels, num_classes=3, num_replicas=2, rank=0, seed=0
    )
    indices = list(iter(sampler))
    assert len(indices) == len(sampler)
    assert all(0 <= i < len(labels) for i in indices)


def test_dynamic_sampler_reweights_on_low_recall():
    labels = np.array([0] * 800 + [1] * 100 + [2] * 100)
    sampler = DynamicClassBalancedSampler(labels=labels, num_classes=3, seed=0)
    weight_before = sampler.class_weights[1]

    # Class 1 performs poorly (low recall) -> its weight should increase.
    sampler.update_class_recall([0.95, 0.10, 0.90])
    weight_after = sampler.class_weights[1]

    assert weight_after > weight_before
