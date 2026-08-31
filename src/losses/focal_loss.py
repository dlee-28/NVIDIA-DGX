"""Multi-class Focal Loss.

Lin et al., "Focal Loss for Dense Object Detection", ICCV 2017.

Down-weights well-classified (typically majority-class) examples via the
`(1 - p_t) ** gamma` modulating factor, so the model keeps learning from hard,
minority-class wafer defect patterns instead of being dominated by the
~83% majority "none"/normal class.
"""
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    def __init__(
        self,
        alpha: Optional[torch.Tensor] = None,
        gamma: float = 2.0,
        label_smoothing: float = 0.0,
        reduction: str = "mean",
    ):
        """
        Args:
            alpha: per-class weight tensor of shape (num_classes,). Typically
                set to inverse class frequency, normalized. If None, all
                classes are weighted equally (pure focal re-weighting only).
            gamma: focusing parameter; higher gamma -> more focus on hard examples.
            label_smoothing: standard label smoothing applied to the target
                distribution before computing the focal term.
            reduction: 'mean' | 'sum' | 'none'
        """
        super().__init__()
        self.gamma = gamma
        self.label_smoothing = label_smoothing
        self.reduction = reduction
        if alpha is not None:
            self.register_buffer("alpha", alpha)
        else:
            self.alpha = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        logits: (B, C) raw model outputs
        targets: (B,) class indices in [0, C)
        """
        # F.nll_loss doesn't support label_smoothing, so use F.cross_entropy
        # (which accepts raw logits directly) for the base per-sample loss.
        ce_loss = F.cross_entropy(
            logits,
            targets,
            weight=self.alpha,
            reduction="none",
            label_smoothing=self.label_smoothing,
        )

        log_probs = F.log_softmax(logits, dim=-1)
        probs = log_probs.exp()
        p_t = probs.gather(1, targets.unsqueeze(1)).squeeze(1).clamp(min=1e-6, max=1.0)
        focal_term = (1.0 - p_t) ** self.gamma

        loss = focal_term * ce_loss

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


def compute_alpha_from_frequencies(
    class_counts: torch.Tensor, mode: str = "inverse_freq", normalize: bool = True
) -> torch.Tensor:
    """Compute per-class alpha weights for FocalLoss from raw class counts.

    mode:
        'inverse_freq' -> alpha_c = 1 / count_c
        'uniform'      -> alpha_c = 1 for all classes
    """
    class_counts = class_counts.float().clamp(min=1.0)
    if mode == "uniform":
        alpha = torch.ones_like(class_counts)
    elif mode == "inverse_freq":
        alpha = 1.0 / class_counts
    else:
        raise ValueError(f"Unknown alpha_mode '{mode}'")

    if normalize:
        alpha = alpha / alpha.sum() * len(alpha)
    return alpha
