"""Identity loss with label smoothing and batch-hard triplet loss."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class LabelSmoothCE(nn.Module):
    def __init__(self, epsilon: float = 0.1) -> None:
        super().__init__()
        self.epsilon = epsilon

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(logits.float(), dim=1)
        n = logits.size(1)
        smooth = torch.full_like(log_probs, self.epsilon / n)
        smooth.scatter_(1, target[:, None], 1 - self.epsilon + self.epsilon / n)
        return (-smooth * log_probs).sum(1).mean()


class TripletHard(nn.Module):
    """For each anchor: its farthest same-person image vs its closest other person."""

    def __init__(self, margin: float = 0.3) -> None:
        super().__init__()
        self.margin = margin

    def forward(self, features: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        x = features.float()
        dist = torch.cdist(x, x).clamp_min(1e-12)
        same = target[:, None] == target[None, :]
        hardest_positive = (dist * same).max(1).values
        hardest_negative = dist.masked_fill(same, float("inf")).min(1).values
        return F.relu(hardest_positive - hardest_negative + self.margin).mean()
