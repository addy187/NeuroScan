import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """Multi-class Focal Loss for hard-example mining (e.g., Glioma vs. Meningioma overlap)."""
    def __init__(self, gamma: float = 2.0, weight=None, label_smoothing: float = 0.05):
        super().__init__()
        self.gamma = gamma
        self.weight = weight
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(
            logits, targets, weight=self.weight,
            reduction="none", label_smoothing=self.label_smoothing
        )
        pt = torch.exp(-ce)
        return (((1.0 - pt) ** self.gamma) * ce).mean()


def build_criterion(loss_name: str = "label_smoothed_ce", label_smoothing: float = 0.1, class_weights=None):
    if loss_name == "ce":
        return nn.CrossEntropyLoss(weight=class_weights)
    if loss_name == "label_smoothed_ce":
        return nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smoothing)
    if loss_name == "focal":
        return FocalLoss(gamma=2.0, weight=class_weights, label_smoothing=label_smoothing)
    raise ValueError(f"Unknown loss: {loss_name}")
