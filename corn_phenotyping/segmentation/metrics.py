"""
Corn Plant Phenotyping - Component 3A: Segmentation Losses and Metrics
Provides Soft Dice Loss, Combined BCE+Dice Loss, and evaluation metrics (Dice, IoU, Precision, Recall).
"""

from typing import Dict, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class SoftDiceLoss(nn.Module):
    """Soft Dice Loss for binary segmentation with smooth factor."""
    def __init__(self, smooth: float = 1e-6):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        probs_flat = probs.view(-1)
        targets_flat = targets.view(-1)

        intersection = (probs_flat * targets_flat).sum()
        cardinality = probs_flat.sum() + targets_flat.sum()

        dice = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        return 1.0 - dice


class CombinedBCEDiceLoss(nn.Module):
    """Weighted sum of Binary Cross Entropy and Soft Dice Loss."""
    def __init__(self, bce_weight: float = 0.5, dice_weight: float = 0.5, smooth: float = 1e-6):
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = SoftDiceLoss(smooth=smooth)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce_loss = self.bce(logits, targets)
        dice_loss = self.dice(logits, targets)
        return self.bce_weight * bce_loss + self.dice_weight * dice_loss


def compute_binary_metrics(
    pred_probs: torch.Tensor,
    targets: torch.Tensor,
    threshold: float = 0.5,
    eps: float = 1e-6
) -> Dict[str, float]:
    """
    Computes Dice, IoU, Precision, Recall, and foreground/background proportions.
    Expects pred_probs and targets of identical shape (e.g. [B, 1, H, W] or [1, H, W]).
    """
    preds_binary = (pred_probs >= threshold).float()
    targets_binary = (targets >= 0.5).float()

    preds_flat = preds_binary.view(-1)
    targets_flat = targets_binary.view(-1)

    true_positive = (preds_flat * targets_flat).sum().item()
    false_positive = (preds_flat * (1.0 - targets_flat)).sum().item()
    false_negative = ((1.0 - preds_flat) * targets_flat).sum().item()
    true_negative = ((1.0 - preds_flat) * (1.0 - targets_flat)).sum().item()

    total_pixels = len(targets_flat)
    foreground_proportion = targets_flat.sum().item() / max(1, total_pixels)
    background_proportion = 1.0 - foreground_proportion

    # Precision & Recall
    precision = (true_positive + eps) / (true_positive + false_positive + eps)
    recall = (true_positive + eps) / (true_positive + false_negative + eps)

    # Dice & IoU
    dice = (2.0 * true_positive + eps) / (2.0 * true_positive + false_positive + false_negative + eps)
    iou = (true_positive + eps) / (true_positive + false_positive + false_negative + eps)

    return {
        "dice": float(dice),
        "iou": float(iou),
        "precision": float(precision),
        "recall": float(recall),
        "foreground_proportion": float(foreground_proportion),
        "background_proportion": float(background_proportion),
        "true_positive": int(true_positive),
        "false_positive": int(false_positive),
        "false_negative": int(false_negative),
        "true_negative": int(true_negative)
    }


if __name__ == "__main__":
    logits = torch.randn(4, 1, 256, 256)
    targets = torch.randint(0, 2, (4, 1, 256, 256)).float()
    loss_fn = CombinedBCEDiceLoss()
    loss = loss_fn(logits, targets)
    probs = torch.sigmoid(logits)
    metrics = compute_binary_metrics(probs, targets)
    print("Loss:", loss.item())
    print("Metrics:", {k: round(v, 4) for k, v in metrics.items() if isinstance(v, float)})
