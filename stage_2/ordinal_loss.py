"""
Ordinal Regression Loss Functions for Stage 2
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class OrdinalRegressionLoss(nn.Module):
    """
    Ordinal regression using cumulative link model
    Predicts P(Y <= k) for each threshold k
    """

    def __init__(self, num_classes=21):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, logits, targets):
        """
        Args:
            logits: [batch, num_classes-1] cumulative logits
            targets: [batch] class indices (0 to num_classes-1)
        """
        batch_size = logits.size(0)

        # Create cumulative labels
        # For target k: labels are [1,1,...,1,0,0,...,0] with k ones
        cumulative_labels = torch.zeros(batch_size, self.num_classes - 1, device=logits.device)
        for i in range(batch_size):
            target_idx = targets[i].long()
            if target_idx > 0:
                cumulative_labels[i, :target_idx] = 1

        # Binary cross entropy for each threshold
        loss = F.binary_cross_entropy_with_logits(logits, cumulative_labels, reduction='mean')

        return loss


class FocalLoss(nn.Module):
    """
    Focal Loss for addressing class imbalance
    """

    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits, targets):
        """
        Args:
            logits: [batch, num_classes]
            targets: [batch] class indices
        """
        ce_loss = F.cross_entropy(logits, targets.long(), reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = (1 - pt) ** self.gamma * ce_loss

        if self.alpha is not None:
            alpha_t = self.alpha[targets.long()]
            focal_loss = alpha_t * focal_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class RankConsistencyLoss(nn.Module):
    """
    Enforce rank consistency in predictions
    """

    def __init__(self, margin=0.5):
        super().__init__()
        self.margin = margin

    def forward(self, predictions, targets):
        """
        Args:
            predictions: [batch] predicted scores
            targets: [batch] target scores
        """
        batch_size = predictions.size(0)

        # Create pairs
        pred_diff = predictions.unsqueeze(1) - predictions.unsqueeze(0)  # [batch, batch]
        target_diff = targets.unsqueeze(1) - targets.unsqueeze(0)  # [batch, batch]

        # Mask: only consider pairs where targets are different
        mask = (target_diff.abs() > 0.1).float()

        # Rank violation: pred and target have different signs
        violations = torch.relu(self.margin - pred_diff * target_diff.sign())

        # Average over valid pairs
        loss = (violations * mask).sum() / (mask.sum() + 1e-8)

        return loss


class CombinedOrdinalLoss(nn.Module):
    """
    Combined loss for Stage 2
    """

    def __init__(self,
                 num_classes=21,
                 alpha=None,
                 focal_gamma=2.0,
                 ordinal_weight=0.5,
                 focal_weight=0.4,
                 rank_weight=0.1):
        super().__init__()

        self.ordinal_loss = OrdinalRegressionLoss(num_classes)
        self.focal_loss = FocalLoss(alpha, focal_gamma)
        self.rank_loss = RankConsistencyLoss()

        self.ordinal_weight = ordinal_weight
        self.focal_weight = focal_weight
        self.rank_weight = rank_weight

    def forward(self, ordinal_logits, class_logits, predictions, targets):
        """
        Args:
            ordinal_logits: [batch, num_classes-1] for ordinal regression
            class_logits: [batch, num_classes] for classification
            predictions: [batch] predicted scores
            targets: [batch] target scores
        """
        # Convert continuous targets to class indices
        target_indices = (targets * 2).long().clamp(0, 20)

        # Ordinal loss
        ord_loss = self.ordinal_loss(ordinal_logits, target_indices)

        # Focal loss
        foc_loss = self.focal_loss(class_logits, target_indices)

        # Rank consistency loss
        rank_loss = self.rank_loss(predictions, targets)

        # Combined
        total_loss = (self.ordinal_weight * ord_loss +
                     self.focal_weight * foc_loss +
                     self.rank_weight * rank_loss)

        return total_loss, {
            'ordinal_loss': ord_loss.item(),
            'focal_loss': foc_loss.item(),
            'rank_loss': rank_loss.item()
        }


if __name__ == "__main__":
    print("=== Testing Ordinal Losses ===\n")

    batch_size = 32
    num_classes = 21

    # Fake data
    ordinal_logits = torch.randn(batch_size, num_classes - 1)
    class_logits = torch.randn(batch_size, num_classes)
    predictions = torch.rand(batch_size) * 10
    targets = torch.rand(batch_size) * 10

    # Test ordinal loss
    print("1. Ordinal Regression Loss:")
    ord_loss_fn = OrdinalRegressionLoss(num_classes)
    target_indices = (targets * 2).long().clamp(0, 20)
    ord_loss = ord_loss_fn(ordinal_logits, target_indices)
    print(f"   Loss: {ord_loss.item():.4f}\n")

    # Test focal loss
    print("2. Focal Loss:")
    focal_loss_fn = FocalLoss(gamma=2.0)
    focal_loss = focal_loss_fn(class_logits, target_indices)
    print(f"   Loss: {focal_loss.item():.4f}\n")

    # Test rank loss
    print("3. Rank Consistency Loss:")
    rank_loss_fn = RankConsistencyLoss(margin=0.5)
    rank_loss = rank_loss_fn(predictions, targets)
    print(f"   Loss: {rank_loss.item():.4f}\n")

    # Test combined
    print("4. Combined Ordinal Loss:")
    combined_loss_fn = CombinedOrdinalLoss(num_classes)
    total_loss, metrics = combined_loss_fn(ordinal_logits, class_logits, predictions, targets)
    print(f"   Total Loss: {total_loss.item():.4f}")
    print(f"   Metrics: {metrics}\n")

    print("✅ All ordinal losses tested successfully!")
