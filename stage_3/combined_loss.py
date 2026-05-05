"""
Stage 3: Combined Multi-Task Loss
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
sys.path.append('/home/user06/sondinh2')

from stage_2.ordinal_loss import OrdinalRegressionLoss, FocalLoss, RankConsistencyLoss
from stage_1.contrastive_loss import InfoNCELoss


class MSELoss(nn.Module):
    """
    Mean Squared Error Loss for regression
    """

    def __init__(self):
        super().__init__()

    def forward(self, predictions, targets):
        """
        Args:
            predictions: [batch] predicted scores
            targets: [batch] target scores

        Returns:
            loss: MSE loss
        """
        return F.mse_loss(predictions, targets)


class MAELoss(nn.Module):
    """
    Mean Absolute Error Loss for regression
    """

    def __init__(self):
        super().__init__()

    def forward(self, predictions, targets):
        """
        Args:
            predictions: [batch] predicted scores
            targets: [batch] target scores

        Returns:
            loss: MAE loss
        """
        return F.l1_loss(predictions, targets)


class HuberLoss(nn.Module):
    """
    Huber Loss (smooth L1) - robust to outliers
    """

    def __init__(self, delta=1.0):
        super().__init__()
        self.delta = delta

    def forward(self, predictions, targets):
        """
        Args:
            predictions: [batch] predicted scores
            targets: [batch] target scores

        Returns:
            loss: Huber loss
        """
        return F.smooth_l1_loss(predictions, targets, beta=self.delta)


class Stage3CombinedLoss(nn.Module):
    """
    Combined Multi-Task Loss for Stage 3

    Combines:
    1. Regression loss (MSE/MAE/Huber)
    2. Ordinal regression loss
    3. Focal loss for classification
    4. Rank consistency loss
    5. Optional contrastive alignment loss
    """

    def __init__(self,
                 num_classes=21,
                 regression_type='huber',
                 regression_weight=1.0,
                 ordinal_weight=0.3,
                 focal_weight=0.2,
                 rank_weight=0.1,
                 contrastive_weight=0.0,
                 alpha=None,
                 focal_gamma=2.0,
                 huber_delta=1.0,
                 temperature=0.07):
        """
        Args:
            num_classes: Number of score classes (21)
            regression_type: 'mse', 'mae', or 'huber'
            regression_weight: Weight for regression loss
            ordinal_weight: Weight for ordinal loss
            focal_weight: Weight for focal loss
            rank_weight: Weight for rank consistency loss
            contrastive_weight: Weight for contrastive loss (0 = disabled)
            alpha: Class weights for focal loss
            focal_gamma: Gamma for focal loss
            huber_delta: Delta for Huber loss
            temperature: Temperature for contrastive loss
        """
        super().__init__()

        # Regression loss
        if regression_type == 'mse':
            self.regression_loss = MSELoss()
        elif regression_type == 'mae':
            self.regression_loss = MAELoss()
        elif regression_type == 'huber':
            self.regression_loss = HuberLoss(delta=huber_delta)
        else:
            raise ValueError(f"Unknown regression_type: {regression_type}")

        # Ordinal loss
        self.ordinal_loss = OrdinalRegressionLoss(num_classes)

        # Focal loss
        self.focal_loss = FocalLoss(alpha=alpha, gamma=focal_gamma)

        # Rank consistency loss
        self.rank_loss = RankConsistencyLoss()

        # Contrastive loss (optional)
        self.contrastive_loss = None
        if contrastive_weight > 0:
            self.contrastive_loss = InfoNCELoss(temperature=temperature)

        # Weights
        self.regression_weight = regression_weight
        self.ordinal_weight = ordinal_weight
        self.focal_weight = focal_weight
        self.rank_weight = rank_weight
        self.contrastive_weight = contrastive_weight

        self.regression_type = regression_type

    def forward(self,
                predictions,
                targets,
                ordinal_logits=None,
                class_logits=None,
                text_embeddings=None,
                audio_embeddings=None):
        """
        Compute combined loss

        Args:
            predictions: [batch] predicted scores
            targets: [batch] target scores
            ordinal_logits: [batch, num_classes-1] ordinal logits (optional)
            class_logits: [batch, num_classes] classification logits (optional)
            text_embeddings: [batch, d] text embeddings for contrastive (optional)
            audio_embeddings: [batch, d] audio embeddings for contrastive (optional)

        Returns:
            total_loss: Combined loss
            loss_dict: Dictionary of individual losses
        """
        # Convert continuous targets to class indices
        target_indices = (targets * 2).long().clamp(0, 20)

        # 1. Regression loss (main task)
        reg_loss = self.regression_loss(predictions, targets)

        # 2. Ordinal loss
        ord_loss = torch.tensor(0.0, device=predictions.device)
        if ordinal_logits is not None:
            ord_loss = self.ordinal_loss(ordinal_logits, target_indices)

        # 3. Focal loss
        foc_loss = torch.tensor(0.0, device=predictions.device)
        if class_logits is not None:
            foc_loss = self.focal_loss(class_logits, target_indices)

        # 4. Rank consistency loss
        rank_loss = self.rank_loss(predictions, targets)

        # 5. Contrastive loss (optional)
        cont_loss = torch.tensor(0.0, device=predictions.device)
        if self.contrastive_loss is not None and text_embeddings is not None and audio_embeddings is not None:
            cont_loss = self.contrastive_loss(text_embeddings, audio_embeddings)

        # Combined loss
        total_loss = (
            self.regression_weight * reg_loss +
            self.ordinal_weight * ord_loss +
            self.focal_weight * foc_loss +
            self.rank_weight * rank_loss +
            self.contrastive_weight * cont_loss
        )

        # Loss dictionary
        loss_dict = {
            'total_loss': total_loss.item(),
            'regression_loss': reg_loss.item(),
            'ordinal_loss': ord_loss.item(),
            'focal_loss': foc_loss.item(),
            'rank_loss': rank_loss.item(),
            'contrastive_loss': cont_loss.item()
        }

        return total_loss, loss_dict


class Stage3MultiTaskLoss(nn.Module):
    """
    Alternative multi-task loss with adaptive weighting

    Uses uncertainty weighting to automatically balance tasks:
    L = L1/exp(w1) + w1 + L2/exp(w2) + w2 + ...

    Reference: "Multi-Task Learning Using Uncertainty to Weigh Losses"
    """

    def __init__(self,
                 num_classes=21,
                 regression_type='huber',
                 use_ordinal=True,
                 use_focal=True,
                 use_rank=True,
                 use_contrastive=False,
                 temperature=0.07):
        """
        Args:
            num_classes: Number of classes
            regression_type: Type of regression loss
            use_ordinal: Whether to use ordinal loss
            use_focal: Whether to use focal loss
            use_rank: Whether to use rank loss
            use_contrastive: Whether to use contrastive loss
            temperature: Temperature for contrastive loss
        """
        super().__init__()

        # Losses
        if regression_type == 'mse':
            self.regression_loss = MSELoss()
        elif regression_type == 'mae':
            self.regression_loss = MAELoss()
        elif regression_type == 'huber':
            self.regression_loss = HuberLoss()
        else:
            raise ValueError(f"Unknown regression_type: {regression_type}")

        self.ordinal_loss = OrdinalRegressionLoss(num_classes) if use_ordinal else None
        self.focal_loss = FocalLoss(gamma=2.0) if use_focal else None
        self.rank_loss = RankConsistencyLoss() if use_rank else None
        self.contrastive_loss = InfoNCELoss(temperature=temperature) if use_contrastive else None

        # Learnable task weights (log variance)
        self.log_var_regression = nn.Parameter(torch.zeros(1))
        if use_ordinal:
            self.log_var_ordinal = nn.Parameter(torch.zeros(1))
        if use_focal:
            self.log_var_focal = nn.Parameter(torch.zeros(1))
        if use_rank:
            self.log_var_rank = nn.Parameter(torch.zeros(1))
        if use_contrastive:
            self.log_var_contrastive = nn.Parameter(torch.zeros(1))

        self.use_ordinal = use_ordinal
        self.use_focal = use_focal
        self.use_rank = use_rank
        self.use_contrastive = use_contrastive

    def forward(self,
                predictions,
                targets,
                ordinal_logits=None,
                class_logits=None,
                text_embeddings=None,
                audio_embeddings=None):
        """
        Compute multi-task loss with adaptive weighting

        Args:
            predictions: [batch] predicted scores
            targets: [batch] target scores
            ordinal_logits: [batch, num_classes-1]
            class_logits: [batch, num_classes]
            text_embeddings: [batch, d]
            audio_embeddings: [batch, d]

        Returns:
            total_loss, loss_dict
        """
        target_indices = (targets * 2).long().clamp(0, 20)

        # Regression loss with uncertainty weighting
        reg_loss = self.regression_loss(predictions, targets)
        weighted_reg_loss = reg_loss / (2 * torch.exp(self.log_var_regression)) + self.log_var_regression / 2

        total_loss = weighted_reg_loss
        loss_dict = {
            'regression_loss': reg_loss.item(),
            'weight_regression': torch.exp(-self.log_var_regression).item()
        }

        # Ordinal loss
        if self.use_ordinal and ordinal_logits is not None:
            ord_loss = self.ordinal_loss(ordinal_logits, target_indices)
            weighted_ord_loss = ord_loss / (2 * torch.exp(self.log_var_ordinal)) + self.log_var_ordinal / 2
            total_loss = total_loss + weighted_ord_loss
            loss_dict['ordinal_loss'] = ord_loss.item()
            loss_dict['weight_ordinal'] = torch.exp(-self.log_var_ordinal).item()

        # Focal loss
        if self.use_focal and class_logits is not None:
            foc_loss = self.focal_loss(class_logits, target_indices)
            weighted_foc_loss = foc_loss / (2 * torch.exp(self.log_var_focal)) + self.log_var_focal / 2
            total_loss = total_loss + weighted_foc_loss
            loss_dict['focal_loss'] = foc_loss.item()
            loss_dict['weight_focal'] = torch.exp(-self.log_var_focal).item()

        # Rank loss
        if self.use_rank:
            rank_loss = self.rank_loss(predictions, targets)
            weighted_rank_loss = rank_loss / (2 * torch.exp(self.log_var_rank)) + self.log_var_rank / 2
            total_loss = total_loss + weighted_rank_loss
            loss_dict['rank_loss'] = rank_loss.item()
            loss_dict['weight_rank'] = torch.exp(-self.log_var_rank).item()

        # Contrastive loss
        if self.use_contrastive and text_embeddings is not None and audio_embeddings is not None:
            cont_loss = self.contrastive_loss(text_embeddings, audio_embeddings)
            weighted_cont_loss = cont_loss / (2 * torch.exp(self.log_var_contrastive)) + self.log_var_contrastive / 2
            total_loss = total_loss + weighted_cont_loss
            loss_dict['contrastive_loss'] = cont_loss.item()
            loss_dict['weight_contrastive'] = torch.exp(-self.log_var_contrastive).item()

        loss_dict['total_loss'] = total_loss.item()

        return total_loss, loss_dict


if __name__ == "__main__":
    print("=== Testing Stage 3 Combined Loss ===\n")

    batch_size = 32
    num_classes = 21

    # Fake data
    predictions = torch.rand(batch_size) * 10
    targets = torch.rand(batch_size) * 10
    ordinal_logits = torch.randn(batch_size, num_classes - 1)
    class_logits = torch.randn(batch_size, num_classes)
    text_embeddings = F.normalize(torch.randn(batch_size, 512), dim=1)
    audio_embeddings = F.normalize(torch.randn(batch_size, 512), dim=1)

    # Test fixed-weight loss
    print("1. Testing Stage3CombinedLoss (fixed weights)...")
    loss_fn = Stage3CombinedLoss(
        num_classes=num_classes,
        regression_type='huber',
        regression_weight=1.0,
        ordinal_weight=0.3,
        focal_weight=0.2,
        rank_weight=0.1,
        contrastive_weight=0.1
    )

    total_loss, loss_dict = loss_fn(
        predictions,
        targets,
        ordinal_logits,
        class_logits,
        text_embeddings,
        audio_embeddings
    )

    print(f"   Total loss: {total_loss.item():.4f}")
    for k, v in loss_dict.items():
        print(f"   {k}: {v:.4f}")

    # Test adaptive-weight loss
    print("\n2. Testing Stage3MultiTaskLoss (adaptive weights)...")
    adaptive_loss_fn = Stage3MultiTaskLoss(
        num_classes=num_classes,
        regression_type='huber',
        use_ordinal=True,
        use_focal=True,
        use_rank=True,
        use_contrastive=True
    )

    total_loss, loss_dict = adaptive_loss_fn(
        predictions,
        targets,
        ordinal_logits,
        class_logits,
        text_embeddings,
        audio_embeddings
    )

    print(f"   Total loss: {total_loss.item():.4f}")
    for k, v in loss_dict.items():
        print(f"   {k}: {v:.4f}")

    # Test gradient flow
    print("\n3. Testing gradient flow...")
    optimizer = torch.optim.Adam(adaptive_loss_fn.parameters(), lr=1e-3)
    optimizer.zero_grad()
    total_loss.backward()
    optimizer.step()
    print("   ✓ Gradient flow OK")

    print("\n✅ All Stage 3 loss tests passed!")
