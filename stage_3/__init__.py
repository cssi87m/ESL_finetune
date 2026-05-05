"""
Stage 3: Full Fine-Tuning

This module contains all components for Stage 3 training:
- Combined multi-task loss (regression + ordinal + focal + rank + contrastive)
- Stage3 model with all layers unfrozen
- Full dataset with aggressive augmentation
- Training loop with comprehensive metrics
"""

from .combined_loss import (
    MSELoss,
    MAELoss,
    HuberLoss,
    Stage3CombinedLoss,
    Stage3MultiTaskLoss
)
from .stage3_model import Stage3FullModel, create_stage3_model
from .stage3_dataloader import (
    Stage3FullDataset,
    create_stage3_dataloaders,
    score_to_bin
)
from .stage3_trainer import Stage3Trainer, train_stage3

__all__ = [
    'MSELoss',
    'MAELoss',
    'HuberLoss',
    'Stage3CombinedLoss',
    'Stage3MultiTaskLoss',
    'Stage3FullModel',
    'create_stage3_model',
    'Stage3FullDataset',
    'create_stage3_dataloaders',
    'score_to_bin',
    'Stage3Trainer',
    'train_stage3'
]
