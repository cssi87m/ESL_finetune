"""
Stage 2: Ordinal Regression with Curriculum Learning

This module contains all components for Stage 2 training:
- Ordinal loss functions (Ordinal, Focal, Rank Consistency)
- Stage2 model with ordinal heads
- Curriculum learning dataset and dataloader
- Training loop with curriculum schedule
"""

from .ordinal_loss import (
    OrdinalRegressionLoss,
    FocalLoss,
    RankConsistencyLoss,
    CombinedOrdinalLoss
)
from .stage2_model import Stage2OrdinalModel, create_stage2_model
from .stage2_dataloader import (
    Stage2OrdinalDataset,
    create_stage2_dataloaders,
    score_to_bin,
    bin_to_score
)
from .stage2_trainer import Stage2Trainer, train_stage2

__all__ = [
    'OrdinalRegressionLoss',
    'FocalLoss',
    'RankConsistencyLoss',
    'CombinedOrdinalLoss',
    'Stage2OrdinalModel',
    'create_stage2_model',
    'Stage2OrdinalDataset',
    'create_stage2_dataloaders',
    'score_to_bin',
    'bin_to_score',
    'Stage2Trainer',
    'train_stage2'
]
