"""
Stage 1: Contrastive Text-Audio Alignment

This module contains all components for Stage 1 training:
- Contrastive loss functions (InfoNCE, Hard Negative InfoNCE, SupCon)
- Stage1 model wrapper with freezing
- Contrastive dataset and dataloader
- Training loop and evaluation
"""

from .contrastive_loss import InfoNCELoss, HardNegativeInfoNCELoss, SupConLoss, create_contrastive_loss
from .stage1_model import Stage1ContrastiveModel, create_stage1_model
from .stage1_dataloader import Stage1ContrastiveDataset, create_stage1_dataloaders
from .stage1_trainer import Stage1Trainer, train_stage1

__all__ = [
    'InfoNCELoss',
    'HardNegativeInfoNCELoss',
    'SupConLoss',
    'create_contrastive_loss',
    'Stage1ContrastiveModel',
    'create_stage1_model',
    'Stage1ContrastiveDataset',
    'create_stage1_dataloaders',
    'Stage1Trainer',
    'train_stage1'
]
