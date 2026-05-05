"""
Stage 3: Full Fine-Tuning Trainer
"""

import torch
import torch.nn as nn
from torch.cuda.amp import autocast, GradScaler
import numpy as np
from tqdm import tqdm
import wandb
import os
import sys
sys.path.append('/home/user06/sondinh2')

from config import STAGE3_CONFIG, MODEL_DIR, LOG_DIR
from stage_3.combined_loss import Stage3CombinedLoss, Stage3MultiTaskLoss
from stage_3.stage3_model import Stage3FullModel
from stage_3.stage3_dataloader import create_stage3_dataloaders
from utils.metrics import compute_metrics, print_metrics


class Stage3Trainer:
    """
    Trainer for Stage 3: Full Fine-Tuning
    """

    def __init__(self,
                 model,
                 train_loader,
                 val_loader,
                 optimizer,
                 scheduler,
                 device,
                 use_contrastive=False,
                 use_adaptive_weights=False,
                 use_wandb=True):
        """
        Args:
            model: Stage3FullModel
            train_loader: Training dataloader
            val_loader: Validation dataloader
            optimizer: Optimizer
            scheduler: Learning rate scheduler
            device: Device to train on
            use_contrastive: Whether to use contrastive alignment loss
            use_adaptive_weights: Whether to use adaptive task weighting
            use_wandb: Whether to use WandB logging
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.use_contrastive = use_contrastive
        self.use_wandb = use_wandb

        # Loss function
        if use_adaptive_weights:
            self.criterion = Stage3MultiTaskLoss(
                num_classes=STAGE3_CONFIG['num_classes'],
                regression_type=STAGE3_CONFIG['regression_type'],
                use_ordinal=True,
                use_focal=True,
                use_rank=True,
                use_contrastive=use_contrastive
            ).to(device)
            print("✓ Using adaptive task weighting")
        else:
            self.criterion = Stage3CombinedLoss(
                num_classes=STAGE3_CONFIG['num_classes'],
                regression_type=STAGE3_CONFIG['regression_type'],
                regression_weight=STAGE3_CONFIG['regression_weight'],
                ordinal_weight=STAGE3_CONFIG['ordinal_weight'],
                focal_weight=STAGE3_CONFIG['focal_weight'],
                rank_weight=STAGE3_CONFIG['rank_weight'],
                contrastive_weight=STAGE3_CONFIG['contrastive_weight'] if use_contrastive else 0.0
            ).to(device)
            print("✓ Using fixed task weighting")

        # Mixed precision
        self.scaler = GradScaler()

        # Best metrics
        self.best_val_loss = float('inf')
        self.best_val_spearman = 0.0

    def train_epoch(self, epoch):
        """Train one epoch"""
        self.model.train()

        total_loss = 0
        all_preds = []
        all_targets = []

        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch} (Train)")
        for batch_idx, batch in enumerate(pbar):
            # Move to device
            text_input_ids = batch['text_input_ids'].to(self.device)
            text_attention_mask = batch['text_attention_mask'].to(self.device)
            audio_features = batch['audio_features'].to(self.device)
            audio_attention_mask = batch['audio_attention_mask'].to(self.device)
            targets = batch['scores'].to(self.device)

            # Forward pass with mixed precision
            with autocast():
                if self.use_contrastive:
                    # Get all outputs including embeddings
                    (ordinal_logits, class_logits, predictions, fused_features,
                     text_embeddings, audio_embeddings) = self.model(
                        text_input_ids,
                        text_attention_mask,
                        audio_features,
                        audio_attention_mask,
                        return_embeddings=True
                    )

                    # Loss with contrastive
                    loss, loss_dict = self.criterion(
                        predictions,
                        targets,
                        ordinal_logits,
                        class_logits,
                        text_embeddings,
                        audio_embeddings
                    )
                else:
                    # Get outputs without embeddings
                    ordinal_logits, class_logits, predictions, fused_features = self.model(
                        text_input_ids,
                        text_attention_mask,
                        audio_features,
                        audio_attention_mask,
                        return_embeddings=False
                    )

                    # Loss without contrastive
                    loss, loss_dict = self.criterion(
                        predictions,
                        targets,
                        ordinal_logits,
                        class_logits
                    )

            # Backward pass
            self.optimizer.zero_grad()
            self.scaler.scale(loss).backward()

            # Gradient clipping
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

            self.scaler.step(self.optimizer)
            self.scaler.update()

            # Accumulate
            total_loss += loss.item()
            all_preds.extend(predictions.detach().cpu().numpy())
            all_targets.extend(targets.detach().cpu().numpy())

            # Update progress bar
            pbar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'reg': f"{loss_dict.get('regression_loss', 0):.4f}",
                'ord': f"{loss_dict.get('ordinal_loss', 0):.4f}",
                'foc': f"{loss_dict.get('focal_loss', 0):.4f}"
            })

            # Log to WandB (every 50 batches)
            if self.use_wandb and batch_idx % 50 == 0:
                log_dict = {
                    'train/loss': loss.item(),
                    'train/lr': self.optimizer.param_groups[0]['lr'],
                    'epoch': epoch
                }
                # Add all loss components
                for k, v in loss_dict.items():
                    if k != 'total_loss':
                        log_dict[f'train/{k}'] = v

                wandb.log(log_dict)

        # Scheduler step
        if self.scheduler:
            self.scheduler.step()

        # Compute metrics
        avg_loss = total_loss / len(self.train_loader)
        metrics = compute_metrics(
            np.array(all_targets),
            np.array(all_preds)
        )

        return avg_loss, metrics

    @torch.no_grad()
    def validate(self, epoch):
        """Validate"""
        self.model.eval()

        total_loss = 0
        all_preds = []
        all_targets = []

        pbar = tqdm(self.val_loader, desc=f"Epoch {epoch} (Val)")
        for batch in pbar:
            # Move to device
            text_input_ids = batch['text_input_ids'].to(self.device)
            text_attention_mask = batch['text_attention_mask'].to(self.device)
            audio_features = batch['audio_features'].to(self.device)
            audio_attention_mask = batch['audio_attention_mask'].to(self.device)
            targets = batch['scores'].to(self.device)

            # Forward pass
            with autocast():
                if self.use_contrastive:
                    (ordinal_logits, class_logits, predictions, fused_features,
                     text_embeddings, audio_embeddings) = self.model(
                        text_input_ids,
                        text_attention_mask,
                        audio_features,
                        audio_attention_mask,
                        return_embeddings=True
                    )

                    loss, _ = self.criterion(
                        predictions,
                        targets,
                        ordinal_logits,
                        class_logits,
                        text_embeddings,
                        audio_embeddings
                    )
                else:
                    ordinal_logits, class_logits, predictions, fused_features = self.model(
                        text_input_ids,
                        text_attention_mask,
                        audio_features,
                        audio_attention_mask,
                        return_embeddings=False
                    )

                    loss, _ = self.criterion(
                        predictions,
                        targets,
                        ordinal_logits,
                        class_logits
                    )

            # Accumulate
            total_loss += loss.item()
            all_preds.extend(predictions.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())

            pbar.set_postfix({'loss': f"{loss.item():.4f}"})

        # Compute metrics
        avg_loss = total_loss / len(self.val_loader)
        metrics = compute_metrics(
            np.array(all_targets),
            np.array(all_preds)
        )

        return avg_loss, metrics

    def train(self, num_epochs, save_dir=None):
        """
        Full training loop

        Args:
            num_epochs: Number of epochs
            save_dir: Directory to save checkpoints

        Returns:
            best_checkpoint_path: Path to best checkpoint
        """
        if save_dir is None:
            save_dir = MODEL_DIR
        os.makedirs(save_dir, exist_ok=True)

        best_checkpoint_path = None

        print("\n" + "="*60)
        print(f"Starting Stage 3 Training - {num_epochs} epochs")
        print("="*60)
        print(f"Use contrastive: {self.use_contrastive}")
        print("="*60 + "\n")

        for epoch in range(num_epochs):
            print(f"\n{'='*60}")
            print(f"Epoch {epoch+1}/{num_epochs}")
            print(f"{'='*60}")

            # Train
            train_loss, train_metrics = self.train_epoch(epoch)
            print(f"\n[Train] Loss: {train_loss:.4f}")
            print_metrics(train_metrics, prefix="[Train]")

            # Validate
            val_loss, val_metrics = self.validate(epoch)
            print(f"\n[Val] Loss: {val_loss:.4f}")
            print_metrics(val_metrics, prefix="[Val]")

            # WandB logging
            if self.use_wandb:
                wandb.log({
                    'epoch': epoch,
                    'train/epoch_loss': train_loss,
                    'train/mae': train_metrics['mae'],
                    'train/rmse': train_metrics['rmse'],
                    'train/spearman': train_metrics['spearman'],
                    'train/pearson': train_metrics['pearson'],
                    'train/macro_f1': train_metrics['macro_f1'],
                    'val/loss': val_loss,
                    'val/mae': val_metrics['mae'],
                    'val/rmse': val_metrics['rmse'],
                    'val/spearman': val_metrics['spearman'],
                    'val/pearson': val_metrics['pearson'],
                    'val/macro_f1': val_metrics['macro_f1']
                })

            # Save best checkpoint based on Spearman
            if val_metrics['spearman'] > self.best_val_spearman:
                self.best_val_spearman = val_metrics['spearman']
                best_checkpoint_path = os.path.join(save_dir, 'stage3_best.pth')
                self.model.save_checkpoint(
                    best_checkpoint_path,
                    epoch=epoch,
                    optimizer=self.optimizer,
                    scheduler=self.scheduler,
                    train_loss=train_loss,
                    val_loss=val_loss,
                    val_spearman=val_metrics['spearman'],
                    val_mae=val_metrics['mae']
                )
                print(f"\n✓ Saved best checkpoint (Spearman: {val_metrics['spearman']:.4f})")

            # Save latest checkpoint
            latest_checkpoint_path = os.path.join(save_dir, 'stage3_latest.pth')
            self.model.save_checkpoint(
                latest_checkpoint_path,
                epoch=epoch,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                train_loss=train_loss,
                val_loss=val_loss,
                val_spearman=val_metrics['spearman'],
                val_mae=val_metrics['mae']
            )

        print("\n" + "="*60)
        print("Stage 3 Training Complete!")
        print("="*60)
        print(f"Best validation Spearman: {self.best_val_spearman:.4f}")
        print(f"Best checkpoint: {best_checkpoint_path}")
        print("="*60 + "\n")

        return best_checkpoint_path


def train_stage3(stage2_checkpoint_path,
                 train_df,
                 val_df,
                 num_epochs=None,
                 batch_size=None,
                 lr=None,
                 augment_train=True, 
                 aggresive_augment=False,
                 use_contrastive=False,
                 use_adaptive_weights=False,
                 use_wandb=True,
                 wandb_project='esl-stage3-full',
                 save_dir=None):
    """
    Convenience function to train Stage 3

    Args:
        stage2_checkpoint_path: Path to Stage 2 checkpoint
        train_df: Training DataFrame
        val_df: Validation DataFrame
        num_epochs: Number of epochs (if None, use config)
        batch_size: Batch size (if None, use config)
        lr: Learning rate (if None, use config)
        use_contrastive: Whether to use contrastive loss
        use_adaptive_weights: Whether to use adaptive task weighting
        use_wandb: Whether to use WandB
        wandb_project: WandB project name
        save_dir: Directory to save checkpoints

    Returns:
        best_checkpoint_path: Path to best checkpoint
    """
    # Default hyperparameters
    if num_epochs is None:
        num_epochs = STAGE3_CONFIG['num_epochs']
    if batch_size is None:
        batch_size = STAGE3_CONFIG['batch_size']
    if lr is None:
        lr = STAGE3_CONFIG['lr']

    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # WandB
    if use_wandb:
        wandb.init(
            project=wandb_project,
            config={
                'stage': 3,
                'num_epochs': num_epochs,
                'batch_size': batch_size,
                'lr': lr,
                'use_contrastive': use_contrastive,
                'use_adaptive_weights': use_adaptive_weights,
                **STAGE3_CONFIG
            }
        )

    # Model
    print("\nLoading Stage 2 checkpoint...")
    model, _ = Stage3FullModel.load_from_stage2(stage2_checkpoint_path)
    model.print_parameter_summary()

    # Dataloaders
    print("\nCreating dataloaders...")
    loaders = create_stage3_dataloaders(
        train_df,
        val_df,
        batch_size=batch_size,
        augment_train=augment_train,
        aggressive_augment=aggresive_augment  # Use aggressive augmentation
    )

    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=STAGE3_CONFIG['weight_decay']
    )

    # Scheduler
    num_training_steps = len(loaders['train']) * num_epochs
    num_warmup_steps = int(0.1 * num_training_steps)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=num_training_steps - num_warmup_steps,
        eta_min=lr * 0.01
    )

    # Trainer
    trainer = Stage3Trainer(
        model=model,
        train_loader=loaders['train'],
        val_loader=loaders['val'],
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        use_contrastive=use_contrastive,
        use_adaptive_weights=use_adaptive_weights,
        use_wandb=use_wandb
    )

    # Train
    best_checkpoint_path = trainer.train(num_epochs, save_dir=save_dir)

    if use_wandb:
        wandb.finish()

    return best_checkpoint_path


if __name__ == "__main__":
    import argparse
    import pandas as pd

    parser = argparse.ArgumentParser(description='Stage 3 Training')
    parser.add_argument('--stage2_checkpoint', type=str, required=True,
                        help='Path to Stage 2 checkpoint')
    parser.add_argument('--epochs', type=int, default=30,
                        help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-5,
                        help='Learning rate')
    parser.add_argument('--use_contrastive', action='store_true',
                        help='Use contrastive alignment loss')
    parser.add_argument('--use_adaptive_weights', action='store_true',
                        help='Use adaptive task weighting')
    parser.add_argument('--augment_train', action='store_true',
                        help='Use data augmentation for train')
    parser.add_argument('--aggresive_augment', action='store_true',
                        help='Use aggresive augment')
    parser.add_argument('--no_wandb', action='store_true',
                        help='Disable WandB logging')

    args = parser.parse_args()

    # Load data
    print("Loading data...")
    # from config import DATA_DIR
    # import glob

    # all_files = glob.glob(f"{DATA_DIR}/*.json")
    # if len(all_files) == 0:
    #     print("ERROR: No data files found!")
    #     exit(1)

    # # Simple train/val split
    # np.random.seed(42)
    # np.random.shuffle(all_files)
    # split_idx = int(0.8 * len(all_files))
    # train_files = all_files[:split_idx]
    # val_files = all_files[split_idx:]

    # # Load into DataFrames
    # def load_json_files(file_list):
    #     import json
    #     data = []
    #     for f in file_list:
    #         with open(f, 'r') as fp:
    #             candidate_data = json.load(fp)
    #             for item in candidate_data:
    #                 data.append(item)
    #     return pd.DataFrame(data)

    # train_df = load_json_files(train_files)
    # val_df = load_json_files(val_files)

    # Load data by loading .csv file

    from config import TRAIN_CSV, VAL_CSV
    train_df, val_df = pd.read_csv(TRAIN_CSV), pd.read_csv(VAL_CSV)

    print(f"Train: {len(train_df)} samples")
    print(f"Val: {len(val_df)} samples")

    # Train
    best_checkpoint = train_stage3(
        stage2_checkpoint_path=args.stage2_checkpoint,
        train_df=train_df,
        val_df=val_df,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        augment_train=args.augment_train,
        aggresive_augment=args.aggresive_augment,
        use_contrastive=args.use_contrastive,
        use_adaptive_weights=args.use_adaptive_weights,
        use_wandb=not args.no_wandb
    )

    print(f"\n✓ Training complete! Best checkpoint: {best_checkpoint}")
