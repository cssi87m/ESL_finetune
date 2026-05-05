"""
Stage 2: Ordinal Regression Trainer with Curriculum Learning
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

from config import STAGE2_CONFIG, MODEL_DIR, LOG_DIR
from stage_2.ordinal_loss import CombinedOrdinalLoss
from stage_2.stage2_model import Stage2OrdinalModel
from stage_2.stage2_dataloader import create_stage2_dataloaders
from utils.metrics import compute_metrics, print_metrics


class Stage2Trainer:
    """
    Trainer for Stage 2: Ordinal Regression with Curriculum Learning
    """

    def __init__(self,
                 model,
                 train_loader,
                 val_loader,
                 optimizer,
                 scheduler,
                 device,
                 curriculum_schedule=None,
                 use_wandb=True):
        """
        Args:
            model: Stage2OrdinalModel
            train_loader: Training dataloader
            val_loader: Validation dataloader
            optimizer: Optimizer
            scheduler: Learning rate scheduler
            device: Device to train on
            curriculum_schedule: Dict with curriculum schedule
                                {epoch_start: use_curriculum}
            use_wandb: Whether to use WandB logging
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.use_wandb = use_wandb

        # Curriculum schedule
        # Default: 5 levels for first 3 epochs, then 21 bins
        if curriculum_schedule is None:
            self.curriculum_schedule = {
                0: True,   # Epochs 0-2: curriculum (5 levels)
                3: False   # Epochs 3+: full (21 bins)
            }
        else:
            self.curriculum_schedule = curriculum_schedule

        # Loss function
        self.criterion = CombinedOrdinalLoss(
            num_classes=STAGE2_CONFIG['num_classes'],
            ordinal_weight=STAGE2_CONFIG['ordinal_weight'],
            focal_weight=STAGE2_CONFIG['focal_weight'],
            rank_weight=STAGE2_CONFIG['rank_weight']
        ).to(device)

        # Mixed precision
        self.scaler = GradScaler()

        # Best metrics
        self.best_val_loss = float('inf')
        self.best_val_f1 = 0.0

    def _should_use_curriculum(self, epoch):
        """Determine if should use curriculum at this epoch"""
        use_curriculum = False
        for start_epoch, curriculum_flag in sorted(self.curriculum_schedule.items()):
            if epoch >= start_epoch:
                use_curriculum = curriculum_flag
        return use_curriculum

    def train_epoch(self, epoch):
        """Train one epoch"""
        self.model.train()

        # Check curriculum
        use_curriculum = self._should_use_curriculum(epoch)

        total_loss = 0
        all_preds = []
        all_targets = []

        # Update dataset mode if needed
        if hasattr(self.train_loader.dataset, 'use_curriculum'):
            if use_curriculum and not self.train_loader.dataset.use_curriculum:
                self.train_loader.dataset.switch_to_curriculum()
            elif not use_curriculum and self.train_loader.dataset.use_curriculum:
                self.train_loader.dataset.switch_to_full()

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
                ordinal_logits, class_logits, predictions, _ = self.model(
                    text_input_ids,
                    text_attention_mask,
                    audio_features,
                    audio_attention_mask,
                    use_curriculum=use_curriculum
                )

                # Loss
                loss, loss_components = self.criterion(
                    ordinal_logits,
                    class_logits,
                    predictions,
                    targets
                )

            # Backward pass
            self.optimizer.zero_grad()
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()

            # Accumulate
            total_loss += loss.item()
            all_preds.extend(predictions.detach().cpu().numpy())
            all_targets.extend(targets.detach().cpu().numpy())

            # Update progress bar
            pbar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'ord': f"{loss_components['ordinal_loss']:.4f}",
                'foc': f"{loss_components['focal_loss']:.4f}",
                'rank': f"{loss_components['rank_loss']:.4f}"
            })

            # Log to WandB (every 50 batches)
            if self.use_wandb and batch_idx % 50 == 0:
                wandb.log({
                    'train/loss': loss.item(),
                    'train/ordinal_loss': loss_components['ordinal_loss'],
                    'train/focal_loss': loss_components['focal_loss'],
                    'train/rank_loss': loss_components['rank_loss'],
                    'train/lr': self.optimizer.param_groups[0]['lr'],
                    'epoch': epoch
                })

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

        # Check curriculum
        use_curriculum = self._should_use_curriculum(epoch)

        # Update dataset mode if needed
        if hasattr(self.val_loader.dataset, 'use_curriculum'):
            if use_curriculum and not self.val_loader.dataset.use_curriculum:
                self.val_loader.dataset.switch_to_curriculum()
            elif not use_curriculum and self.val_loader.dataset.use_curriculum:
                self.val_loader.dataset.switch_to_full()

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
                ordinal_logits, class_logits, predictions, _ = self.model(
                    text_input_ids,
                    text_attention_mask,
                    audio_features,
                    audio_attention_mask,
                    use_curriculum=use_curriculum
                )

                # Loss
                loss, _ = self.criterion(
                    ordinal_logits,
                    class_logits,
                    predictions,
                    targets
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
        print(f"Starting Stage 2 Training - {num_epochs} epochs")
        print("="*60)
        print(f"Curriculum schedule: {self.curriculum_schedule}")
        print("="*60 + "\n")

        for epoch in range(num_epochs):
            use_curriculum = self._should_use_curriculum(epoch)
            print(f"\n{'='*60}")
            print(f"Epoch {epoch+1}/{num_epochs} - Mode: {'Curriculum (5 levels)' if use_curriculum else 'Full (21 bins)'}")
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
                    'train/macro_f1': train_metrics['macro_f1'],
                    'val/loss': val_loss,
                    'val/mae': val_metrics['mae'],
                    'val/rmse': val_metrics['rmse'],
                    'val/spearman': val_metrics['spearman'],
                    'val/macro_f1': val_metrics['macro_f1'],
                    'curriculum': use_curriculum
                })

            # Save best checkpoint
            if val_metrics['macro_f1'] > self.best_val_f1:
                self.best_val_f1 = val_metrics['macro_f1']
                best_checkpoint_path = os.path.join(save_dir, 'stage2_best.pth')
                self.model.save_checkpoint(
                    best_checkpoint_path,
                    epoch=epoch,
                    optimizer=self.optimizer,
                    scheduler=self.scheduler,
                    train_loss=train_loss,
                    val_loss=val_loss,
                    val_f1=val_metrics['macro_f1']
                )
                print(f"\n✓ Saved best checkpoint (F1: {val_metrics['macro_f1']:.4f})")

            # Save latest checkpoint
            latest_checkpoint_path = os.path.join(save_dir, 'stage2_latest.pth')
            self.model.save_checkpoint(
                latest_checkpoint_path,
                epoch=epoch,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                train_loss=train_loss,
                val_loss=val_loss,
                val_f1=val_metrics['macro_f1']
            )

        print("\n" + "="*60)
        print("Stage 2 Training Complete!")
        print("="*60)
        print(f"Best validation F1: {self.best_val_f1:.4f}")
        print(f"Best checkpoint: {best_checkpoint_path}")
        print("="*60 + "\n")

        return best_checkpoint_path


def train_stage2(stage1_checkpoint_path,
                 train_df,
                 val_df,
                 num_epochs=None,
                 batch_size=None,
                 lr=None,
                 use_wandb=True,
                 wandb_project='esl-stage2-ordinal',
                 save_dir=None):
    """
    Convenience function to train Stage 2

    Args:
        stage1_checkpoint_path: Path to Stage 1 checkpoint
        train_df: Training DataFrame
        val_df: Validation DataFrame
        num_epochs: Number of epochs (if None, use config)
        batch_size: Batch size (if None, use config)
        lr: Learning rate (if None, use config)
        use_wandb: Whether to use WandB
        wandb_project: WandB project name
        save_dir: Directory to save checkpoints

    Returns:
        best_checkpoint_path: Path to best checkpoint
    """
    # Default hyperparameters
    if num_epochs is None:
        num_epochs = STAGE2_CONFIG['num_epochs']
    if batch_size is None:
        batch_size = STAGE2_CONFIG['batch_size']
    if lr is None:
        lr = STAGE2_CONFIG['lr']

    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # WandB
    if use_wandb:
        wandb.init(
            project=wandb_project,
            config={
                'stage': 2,
                'num_epochs': num_epochs,
                'batch_size': batch_size,
                'lr': lr,
                **STAGE2_CONFIG
            }
        )

    # Model
    print("\nLoading Stage 1 checkpoint...")
    model, _ = Stage2OrdinalModel.load_from_stage1(
        stage1_checkpoint_path,
        freeze_encoders=True
    )
    model.print_parameter_summary()

    # Dataloaders (start with curriculum)
    print("\nCreating dataloaders...")
    loaders = create_stage2_dataloaders(
        train_df,
        val_df,
        batch_size=batch_size,
        use_curriculum=True,  # Start with curriculum
        augment_train=True
    )

    # Optimizer
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=STAGE2_CONFIG['weight_decay']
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
    trainer = Stage2Trainer(
        model=model,
        train_loader=loaders['train'],
        val_loader=loaders['val'],
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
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

    parser = argparse.ArgumentParser(description='Stage 2 Training')
    parser.add_argument('--stage1_checkpoint', type=str, required=True,
                        help='Path to Stage 1 checkpoint')
    parser.add_argument('--epochs', type=int, default=15,
                        help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size')
    parser.add_argument('--lr', type=float, default=3e-4,
                        help='Learning rate')
    parser.add_argument('--no_wandb', action='store_true',
                        help='Disable WandB logging')

    args = parser.parse_args()

    # Load data (adjust paths as needed)
    print("Loading data...")
    from config import DATA_DIR
    import glob

    all_files = glob.glob(f"{DATA_DIR}/*.json")
    if len(all_files) == 0:
        print("ERROR: No data files found!")
        exit(1)

    # Simple train/val split (adjust as needed)
    np.random.seed(42)
    np.random.shuffle(all_files)
    split_idx = int(0.8 * len(all_files))
    train_files = all_files[:split_idx]
    val_files = all_files[split_idx:]

    # Load into DataFrames (placeholder - adjust to your data format)
    def load_json_files(file_list):
        import json
        data = []
        for f in file_list:
            with open(f, 'r') as fp:
                candidate_data = json.load(fp)
                for item in candidate_data:
                    data.append(item)
        return pd.DataFrame(data)

    train_df = load_json_files(train_files)
    val_df = load_json_files(val_files)

    print(f"Train: {len(train_df)} samples")
    print(f"Val: {len(val_df)} samples")

    # Train
    best_checkpoint = train_stage2(
        stage1_checkpoint_path=args.stage1_checkpoint,
        train_df=train_df,
        val_df=val_df,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        use_wandb=not args.no_wandb
    )

    print(f"\n✓ Training complete! Best checkpoint: {best_checkpoint}")
