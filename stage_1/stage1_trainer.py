"""
Stage 1 Trainer
Training loop for contrastive text-audio alignment
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import autocast, GradScaler
from transformers import get_cosine_schedule_with_warmup, AutoTokenizer, Wav2Vec2Processor
import wandb
import os
import sys
from tqdm import tqdm
import numpy as np
from pathlib import Path

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from stage_1.stage1_model import create_stage1_model, Stage1ContrastiveModel
from stage_1.stage1_dataloader import create_stage1_dataloaders
from stage_1.contrastive_loss import InfoNCELoss, HardNegativeInfoNCELoss
from config import STAGE1_CONFIG, DATA_DIR, MODEL_DIR, LOG_DIR


class Stage1Trainer:
    """
    Trainer for Stage 1: Contrastive Text-Audio Alignment
    """

    def __init__(self,
                 model: Stage1ContrastiveModel,
                 train_loader,
                 val_loader,
                 test_loader,
                 config: dict,
                 device: str = 'cuda'):
        """
        Args:
            model: Stage1ContrastiveModel instance
            train_loader: Training DataLoader
            val_loader: Validation DataLoader
            test_loader: Test DataLoader
            config: Configuration dictionary
            device: Device to train on
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.config = config
        self.device = device

        # Initialize loss
        if config.get('use_hard_negatives', True):
            self.criterion = HardNegativeInfoNCELoss(
                temperature=config['temperature'],
                hard_negative_weight=config.get('hard_negative_weight', 2.0)
            )
        else:
            self.criterion = InfoNCELoss(
                temperature=config['temperature']
            )

        # Initialize optimizer
        self.optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, self.model.parameters()),
            lr=config['learning_rate'],
            weight_decay=config['weight_decay']
        )

        # Initialize scheduler
        num_training_steps = len(train_loader) * config['epochs']
        num_warmup_steps = int(num_training_steps * config['warmup_ratio'])

        self.scheduler = get_cosine_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=num_training_steps
        )

        # Initialize GradScaler for mixed precision
        self.scaler = GradScaler()

        # Tracking
        self.best_val_loss = float('inf')
        self.best_val_acc = 0.0
        self.train_losses = []
        self.val_losses = []
        self.val_accuracies = []

    def train_epoch(self, epoch: int):
        """
        Train for one epoch

        Args:
            epoch: Current epoch number

        Returns:
            Average loss and metrics for the epoch
        """
        self.model.train()
        total_loss = 0.0
        total_acc_t2a = 0.0
        total_acc_a2t = 0.0
        num_batches = 0

        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch + 1}/{self.config['epochs']} [Train]")

        for batch_idx, batch in enumerate(pbar):
            # Move to device
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            audio = batch['audio'].to(self.device)
            scores = batch.get('scores', None)
            if scores is not None:
                scores = scores.to(self.device)

            # Forward pass with mixed precision
            with autocast():
                text_emb, audio_emb = self.model(input_ids, attention_mask, audio)

                # Compute loss
                if scores is not None and isinstance(self.criterion, HardNegativeInfoNCELoss):
                    loss, metrics = self.criterion(text_emb, audio_emb, scores)
                else:
                    loss, metrics = self.criterion(text_emb, audio_emb)

            # Backward pass
            self.optimizer.zero_grad()
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.scheduler.step()

            # Update metrics
            total_loss += loss.item()
            total_acc_t2a += metrics['acc_t2a']
            total_acc_a2t += metrics['acc_a2t']
            num_batches += 1

            # Update progress bar
            pbar.set_postfix({
                'loss': loss.item(),
                'acc_t2a': metrics['acc_t2a'],
                'acc_a2t': metrics['acc_a2t'],
                'lr': self.scheduler.get_last_lr()[0]
            })

            # Log to wandb
            if batch_idx % self.config.get('log_interval', 10) == 0:
                wandb.log({
                    'train/loss': loss.item(),
                    'train/acc_t2a': metrics['acc_t2a'],
                    'train/acc_a2t': metrics['acc_a2t'],
                    'train/acc': metrics['acc'],
                    'train/lr': self.scheduler.get_last_lr()[0],
                    'epoch': epoch
                })

        # Compute epoch averages
        avg_loss = total_loss / num_batches
        avg_acc_t2a = total_acc_t2a / num_batches
        avg_acc_a2t = total_acc_a2t / num_batches
        avg_acc = (avg_acc_t2a + avg_acc_a2t) / 2

        return {
            'loss': avg_loss,
            'acc_t2a': avg_acc_t2a,
            'acc_a2t': avg_acc_a2t,
            'acc': avg_acc
        }

    @torch.no_grad()
    def validate(self, epoch: int):
        """
        Validate the model

        Args:
            epoch: Current epoch number

        Returns:
            Average loss and metrics for validation
        """
        self.model.eval()
        total_loss = 0.0
        total_acc_t2a = 0.0
        total_acc_a2t = 0.0
        num_batches = 0

        pbar = tqdm(self.val_loader, desc=f"Epoch {epoch + 1}/{self.config['epochs']} [Val]")

        for batch in pbar:
            # Move to device
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            audio = batch['audio'].to(self.device)
            scores = batch.get('scores', None)
            if scores is not None:
                scores = scores.to(self.device)

            # Forward pass
            with autocast():
                text_emb, audio_emb = self.model(input_ids, attention_mask, audio)

                # Compute loss
                if scores is not None and isinstance(self.criterion, HardNegativeInfoNCELoss):
                    loss, metrics = self.criterion(text_emb, audio_emb, scores)
                else:
                    loss, metrics = self.criterion(text_emb, audio_emb)

            # Update metrics
            total_loss += loss.item()
            total_acc_t2a += metrics['acc_t2a']
            total_acc_a2t += metrics['acc_a2t']
            num_batches += 1

            # Update progress bar
            pbar.set_postfix({
                'loss': loss.item(),
                'acc_t2a': metrics['acc_t2a'],
                'acc_a2t': metrics['acc_a2t']
            })

        # Compute averages
        avg_loss = total_loss / num_batches
        avg_acc_t2a = total_acc_t2a / num_batches
        avg_acc_a2t = total_acc_a2t / num_batches
        avg_acc = (avg_acc_t2a + avg_acc_a2t) / 2

        return {
            'loss': avg_loss,
            'acc_t2a': avg_acc_t2a,
            'acc_a2t': avg_acc_a2t,
            'acc': avg_acc
        }

    def train(self):
        """
        Main training loop
        """
        print(f"\n{'='*60}")
        print(f"Starting Stage 1 Training")
        print(f"{'='*60}")
        print(f"Epochs: {self.config['epochs']}")
        print(f"Batch size: {self.config['batch_size']}")
        print(f"Learning rate: {self.config['learning_rate']}")
        print(f"Temperature: {self.config['temperature']}")
        print(f"{'='*60}\n")

        for epoch in range(self.config['epochs']):
            # Train
            train_metrics = self.train_epoch(epoch)
            self.train_losses.append(train_metrics['loss'])

            # Validate
            val_metrics = self.validate(epoch)
            self.val_losses.append(val_metrics['loss'])
            self.val_accuracies.append(val_metrics['acc'])

            # Print epoch summary
            print(f"\nEpoch {epoch + 1}/{self.config['epochs']} Summary:")
            print(f"  Train Loss: {train_metrics['loss']:.4f} | Train Acc: {train_metrics['acc']:.4f}")
            print(f"  Val Loss:   {val_metrics['loss']:.4f} | Val Acc:   {val_metrics['acc']:.4f}")

            # Log to wandb
            wandb.log({
                'epoch': epoch,
                'train/epoch_loss': train_metrics['loss'],
                'train/epoch_acc': train_metrics['acc'],
                'val/loss': val_metrics['loss'],
                'val/acc': val_metrics['acc'],
                'val/acc_t2a': val_metrics['acc_t2a'],
                'val/acc_a2t': val_metrics['acc_a2t']
            })

            # Save best model based on validation accuracy
            if val_metrics['acc'] > self.best_val_acc:
                self.best_val_acc = val_metrics['acc']
                self.best_val_loss = val_metrics['loss']

                # Save checkpoint
                save_path = os.path.join(MODEL_DIR, 'stage1_best.pth')
                self.model.save_checkpoint(
                    save_path,
                    epoch=epoch,
                    optimizer=self.optimizer,
                    loss=val_metrics['loss']
                )
                print(f"  ✓ Saved best model (Acc: {val_metrics['acc']:.4f})")

            # Save checkpoint every N epochs
            if (epoch + 1) % self.config.get('save_interval', 5) == 0:
                save_path = os.path.join(MODEL_DIR, f'stage1_epoch{epoch+1}.pth')
                self.model.save_checkpoint(
                    save_path,
                    epoch=epoch,
                    optimizer=self.optimizer,
                    loss=val_metrics['loss']
                )

        print(f"\n{'='*60}")
        print(f"Training Complete!")
        print(f"Best Val Acc: {self.best_val_acc:.4f}")
        print(f"Best Val Loss: {self.best_val_loss:.4f}")
        print(f"{'='*60}\n")


def train_stage1(config=None):
    """
    Main training function for Stage 1

    Args:
        config: Configuration dictionary (uses STAGE1_CONFIG if None)
    """
    if config is None:
        config = STAGE1_CONFIG

    # Set device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # Initialize wandb
    wandb.init(
        project=config['wandb_project'],
        name=config['wandb_name'],
        config=config
    )

    # Load tokenizer and audio processor
    print("\nLoading tokenizer and audio processor...")
    tokenizer = AutoTokenizer.from_pretrained('Qwen/Qwen2.5-0.5B-Instruct', trust_remote_code=True)
    audio_processor = Wav2Vec2Processor.from_pretrained("jonatasgrosman/wav2vec2-large-xlsr-53-english")

    # Create dataloaders
    print("\nCreating dataloaders...")
    train_csv = os.path.join(DATA_DIR, "train_data_grouped_by_candidateID.csv")
    val_csv = os.path.join(DATA_DIR, "val_data_grouped_by_candidateID.csv")
    test_csv = os.path.join(DATA_DIR, "test_data_grouped_by_candidateID.csv")

    train_loader, val_loader, test_loader = create_stage1_dataloaders(
        train_csv,
        val_csv,
        test_csv,
        tokenizer,
        audio_processor,
        criteria='grammar',
        batch_size=config['batch_size'],
        num_workers=8,
        hard_negative_margin=config.get('hard_negative_margin', 0.5)
    )

    # Create model
    print("\nCreating Stage 1 model...")
    model = create_stage1_model(
        model_name='Qwen/Qwen2.5-0.5B-Instruct',
        audio_encoder_id="jonatasgrosman/wav2vec2-large-xlsr-53-english",
        d_fuse=512,
        freeze_encoders=config.get('freeze_text_encoder', True),
        freeze_base_projections=config.get('train_projection_only', True)
    )

    # Create trainer
    print("\nInitializing trainer...")
    trainer = Stage1Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        config=config,
        device=device
    )

    # Train
    trainer.train()

    # Finish wandb
    wandb.finish()

    print("\n✅ Stage 1 training complete!")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Train Stage 1: Contrastive Alignment')
    parser.add_argument('--epochs', type=int, default=10, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=64, help='Batch size')
    parser.add_argument('--lr', type=float, default=5e-4, help='Learning rate')
    parser.add_argument('--temperature', type=float, default=0.07, help='Contrastive temperature')

    args = parser.parse_args()

    # Update config with command line args
    config = STAGE1_CONFIG.copy()
    config.update({
        'epochs': args.epochs,
        'batch_size': args.batch_size,
        'learning_rate': args.lr,
        'temperature': args.temperature
    })

    # Run training
    train_stage1(config)
