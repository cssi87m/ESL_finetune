"""
Stage 3: Full Fine-Tuning Model
"""

import torch
import torch.nn as nn
import sys
sys.path.append('/home/user06/sondinh2')

from stage_2.stage2_model import Stage2OrdinalModel
from config import MODEL_CONFIG, STAGE3_CONFIG


class Stage3FullModel(nn.Module):
    """
    Stage 3: Full Fine-Tuning Model

    Unfreezes all layers and performs end-to-end training with multi-task loss.
    """

    def __init__(self, stage2_model=None):
        """
        Args:
            stage2_model: Pretrained Stage2OrdinalModel
        """
        super().__init__()

        if stage2_model is None:
            raise ValueError("stage2_model must be provided")

        # Use Stage 2 model as base
        self.stage2_model = stage2_model

        # Unfreeze all parameters
        self._unfreeze_all()

    def _unfreeze_all(self):
        """Unfreeze all parameters for full fine-tuning"""
        for param in self.parameters():
            param.requires_grad = True

        print("✓ All parameters unfrozen for full fine-tuning")

    def forward(self,
                text_input_ids,
                text_attention_mask,
                audio_features,
                audio_attention_mask=None,
                return_embeddings=False):
        """
        Forward pass

        Args:
            text_input_ids: [batch, seq_len]
            text_attention_mask: [batch, seq_len]
            audio_features: [batch, num_chunks, audio_dim]
            audio_attention_mask: [batch, num_chunks]
            return_embeddings: Whether to return contrastive embeddings

        Returns:
            ordinal_logits: [batch, 20]
            class_logits: [batch, 21]
            predictions: [batch]
            fused_features: [batch, d_fuse]
            text_embeddings: [batch, d_fuse] (if return_embeddings=True)
            audio_embeddings: [batch, d_fuse] (if return_embeddings=True)
        """
        # Get outputs from Stage 2 model (full mode, not curriculum)
        ordinal_logits, class_logits, predictions, fused_features = self.stage2_model(
            text_input_ids,
            text_attention_mask,
            audio_features,
            audio_attention_mask,
            use_curriculum=False  # Always use full 21 bins in Stage 3
        )

        if return_embeddings:
            # Get contrastive embeddings for alignment loss
            text_embeddings, audio_embeddings = self.stage2_model.base_model.get_contrastive_embeddings(
                text_input_ids,
                text_attention_mask,
                audio_features,
                audio_attention_mask
            )

            return (ordinal_logits, class_logits, predictions, fused_features,
                    text_embeddings, audio_embeddings)
        else:
            return ordinal_logits, class_logits, predictions, fused_features

    def get_num_trainable_params(self):
        """Count trainable parameters"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def print_parameter_summary(self):
        """Print parameter summary"""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = self.get_num_trainable_params()

        print("\n" + "="*60)
        print("Stage 3 Model Parameter Summary")
        print("="*60)
        print(f"Total parameters: {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,}")
        print(f"Trainable ratio: {100 * trainable_params / total_params:.2f}%")
        print("="*60 + "\n")

    @staticmethod
    def load_from_stage2(stage2_checkpoint_path):
        """
        Load model from Stage 2 checkpoint

        Args:
            stage2_checkpoint_path: Path to Stage 2 checkpoint

        Returns:
            model: Stage3FullModel
            checkpoint: Original checkpoint dict
        """
        # Load Stage 2 model
        stage2_model, checkpoint = Stage2OrdinalModel.load_checkpoint(stage2_checkpoint_path)

        # Create Stage 3 model
        model = Stage3FullModel(stage2_model=stage2_model)

        print(f"✓ Loaded Stage 2 checkpoint from {stage2_checkpoint_path}")
        print(f"  Epoch: {checkpoint.get('epoch', 'N/A')}")
        print(f"  Val F1: {checkpoint.get('val_f1', 'N/A')}")

        return model, checkpoint

    def save_checkpoint(self, path, epoch, optimizer, scheduler, **kwargs):
        """Save checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
            **kwargs
        }
        torch.save(checkpoint, path)
        print(f"✓ Checkpoint saved to {path}")

    @staticmethod
    def load_checkpoint(checkpoint_path):
        """Load Stage 3 checkpoint"""
        checkpoint = torch.load(checkpoint_path, map_location='cpu')

        # Need to reconstruct Stage 2 model first
        # This is a bit tricky - we need the Stage 2 architecture
        from stage_2.stage2_model import Stage2OrdinalModel
        stage2_model = Stage2OrdinalModel(
            num_classes=STAGE3_CONFIG['num_classes'],
            num_curriculum_levels=5,
            d_fuse=MODEL_CONFIG['d_fuse'],
            freeze_encoders=False
        )

        # Create Stage 3 model
        model = Stage3FullModel(stage2_model=stage2_model)

        # Load state dict
        model.load_state_dict(checkpoint['model_state_dict'])

        print(f"✓ Loaded Stage 3 checkpoint from {checkpoint_path}")
        print(f"  Epoch: {checkpoint.get('epoch', 'N/A')}")

        return model, checkpoint


def create_stage3_model(stage2_checkpoint_path):
    """
    Convenience function to create Stage 3 model

    Args:
        stage2_checkpoint_path: Path to Stage 2 checkpoint

    Returns:
        model: Stage3FullModel
    """
    model, _ = Stage3FullModel.load_from_stage2(stage2_checkpoint_path)
    model.print_parameter_summary()
    return model


if __name__ == "__main__":
    print("=== Testing Stage 3 Model ===\n")

    # For testing, we need to create a Stage 2 model first
    print("1. Creating Stage 2 model for testing...")
    from stage_2.stage2_model import Stage2OrdinalModel

    stage2_model = Stage2OrdinalModel(
        num_classes=21,
        num_curriculum_levels=5,
        d_fuse=512,
        freeze_encoders=False
    )

    # Create Stage 3 model
    print("\n2. Creating Stage 3 model...")
    stage3_model = Stage3FullModel(stage2_model=stage2_model)
    stage3_model.print_parameter_summary()

    # Test forward pass
    print("\n3. Testing forward pass...")
    batch_size = 4
    text_input_ids = torch.randint(0, 30000, (batch_size, 128))
    text_attention_mask = torch.ones(batch_size, 128)
    audio_features = torch.randn(batch_size, 10, 1024)
    audio_attention_mask = torch.ones(batch_size, 10)

    # Without embeddings
    ord_logits, cls_logits, preds, fused = stage3_model(
        text_input_ids,
        text_attention_mask,
        audio_features,
        audio_attention_mask,
        return_embeddings=False
    )
    print(f"   Ordinal logits: {ord_logits.shape}")  # [4, 20]
    print(f"   Class logits: {cls_logits.shape}")    # [4, 21]
    print(f"   Predictions: {preds.shape}")          # [4]
    print(f"   Fused features: {fused.shape}")       # [4, 512]

    # With embeddings
    print("\n4. Testing with embeddings...")
    ord_logits, cls_logits, preds, fused, text_emb, audio_emb = stage3_model(
        text_input_ids,
        text_attention_mask,
        audio_features,
        audio_attention_mask,
        return_embeddings=True
    )
    print(f"   Text embeddings: {text_emb.shape}")   # [4, 512]
    print(f"   Audio embeddings: {audio_emb.shape}") # [4, 512]

    # Test save/load
    print("\n5. Testing checkpoint save/load...")
    import tempfile
    import os

    with tempfile.TemporaryDirectory() as tmpdir:
        # Save
        path = os.path.join(tmpdir, 'test.pth')
        optimizer = torch.optim.AdamW(stage3_model.parameters(), lr=1e-4)
        stage3_model.save_checkpoint(path, epoch=10, optimizer=optimizer, test_metric=0.90)

        # Load
        loaded_model, checkpoint = Stage3FullModel.load_checkpoint(path)
        print(f"   Loaded epoch: {checkpoint['epoch']}")
        print(f"   Loaded metric: {checkpoint['test_metric']}")

    print("\n✅ All Stage 3 model tests passed!")
