"""
Stage 2: Ordinal Regression Model
"""

import torch
import torch.nn as nn
import sys
sys.path.append('/home/user06/sondinh2')

from train_W2VAudio_bycandidates import ESLGradingModelByCandidatesWithAudio
from config import MODEL_CONFIG, STAGE2_CONFIG


class Stage2OrdinalModel(nn.Module):
    """
    Stage 2 Model with Ordinal Regression

    Adds ordinal regression and classification heads on top of Stage 1 aligned model.
    Supports curriculum learning: start with 5 levels, gradually move to 21 bins.
    """

    def __init__(self,
                 base_model=None,
                 num_classes=21,
                 num_curriculum_levels=5,
                 d_fuse=512,
                 freeze_encoders=True):
        """
        Args:
            base_model: Pretrained model from Stage 1
            num_classes: Final number of classes (21 for 0.0-10.0 with 0.5 step)
            num_curriculum_levels: Number of levels for curriculum learning (5)
            d_fuse: Fusion dimension
            freeze_encoders: Whether to freeze text and audio encoders
        """
        super().__init__()

        # Base model from Stage 1
        if base_model is None:
            self.base_model = ESLGradingModelByCandidatesWithAudio(
                model_name=MODEL_CONFIG['text_encoder'],
                d_fuse=d_fuse
            )
        else:
            self.base_model = base_model

        self.num_classes = num_classes
        self.num_curriculum_levels = num_curriculum_levels
        self.d_fuse = d_fuse

        # Ordinal regression head (cumulative link model)
        # Predicts P(Y <= k) for each threshold k
        # For 21 classes, we have 20 thresholds
        self.ordinal_head = nn.Sequential(
            nn.Linear(d_fuse, d_fuse // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(d_fuse // 2, num_classes - 1)
        )

        # Classification head for focal loss (standard multi-class)
        self.class_head = nn.Sequential(
            nn.Linear(d_fuse, d_fuse // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(d_fuse // 2, num_classes)
        )

        # Curriculum learning heads (5 levels)
        self.curriculum_ordinal_head = nn.Sequential(
            nn.Linear(d_fuse, d_fuse // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(d_fuse // 2, num_curriculum_levels - 1)
        )

        self.curriculum_class_head = nn.Sequential(
            nn.Linear(d_fuse, d_fuse // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(d_fuse // 2, num_curriculum_levels)
        )

        # Freeze encoders if needed
        if freeze_encoders:
            self._freeze_encoders()

    def _freeze_encoders(self):
        """Freeze text and audio encoders"""
        # Freeze text encoder
        for param in self.base_model.text_encoder.parameters():
            param.requires_grad = False

        # Freeze audio encoder
        for param in self.base_model.audio_encoder.parameters():
            param.requires_grad = False

        print("✓ Encoders frozen (only fusion + heads trainable)")

    def forward(self,
                text_input_ids,
                text_attention_mask,
                audio_features,
                audio_attention_mask=None,
                use_curriculum=False):
        """
        Forward pass

        Args:
            text_input_ids: [batch, seq_len]
            text_attention_mask: [batch, seq_len]
            audio_features: [batch, num_chunks, audio_dim]
            audio_attention_mask: [batch, num_chunks]
            use_curriculum: Whether to use curriculum heads (5 levels) or full heads (21 bins)

        Returns:
            ordinal_logits: [batch, num_thresholds]
            class_logits: [batch, num_classes]
            predictions: [batch] predicted scores
            fused_features: [batch, d_fuse] for regularization
        """
        # Get fused features from base model
        _, fused_features = self.base_model(
            text_input_ids=text_input_ids,
            text_attention_mask=text_attention_mask,
            audio_features=audio_features,
            audio_attention_mask=audio_attention_mask
        )

        # Choose heads based on curriculum stage
        if use_curriculum:
            ordinal_logits = self.curriculum_ordinal_head(fused_features)
            class_logits = self.curriculum_class_head(fused_features)
        else:
            ordinal_logits = self.ordinal_head(fused_features)
            class_logits = self.class_head(fused_features)

        # Get predictions from ordinal logits
        # P(Y <= k) = sigmoid(logit_k)
        # P(Y = k) = P(Y <= k) - P(Y <= k-1)
        cumulative_probs = torch.sigmoid(ordinal_logits)

        # Pad with 0 at start and 1 at end
        batch_size = cumulative_probs.size(0)
        padded_probs = torch.cat([
            torch.zeros(batch_size, 1, device=cumulative_probs.device),
            cumulative_probs,
            torch.ones(batch_size, 1, device=cumulative_probs.device)
        ], dim=1)

        # Class probabilities
        class_probs = padded_probs[:, 1:] - padded_probs[:, :-1]

        # Expected value prediction
        if use_curriculum:
            # Map 5 levels to scores: 0, 2.5, 5.0, 7.5, 10.0
            class_values = torch.linspace(0, 10, self.num_curriculum_levels, device=class_probs.device)
        else:
            # Map 21 bins to scores: 0.0, 0.5, 1.0, ..., 10.0
            class_values = torch.linspace(0, 10, self.num_classes, device=class_probs.device)

        predictions = (class_probs * class_values).sum(dim=1)

        return ordinal_logits, class_logits, predictions, fused_features

    def get_num_trainable_params(self):
        """Count trainable parameters"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def print_parameter_summary(self):
        """Print parameter summary"""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = self.get_num_trainable_params()

        print("\n" + "="*60)
        print("Stage 2 Model Parameter Summary")
        print("="*60)
        print(f"Total parameters: {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,}")
        print(f"Frozen parameters: {total_params - trainable_params:,}")
        print(f"Trainable ratio: {100 * trainable_params / total_params:.2f}%")
        print("="*60 + "\n")

    @staticmethod
    def load_from_stage1(stage1_checkpoint_path, freeze_encoders=True):
        """
        Load model from Stage 1 checkpoint

        Args:
            stage1_checkpoint_path: Path to Stage 1 checkpoint
            freeze_encoders: Whether to freeze encoders

        Returns:
            model: Stage2OrdinalModel
            checkpoint: Original checkpoint dict
        """
        # Load checkpoint
        checkpoint = torch.load(stage1_checkpoint_path, map_location='cpu')

        # Create base model
        base_model = ESLGradingModelByCandidatesWithAudio(
            model_name=MODEL_CONFIG['text_encoder'],
            d_fuse=MODEL_CONFIG['d_fuse']
        )

        # Load state dict (remove 'base_model.' prefix if present)
        state_dict = checkpoint.get('model_state_dict', checkpoint)
        new_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith('base_model.'):
                new_state_dict[k.replace('base_model.', '')] = v
            else:
                new_state_dict[k] = v

        base_model.load_state_dict(new_state_dict, strict=False)

        # Create Stage 2 model
        model = Stage2OrdinalModel(
            base_model=base_model,
            num_classes=STAGE2_CONFIG['num_classes'],
            num_curriculum_levels=STAGE2_CONFIG['num_curriculum_levels'],
            d_fuse=MODEL_CONFIG['d_fuse'],
            freeze_encoders=freeze_encoders
        )

        print(f"✓ Loaded Stage 1 checkpoint from {stage1_checkpoint_path}")
        print(f"  Epoch: {checkpoint.get('epoch', 'N/A')}")
        print(f"  Loss: {checkpoint.get('loss', 'N/A')}")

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
        """Load Stage 2 checkpoint"""
        checkpoint = torch.load(checkpoint_path, map_location='cpu')

        model = Stage2OrdinalModel(
            num_classes=STAGE2_CONFIG['num_classes'],
            num_curriculum_levels=STAGE2_CONFIG['num_curriculum_levels'],
            d_fuse=MODEL_CONFIG['d_fuse'],
            freeze_encoders=True
        )

        model.load_state_dict(checkpoint['model_state_dict'])

        print(f"✓ Loaded Stage 2 checkpoint from {checkpoint_path}")
        print(f"  Epoch: {checkpoint.get('epoch', 'N/A')}")

        return model, checkpoint


def create_stage2_model(stage1_checkpoint_path=None, freeze_encoders=True):
    """
    Convenience function to create Stage 2 model

    Args:
        stage1_checkpoint_path: Path to Stage 1 checkpoint (if None, random init)
        freeze_encoders: Whether to freeze encoders

    Returns:
        model: Stage2OrdinalModel
    """
    if stage1_checkpoint_path:
        model, _ = Stage2OrdinalModel.load_from_stage1(
            stage1_checkpoint_path,
            freeze_encoders=freeze_encoders
        )
    else:
        model = Stage2OrdinalModel(
            num_classes=STAGE2_CONFIG['num_classes'],
            num_curriculum_levels=STAGE2_CONFIG['num_curriculum_levels'],
            d_fuse=MODEL_CONFIG['d_fuse'],
            freeze_encoders=freeze_encoders
        )

    model.print_parameter_summary()
    return model


if __name__ == "__main__":
    print("=== Testing Stage 2 Model ===\n")

    # Create model
    print("1. Creating Stage 2 model...")
    model = create_stage2_model(freeze_encoders=True)

    # Fake inputs
    batch_size = 4
    text_input_ids = torch.randint(0, 30000, (batch_size, 128))
    text_attention_mask = torch.ones(batch_size, 128)
    audio_features = torch.randn(batch_size, 10, 1024)
    audio_attention_mask = torch.ones(batch_size, 10)

    # Test curriculum mode
    print("\n2. Testing curriculum mode (5 levels)...")
    ord_logits, cls_logits, preds, fused = model(
        text_input_ids,
        text_attention_mask,
        audio_features,
        audio_attention_mask,
        use_curriculum=True
    )
    print(f"   Ordinal logits: {ord_logits.shape}")  # [4, 4]
    print(f"   Class logits: {cls_logits.shape}")    # [4, 5]
    print(f"   Predictions: {preds.shape}")          # [4]
    print(f"   Sample prediction: {preds[0].item():.2f}")

    # Test full mode
    print("\n3. Testing full mode (21 bins)...")
    ord_logits, cls_logits, preds, fused = model(
        text_input_ids,
        text_attention_mask,
        audio_features,
        audio_attention_mask,
        use_curriculum=False
    )
    print(f"   Ordinal logits: {ord_logits.shape}")  # [4, 20]
    print(f"   Class logits: {cls_logits.shape}")    # [4, 21]
    print(f"   Predictions: {preds.shape}")          # [4]
    print(f"   Sample prediction: {preds[0].item():.2f}")

    # Test save/load
    print("\n4. Testing checkpoint save/load...")
    import tempfile
    import os

    with tempfile.TemporaryDirectory() as tmpdir:
        # Save
        path = os.path.join(tmpdir, 'test.pth')
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        model.save_checkpoint(path, epoch=5, optimizer=optimizer, test_metric=0.85)

        # Load
        loaded_model, checkpoint = Stage2OrdinalModel.load_checkpoint(path)
        print(f"   Loaded epoch: {checkpoint['epoch']}")
        print(f"   Loaded metric: {checkpoint['test_metric']}")

    print("\n✅ All Stage 2 model tests passed!")
