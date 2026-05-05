"""
Stage 1 Model Wrapper
Wraps the base model for contrastive learning
Freezes all layers except projection heads
"""

import torch
import torch.nn as nn
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from train_W2VAudio_bycandidates import ESLGradingModelByCandidatesWithAudio


class Stage1ContrastiveModel(nn.Module):
    """
    Model wrapper for Stage 1: Contrastive Text-Audio Alignment

    Freezes all model parameters except:
    - text_contrastive_proj
    - audio_contrastive_proj
    - (optionally) text_proj and audio_proj
    """

    def __init__(self,
                 base_model: ESLGradingModelByCandidatesWithAudio,
                 freeze_encoders: bool = True,
                 freeze_base_projections: bool = True,
                 freeze_adapters: bool = True,
                 freeze_fusion: bool = True):
        """
        Args:
            base_model: The base ESL grading model
            freeze_encoders: Whether to freeze text and audio encoders
            freeze_base_projections: Whether to freeze text_proj and audio_proj
            freeze_adapters: Whether to freeze adapter layers
            freeze_fusion: Whether to freeze fusion attention layers
        """
        super().__init__()
        self.base_model = base_model
        self.d_fuse = base_model.d_fuse

        # Freeze all parameters first
        for param in self.base_model.parameters():
            param.requires_grad = False

        # Selectively unfreeze based on arguments
        if not freeze_encoders:
            # Unfreeze encoders (usually keep frozen for Stage 1)
            for param in self.base_model.encoder.parameters():
                param.requires_grad = True
            for param in self.base_model.audio_encoder.parameters():
                param.requires_grad = True

        if not freeze_base_projections:
            # Unfreeze base projection layers
            for param in self.base_model.text_proj.parameters():
                param.requires_grad = True
            for param in self.base_model.text_norm.parameters():
                param.requires_grad = True
            for param in self.base_model.audio_proj.parameters():
                param.requires_grad = True
            for param in self.base_model.audio_norm.parameters():
                param.requires_grad = True

        if not freeze_adapters:
            # Unfreeze adapters
            for param in self.base_model.text_adapter.parameters():
                param.requires_grad = True
            for param in self.base_model.audio_adapter.parameters():
                param.requires_grad = True

        if not freeze_fusion:
            # Unfreeze fusion attention layers
            for param in self.base_model.text_self_attention.parameters():
                param.requires_grad = True
            for param in self.base_model.text_to_audio_attention.parameters():
                param.requires_grad = True
            for param in self.base_model.audio_to_text_attention.parameters():
                param.requires_grad = True

        # Always unfreeze contrastive projection heads (this is what we train in Stage 1)
        for param in self.base_model.text_contrastive_proj.parameters():
            param.requires_grad = True
        for param in self.base_model.audio_contrastive_proj.parameters():
            param.requires_grad = True

        # Print trainable parameters
        self._print_trainable_params()

    def _print_trainable_params(self):
        """Print number of trainable parameters"""
        total_params = sum(p.numel() for p in self.base_model.parameters())
        trainable_params = sum(p.numel() for p in self.base_model.parameters() if p.requires_grad)

        print(f"\n{'='*60}")
        print(f"Stage 1 Model Parameter Summary")
        print(f"{'='*60}")
        print(f"Total parameters:     {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,}")
        print(f"Frozen parameters:    {total_params - trainable_params:,}")
        print(f"Trainable ratio:      {100 * trainable_params / total_params:.2f}%")
        print(f"{'='*60}\n")

    def forward(self, input_ids, attention_mask, audio, audio_attention_mask=None):
        """
        Forward pass for contrastive learning

        Args:
            input_ids: [batch, seq_len]
            attention_mask: [batch, seq_len]
            audio: [batch, num_chunks, waveform_len]
            audio_attention_mask: [batch, num_chunks]

        Returns:
            text_embedding: [batch, d_fuse] - L2 normalized
            audio_embedding: [batch, d_fuse] - L2 normalized
        """
        # Get contrastive embeddings from base model
        text_embedding, audio_embedding = self.base_model.get_contrastive_embeddings(
            input_ids, attention_mask, audio, audio_attention_mask
        )

        return text_embedding, audio_embedding

    def save_checkpoint(self, path, epoch, optimizer, loss):
        """
        Save Stage 1 checkpoint

        Args:
            path: Save path
            epoch: Current epoch
            optimizer: Optimizer state
            loss: Current loss
        """
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.base_model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': loss,
            'stage': 1
        }
        torch.save(checkpoint, path)
        print(f"Saved Stage 1 checkpoint to {path}")

    @classmethod
    def load_checkpoint(cls, checkpoint_path, base_model=None, **kwargs):
        """
        Load Stage 1 checkpoint

        Args:
            checkpoint_path: Path to checkpoint
            base_model: Base model instance (if None, creates new one)
            **kwargs: Arguments for Stage1ContrastiveModel

        Returns:
            Stage1ContrastiveModel instance
        """
        checkpoint = torch.load(checkpoint_path, map_location='cpu')

        # Create base model if not provided
        if base_model is None:
            # Extract config from checkpoint if available
            config = checkpoint.get('config', {})
            base_model = ESLGradingModelByCandidatesWithAudio(
                model_name=config.get('model_name', 'Qwen/Qwen2.5-0.5B-Instruct'),
                pooling_dropout=config.get('pooling_dropout', 0.3),
                regression_dropout=config.get('regression_dropout', 0.5),
                avg_last_k=config.get('avg_last_k', 4),
                d_fuse=config.get('d_fuse', 512)
            )

        # Load state dict
        base_model.load_state_dict(checkpoint['model_state_dict'])

        # Create Stage1 model
        stage1_model = cls(base_model, **kwargs)

        print(f"Loaded Stage 1 checkpoint from {checkpoint_path} (Epoch {checkpoint.get('epoch', 'unknown')})")

        return stage1_model, checkpoint


def create_stage1_model(model_name='Qwen/Qwen2.5-0.5B-Instruct',
                       audio_encoder_id="jonatasgrosman/wav2vec2-large-xlsr-53-english",
                       d_fuse=512,
                       freeze_encoders=True,
                       freeze_base_projections=True) -> Stage1ContrastiveModel:
    """
    Factory function to create Stage 1 model

    Args:
        model_name: Text encoder name
        audio_encoder_id: Audio encoder name
        d_fuse: Fusion dimension
        freeze_encoders: Whether to freeze encoders
        freeze_base_projections: Whether to freeze base projections

    Returns:
        Stage1ContrastiveModel instance
    """
    # Create base model
    base_model = ESLGradingModelByCandidatesWithAudio(
        model_name=model_name,
        audio_encoder_id=audio_encoder_id,
        pooling_dropout=0.3,
        regression_dropout=0.5,
        avg_last_k=4,
        d_fuse=d_fuse
    )

    # Wrap in Stage1 model
    stage1_model = Stage1ContrastiveModel(
        base_model,
        freeze_encoders=freeze_encoders,
        freeze_base_projections=freeze_base_projections,
        freeze_adapters=True,
        freeze_fusion=True
    )

    return stage1_model


if __name__ == "__main__":
    print("=== Testing Stage 1 Model ===\n")

    # Create model
    print("Creating Stage 1 model...")
    model = create_stage1_model(
        d_fuse=512,
        freeze_encoders=True,
        freeze_base_projections=True
    )

    print("Model created successfully!")

    # Test forward pass
    print("\nTesting forward pass...")
    batch_size = 2
    seq_len = 100
    num_chunks = 10
    waveform_len = 480000  # 30 seconds at 16kHz

    # Create dummy inputs
    input_ids = torch.randint(0, 1000, (batch_size, seq_len))
    attention_mask = torch.ones(batch_size, seq_len)
    audio = torch.randn(batch_size, num_chunks, waveform_len)
    audio_mask = torch.ones(batch_size, num_chunks)

    # Forward pass
    with torch.no_grad():
        text_emb, audio_emb = model(input_ids, attention_mask, audio, audio_mask)

    print(f"Text embedding shape: {text_emb.shape}")  # [batch, d_fuse]
    print(f"Audio embedding shape: {audio_emb.shape}")  # [batch, d_fuse]

    # Check normalization
    text_norms = torch.norm(text_emb, p=2, dim=-1)
    audio_norms = torch.norm(audio_emb, p=2, dim=-1)
    print(f"Text embedding norms: {text_norms}")  # Should be ~1.0
    print(f"Audio embedding norms: {audio_norms}")  # Should be ~1.0

    # Test similarity
    similarity = (text_emb * audio_emb).sum(dim=-1)
    print(f"Cosine similarity (should be in [-1, 1]): {similarity}")

    print("\n✅ Stage 1 model tested successfully!")
