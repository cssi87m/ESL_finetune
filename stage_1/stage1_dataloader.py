"""
Stage 1 DataLoader
Creates DataLoader for contrastive learning
Handles positive/negative pair generation
"""

import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import ast
import sys
import os
from typing import List, Dict, Tuple

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from train_W2VAudio_bycandidates import (
    ESLDatasetByCandidatesWithAudio,
    get_collate_fn_bycandidates_with_audio,
    _process_audio_file
)


class Stage1ContrastiveDataset(ESLDatasetByCandidatesWithAudio):
    """
    Dataset for contrastive learning in Stage 1

    Inherits from ESLDatasetByCandidatesWithAudio but adds:
    - Score information for hard negative mining
    - Simple positive pair generation (text ↔ audio of same candidate)
    """

    def __init__(self,
                 dataframe,
                 criteria='grammar',
                 audio_processor=None,
                 remove_low_content=True,
                 num_chunks=10,
                 chunk_length_sec=30,
                 hard_negative_margin=0.5):
        """
        Args:
            hard_negative_margin: Score difference to consider as hard negative
        """
        super().__init__(
            dataframe,
            criteria,
            audio_processor,
            remove_low_content,
            num_chunks,
            chunk_length_sec
        )

        self.hard_negative_margin = hard_negative_margin

        # Build index for hard negative sampling
        self._build_hard_negative_index()

    def _build_hard_negative_index(self):
        """
        Build index for efficient hard negative sampling
        Groups candidates by similar scores
        """
        from collections import defaultdict

        self.score_index = defaultdict(list)

        for idx, score in enumerate(self.scores):
            # Round to nearest 0.5 for grouping
            rounded_score = round(score * 2) / 2
            self.score_index[rounded_score].append(idx)

        print(f"Built score index with {len(self.score_index)} score groups")

    def get_hard_negatives(self, idx: int, num_negatives: int = 3) -> List[int]:
        """
        Get indices of hard negatives (similar scores but different candidates)

        Args:
            idx: Current sample index
            num_negatives: Number of hard negatives to sample

        Returns:
            List of negative sample indices
        """
        current_score = self.scores[idx]
        rounded_score = round(current_score * 2) / 2

        # Collect candidates with similar scores
        similar_candidates = []
        for score_bucket in self.score_index.keys():
            if abs(score_bucket - rounded_score) <= self.hard_negative_margin:
                similar_candidates.extend(self.score_index[score_bucket])

        # Remove current index
        similar_candidates = [i for i in similar_candidates if i != idx]

        # Sample negatives
        if len(similar_candidates) >= num_negatives:
            negatives = np.random.choice(similar_candidates, size=num_negatives, replace=False).tolist()
        elif len(similar_candidates) > 0:
            negatives = similar_candidates
        else:
            # Fallback: sample random negatives
            all_indices = list(range(len(self)))
            all_indices.remove(idx)
            negatives = np.random.choice(all_indices, size=min(num_negatives, len(all_indices)), replace=False).tolist()

        return negatives

    def __getitem__(self, idx):
        """
        Get item with score information

        Returns:
            Dictionary with text, audio, score, etc.
        """
        item = super().__getitem__(idx)

        # Add score as float (not tensor) for easier use in collate
        item['score_value'] = float(self.scores[idx])

        return item


def get_stage1_collate_fn(tokenizer, max_length=8192):
    """
    Collate function for Stage 1 contrastive learning

    Similar to get_collate_fn_bycandidates_with_audio but also returns scores
    """
    base_collate = get_collate_fn_bycandidates_with_audio(tokenizer, max_length)

    def collate_fn(batch):
        # Use base collate function
        collated = base_collate(batch)

        # Add scores as a tensor
        if 'score_value' in batch[0]:
            scores = torch.tensor([item['score_value'] for item in batch], dtype=torch.float32)
            collated['scores'] = scores

        return collated

    return collate_fn


def create_stage1_dataloaders(
    train_csv: str,
    val_csv: str,
    test_csv: str,
    tokenizer,
    audio_processor,
    criteria: str = 'grammar',
    batch_size: int = 64,
    num_workers: int = 8,
    hard_negative_margin: float = 0.5
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create DataLoaders for Stage 1 training

    Args:
        train_csv: Path to training CSV
        val_csv: Path to validation CSV
        test_csv: Path to test CSV
        tokenizer: Tokenizer instance
        audio_processor: Audio processor instance
        criteria: Scoring criterion
        batch_size: Batch size
        num_workers: Number of data loading workers
        hard_negative_margin: Score margin for hard negatives

    Returns:
        (train_loader, val_loader, test_loader)
    """
    # Load dataframes
    train_df = pd.read_csv(train_csv)
    val_df = pd.read_csv(val_csv)
    test_df = pd.read_csv(test_csv)

    print(f"Train samples: {len(train_df)}")
    print(f"Val samples: {len(val_df)}")
    print(f"Test samples: {len(test_df)}")

    # Create datasets
    train_dataset = Stage1ContrastiveDataset(
        train_df,
        criteria=criteria,
        audio_processor=audio_processor,
        hard_negative_margin=hard_negative_margin
    )

    val_dataset = Stage1ContrastiveDataset(
        val_df,
        criteria=criteria,
        audio_processor=audio_processor,
        hard_negative_margin=hard_negative_margin
    )

    test_dataset = Stage1ContrastiveDataset(
        test_df,
        criteria=criteria,
        audio_processor=audio_processor,
        hard_negative_margin=hard_negative_margin
    )

    # Create collate function
    collate_fn = get_stage1_collate_fn(tokenizer, max_length=8192)

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,  # Important: shuffle for contrastive learning
        collate_fn=collate_fn,
        num_workers=num_workers,
        prefetch_factor=4,
        pin_memory=True,
        persistent_workers=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=num_workers,
        prefetch_factor=4,
        pin_memory=True,
        persistent_workers=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=num_workers,
        prefetch_factor=4,
        pin_memory=True,
        persistent_workers=True
    )

    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    print("=== Testing Stage 1 DataLoader ===\n")

    from transformers import AutoTokenizer, Wav2Vec2Processor

    # Paths (adjust these to your actual paths)
    train_csv = "/home/user06/data/Speaking_VSTEP/Label/data_groupby_candidateID/train_data_grouped_by_candidateID.csv"
    val_csv = "/home/user06/data/Speaking_VSTEP/Label/data_groupby_candidateID/val_data_grouped_by_candidateID.csv"
    test_csv = "/home/user06/data/Speaking_VSTEP/Label/data_groupby_candidateID/test_data_grouped_by_candidateID.csv"

    # Check if files exist
    if not all(os.path.exists(p) for p in [train_csv, val_csv, test_csv]):
        print("⚠️ Data files not found. Skipping test.")
        print("Please update the paths in the test section.")
    else:
        try:
            # Initialize tokenizer and processor
            print("Loading tokenizer and audio processor...")
            tokenizer = AutoTokenizer.from_pretrained('Qwen/Qwen2.5-0.5B-Instruct', trust_remote_code=True)
            audio_processor = Wav2Vec2Processor.from_pretrained("jonatasgrosman/wav2vec2-large-xlsr-53-english")

            # Create dataloaders
            print("\nCreating dataloaders...")
            train_loader, val_loader, test_loader = create_stage1_dataloaders(
                train_csv,
                val_csv,
                test_csv,
                tokenizer,
                audio_processor,
                criteria='grammar',
                batch_size=4,  # Small batch for testing
                num_workers=2
            )

            # Test one batch
            print("\nTesting one batch from train loader...")
            batch = next(iter(train_loader))

            print(f"Batch keys: {batch.keys()}")
            print(f"Input IDs shape: {batch['input_ids'].shape}")
            print(f"Attention mask shape: {batch['attention_mask'].shape}")
            print(f"Audio shape: {batch['audio'].shape}")
            print(f"Scores shape: {batch['scores'].shape}")
            print(f"Scores: {batch['scores']}")

            print("\n✅ Stage 1 dataloader tested successfully!")

        except Exception as e:
            print(f"❌ Test failed: {e}")
            print("This is expected if data files are not available.")
