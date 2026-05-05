"""
Stage 2: Ordinal Regression Dataloader with Curriculum Learning
"""

import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import sys
sys.path.append('/home/user06/sondinh2')

from config import DATA_DIR, STAGE2_CONFIG, AUDIO_CONFIG, AUGMENTATION_CONFIG
from utils.audio_processor import AudioProcessor
from utils.text_processor import format_text_with_context
from utils.augmentation import TextAugmenter, AudioAugmenter
from transformers import AutoTokenizer


def score_to_bin(score, num_bins=21):
    """
    Convert continuous score to bin index

    Args:
        score: Score in [0, 10]
        num_bins: Number of bins (21 for 0.5 step, 5 for curriculum)

    Returns:
        bin_index: Integer in [0, num_bins-1]
    """
    # Clamp to valid range
    score = np.clip(score, 0.0, 10.0)

    # For 21 bins: 0→0, 0.5→1, ..., 10.0→20
    # For 5 bins: 0-2→0, 2-4→1, 4-6→2, 6-8→3, 8-10→4
    if num_bins == 21:
        bin_idx = int(np.round(score * 2))
    elif num_bins == 5:
        bin_idx = min(int(score / 2.5), 4)
    else:
        # General case
        bin_idx = int(score / 10.0 * (num_bins - 1))

    return np.clip(bin_idx, 0, num_bins - 1)


def bin_to_score(bin_index, num_bins=21):
    """
    Convert bin index to score

    Args:
        bin_index: Integer in [0, num_bins-1]
        num_bins: Number of bins

    Returns:
        score: Score in [0, 10]
    """
    if num_bins == 21:
        return bin_index * 0.5
    elif num_bins == 5:
        return bin_index * 2.5
    else:
        return bin_index / (num_bins - 1) * 10.0


class Stage2OrdinalDataset(Dataset):
    """
    Dataset for Stage 2 Ordinal Regression with Curriculum Learning

    Supports:
    - Curriculum learning: start with 5 levels, gradually move to 21 bins
    - Data augmentation
    - Audio caching
    """

    def __init__(self,
                 df,
                 tokenizer,
                 audio_processor,
                 use_curriculum=False,
                 augment=False,
                 max_length=128):
        """
        Args:
            df: DataFrame with columns ['text', 'audio_path', 'score']
            tokenizer: Text tokenizer
            audio_processor: AudioProcessor instance
            use_curriculum: Whether to use curriculum learning (5 levels)
            augment: Whether to apply data augmentation
            max_length: Max text sequence length
        """
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.audio_processor = audio_processor
        self.use_curriculum = use_curriculum
        self.augment = augment
        self.max_length = max_length

        # Number of bins
        self.num_bins = STAGE2_CONFIG['num_curriculum_levels'] if use_curriculum else STAGE2_CONFIG['num_classes']

        # Augmenters
        if augment:
            self.text_augmenter = TextAugmenter(
                aug_prob=AUGMENTATION_CONFIG['text']['prob'],
                synonym_ratio=AUGMENTATION_CONFIG['text']['synonym_ratio'],
                delete_ratio=AUGMENTATION_CONFIG['text']['delete_ratio'],
                swap_ratio=AUGMENTATION_CONFIG['text']['swap_ratio']
            )
            self.audio_augmenter = AudioAugmenter(
                aug_prob=AUGMENTATION_CONFIG['audio']['prob'],
                speed_range=AUGMENTATION_CONFIG['audio']['speed_range'],
                noise_std=AUGMENTATION_CONFIG['audio']['noise_std'],
                time_mask_ratio=AUGMENTATION_CONFIG['audio']['time_mask_ratio']
            )
        else:
            self.text_augmenter = None
            self.audio_augmenter = None

        print(f"Stage2OrdinalDataset: {len(self.df)} samples")
        print(f"  Curriculum mode: {use_curriculum} ({self.num_bins} bins)")
        print(f"  Augmentation: {augment}")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        # Text
        text = row['text']
        if self.augment and self.text_augmenter:
            text = self.text_augmenter(text)

        # Format text
        question_type = row.get('question_type', 'unknown')
        formatted_text = format_text_with_context(text, question_type)

        # Tokenize
        text_encoding = self.tokenizer(
            formatted_text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        # Audio
        audio_path = row['audio_path']
        audio_tensor, audio_mask = self.audio_processor.process_audio_file(
            audio_path,
            return_tensor=True
        )

        # Apply audio augmentation
        if self.augment and self.audio_augmenter:
            audio_tensor = self.audio_augmenter(audio_tensor)

        # Score and bin
        score = float(row['score'])
        bin_idx = score_to_bin(score, self.num_bins)

        return {
            'text_input_ids': text_encoding['input_ids'].squeeze(0),
            'text_attention_mask': text_encoding['attention_mask'].squeeze(0),
            'audio_features': audio_tensor,
            'audio_attention_mask': audio_mask,
            'score': torch.tensor(score, dtype=torch.float32),
            'bin_index': torch.tensor(bin_idx, dtype=torch.long),
            'candidate_id': row.get('candidate_id', 'unknown')
        }

    def switch_to_curriculum(self):
        """Switch to curriculum mode (5 levels)"""
        self.use_curriculum = True
        self.num_bins = STAGE2_CONFIG['num_curriculum_levels']
        print(f"✓ Switched to curriculum mode ({self.num_bins} levels)")

    def switch_to_full(self):
        """Switch to full mode (21 bins)"""
        self.use_curriculum = False
        self.num_bins = STAGE2_CONFIG['num_classes']
        print(f"✓ Switched to full mode ({self.num_bins} bins)")


def stage2_collate_fn(batch):
    """
    Collate function for Stage 2 dataloader

    Args:
        batch: List of samples from dataset

    Returns:
        Batched tensors
    """
    return {
        'text_input_ids': torch.stack([x['text_input_ids'] for x in batch]),
        'text_attention_mask': torch.stack([x['text_attention_mask'] for x in batch]),
        'audio_features': torch.stack([x['audio_features'] for x in batch]),
        'audio_attention_mask': torch.stack([x['audio_attention_mask'] for x in batch]),
        'scores': torch.stack([x['score'] for x in batch]),
        'bin_indices': torch.stack([x['bin_index'] for x in batch]),
        'candidate_ids': [x['candidate_id'] for x in batch]
    }


def create_stage2_dataloaders(train_df,
                               val_df,
                               test_df=None,
                               batch_size=None,
                               use_curriculum=False,
                               augment_train=True):
    """
    Create Stage 2 dataloaders

    Args:
        train_df: Training DataFrame
        val_df: Validation DataFrame
        test_df: Test DataFrame (optional)
        batch_size: Batch size (if None, use config)
        use_curriculum: Whether to use curriculum learning
        augment_train: Whether to augment training data

    Returns:
        train_loader, val_loader, test_loader (if test_df provided)
    """
    if batch_size is None:
        batch_size = STAGE2_CONFIG['batch_size']

    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        'Qwen/Qwen2.5-0.5B-Instruct',
        trust_remote_code=True
    )

    # Audio processor
    audio_processor = AudioProcessor(
        num_chunks=AUDIO_CONFIG['num_chunks'],
        chunk_length=AUDIO_CONFIG['chunk_length'],
        sr=AUDIO_CONFIG['sample_rate'],
        use_cache=AUDIO_CONFIG['use_cache']
    )

    # Datasets
    train_dataset = Stage2OrdinalDataset(
        train_df,
        tokenizer,
        audio_processor,
        use_curriculum=use_curriculum,
        augment=augment_train
    )

    val_dataset = Stage2OrdinalDataset(
        val_df,
        tokenizer,
        audio_processor,
        use_curriculum=use_curriculum,
        augment=False
    )

    # Dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        collate_fn=stage2_collate_fn,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        collate_fn=stage2_collate_fn,
        pin_memory=True
    )

    loaders = {'train': train_loader, 'val': val_loader}

    if test_df is not None:
        test_dataset = Stage2OrdinalDataset(
            test_df,
            tokenizer,
            audio_processor,
            use_curriculum=use_curriculum,
            augment=False
        )

        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=4,
            collate_fn=stage2_collate_fn,
            pin_memory=True
        )

        loaders['test'] = test_loader

    print(f"\n✓ Created Stage 2 dataloaders:")
    print(f"  Train: {len(train_loader)} batches ({len(train_dataset)} samples)")
    print(f"  Val: {len(val_loader)} batches ({len(val_dataset)} samples)")
    if test_df is not None:
        print(f"  Test: {len(test_loader)} batches ({len(test_dataset)} samples)")

    return loaders


if __name__ == "__main__":
    print("=== Testing Stage 2 Dataloader ===\n")

    # Create fake data
    fake_data = {
        'text': [
            "This is a test answer about environmental protection.",
            "I think technology is very important for education.",
            "My favorite hobby is playing sports and reading books."
        ] * 10,
        'audio_path': ['/fake/path/audio1.wav'] * 30,  # Will fail but that's ok for structure test
        'score': [3.5, 5.0, 7.5] * 10,
        'candidate_id': ['cand_' + str(i % 3) for i in range(30)],
        'question_type': ['personal', 'opinion', 'description'] * 10
    }

    df = pd.DataFrame(fake_data)
    train_df = df[:20]
    val_df = df[20:]

    print("1. Testing score binning...")
    for score in [0.0, 2.5, 5.0, 7.5, 10.0]:
        bin_21 = score_to_bin(score, 21)
        bin_5 = score_to_bin(score, 5)
        print(f"   Score {score:.1f} → 21-bin: {bin_21}, 5-bin: {bin_5}")

    print("\n2. Testing dataset creation...")
    tokenizer = AutoTokenizer.from_pretrained(
        'Qwen/Qwen2.5-0.5B-Instruct',
        trust_remote_code=True
    )
    audio_processor = AudioProcessor(num_chunks=10)

    # Curriculum dataset
    dataset_curr = Stage2OrdinalDataset(
        train_df,
        tokenizer,
        audio_processor,
        use_curriculum=True,
        augment=False
    )
    print(f"\n   Curriculum dataset: {len(dataset_curr)} samples, {dataset_curr.num_bins} bins")

    # Full dataset
    dataset_full = Stage2OrdinalDataset(
        train_df,
        tokenizer,
        audio_processor,
        use_curriculum=False,
        augment=False
    )
    print(f"   Full dataset: {len(dataset_full)} samples, {dataset_full.num_bins} bins")

    print("\n3. Testing mode switching...")
    dataset_full.switch_to_curriculum()
    print(f"   After switch: {dataset_full.num_bins} bins")
    dataset_full.switch_to_full()
    print(f"   After switch back: {dataset_full.num_bins} bins")

    print("\n4. Testing sample access (will fail on audio, but structure is OK)...")
    try:
        sample = dataset_full[0]
        print(f"   ✓ Sample keys: {list(sample.keys())}")
        print(f"   ✓ Text input shape: {sample['text_input_ids'].shape}")
        print(f"   ✓ Score: {sample['score'].item():.2f}")
        print(f"   ✓ Bin index: {sample['bin_index'].item()}")
    except Exception as e:
        print(f"   Expected error (fake audio path): {e}")

    print("\n✅ Stage 2 dataloader structure tests passed!")
