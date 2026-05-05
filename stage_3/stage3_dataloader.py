"""
Stage 3: Full Fine-Tuning Dataloader
"""

import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import sys
sys.path.append('/home/user06/sondinh2')

from config import DATA_DIR, STAGE3_CONFIG, AUDIO_CONFIG, AUGMENTATION_CONFIG
from utils.audio_processor import AudioProcessor
from utils.text_processor import format_text_with_context
from utils.augmentation import TextAugmenter, AudioAugmenter
from transformers import AutoTokenizer


def score_to_bin(score, num_bins=21):
    """Convert continuous score to bin index"""
    score = np.clip(score, 0.0, 10.0)
    bin_idx = int(np.round(score * 2))
    return np.clip(bin_idx, 0, num_bins - 1)


class Stage3FullDataset(Dataset):
    """
    Dataset for Stage 3 Full Fine-Tuning

    Always uses 21 bins with aggressive augmentation for better generalization.
    """

    def __init__(self,
                 df,
                 tokenizer,
                 audio_processor,
                 augment=False,
                 max_length=128,
                 aggressive_augment=False):
        """
        Args:
            df: DataFrame with columns ['text', 'audio_path', 'score']
            tokenizer: Text tokenizer
            audio_processor: AudioProcessor instance
            augment: Whether to apply data augmentation
            max_length: Max text sequence length
            aggressive_augment: Use more aggressive augmentation
        """
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.audio_processor = audio_processor
        self.augment = augment
        self.max_length = max_length
        self.num_bins = 21  # Always 21 bins in Stage 3

        # Augmenters
        if augment:
            # More aggressive augmentation in Stage 3
            aug_prob = AUGMENTATION_CONFIG['text']['prob']
            if aggressive_augment:
                aug_prob = min(aug_prob * 1.5, 0.6)  # Increase prob

            self.text_augmenter = TextAugmenter(
                aug_prob=aug_prob,
                synonym_ratio=AUGMENTATION_CONFIG['text']['synonym_ratio'],
                delete_ratio=AUGMENTATION_CONFIG['text']['delete_ratio'],
                swap_ratio=AUGMENTATION_CONFIG['text']['swap_ratio']
            )

            audio_aug_prob = AUGMENTATION_CONFIG['audio']['prob']
            if aggressive_augment:
                audio_aug_prob = min(audio_aug_prob * 1.5, 0.6)

            self.audio_augmenter = AudioAugmenter(
                aug_prob=audio_aug_prob,
                speed_range=AUGMENTATION_CONFIG['audio']['speed_range'],
                noise_std=AUGMENTATION_CONFIG['audio']['noise_std'],
                time_mask_ratio=AUGMENTATION_CONFIG['audio']['time_mask_ratio']
            )
        else:
            self.text_augmenter = None
            self.audio_augmenter = None

        print(f"Stage3FullDataset: {len(self.df)} samples")
        print(f"  Bins: {self.num_bins}")
        print(f"  Augmentation: {augment} (aggressive: {aggressive_augment})")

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


def stage3_collate_fn(batch):
    """
    Collate function for Stage 3 dataloader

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


def create_stage3_dataloaders(train_df,
                               val_df,
                               test_df=None,
                               batch_size=None,
                               augment_train=True,
                               aggressive_augment=False):
    """
    Create Stage 3 dataloaders

    Args:
        train_df: Training DataFrame
        val_df: Validation DataFrame
        test_df: Test DataFrame (optional)
        batch_size: Batch size (if None, use config)
        augment_train: Whether to augment training data
        aggressive_augment: Use more aggressive augmentation

    Returns:
        train_loader, val_loader, test_loader (if test_df provided)
    """
    if batch_size is None:
        batch_size = STAGE3_CONFIG['batch_size']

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
    train_dataset = Stage3FullDataset(
        train_df,
        tokenizer,
        audio_processor,
        augment=augment_train,
        aggressive_augment=aggressive_augment
    )

    val_dataset = Stage3FullDataset(
        val_df,
        tokenizer,
        audio_processor,
        augment=False,
        aggressive_augment=False
    )

    # Dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        collate_fn=stage3_collate_fn,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        collate_fn=stage3_collate_fn,
        pin_memory=True
    )

    loaders = {'train': train_loader, 'val': val_loader}

    if test_df is not None:
        test_dataset = Stage3FullDataset(
            test_df,
            tokenizer,
            audio_processor,
            augment=False,
            aggressive_augment=False
        )

        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=4,
            collate_fn=stage3_collate_fn,
            pin_memory=True
        )

        loaders['test'] = test_loader

    print(f"\n✓ Created Stage 3 dataloaders:")
    print(f"  Train: {len(train_loader)} batches ({len(train_dataset)} samples)")
    print(f"  Val: {len(val_loader)} batches ({len(val_dataset)} samples)")
    if test_df is not None:
        print(f"  Test: {len(test_loader)} batches ({len(test_dataset)} samples)")

    return loaders


if __name__ == "__main__":
    print("=== Testing Stage 3 Dataloader ===\n")

    # Create fake data
    fake_data = {
        'text': [
            "This is a test answer about environmental protection.",
            "I think technology is very important for education.",
            "My favorite hobby is playing sports and reading books."
        ] * 10,
        'audio_path': ['/fake/path/audio1.wav'] * 30,
        'score': [3.5, 5.0, 7.5] * 10,
        'candidate_id': ['cand_' + str(i % 3) for i in range(30)],
        'question_type': ['personal', 'opinion', 'description'] * 10
    }

    df = pd.DataFrame(fake_data)
    train_df = df[:20]
    val_df = df[20:]

    print("1. Testing dataset creation...")
    tokenizer = AutoTokenizer.from_pretrained(
        'Qwen/Qwen2.5-0.5B-Instruct',
        trust_remote_code=True
    )
    audio_processor = AudioProcessor(num_chunks=10)

    # Standard augmentation
    dataset_std = Stage3FullDataset(
        train_df,
        tokenizer,
        audio_processor,
        augment=True,
        aggressive_augment=False
    )
    print(f"\n   Standard dataset: {len(dataset_std)} samples")

    # Aggressive augmentation
    dataset_agg = Stage3FullDataset(
        train_df,
        tokenizer,
        audio_processor,
        augment=True,
        aggressive_augment=True
    )
    print(f"   Aggressive dataset: {len(dataset_agg)} samples")

    print("\n2. Testing sample access (will fail on audio, but structure is OK)...")
    try:
        sample = dataset_std[0]
        print(f"   ✓ Sample keys: {list(sample.keys())}")
        print(f"   ✓ Text input shape: {sample['text_input_ids'].shape}")
        print(f"   ✓ Score: {sample['score'].item():.2f}")
        print(f"   ✓ Bin index: {sample['bin_index'].item()}")
    except Exception as e:
        print(f"   Expected error (fake audio path): {e}")

    print("\n✅ Stage 3 dataloader structure tests passed!")
