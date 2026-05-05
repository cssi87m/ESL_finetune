"""
Precompute Audio Features Offline

Tăng tốc training 3-4× bằng cách precompute Wav2Vec2 embeddings trước.
"""

import torch
import librosa
import numpy as np
from transformers import Wav2Vec2Model, Wav2Vec2Processor
from tqdm import tqdm
import os
import sys
import argparse
import json
import pickle
import hashlib
from pathlib import Path

sys.path.append('/home/user06/sondinh2')
from config import AUDIO_CONFIG, CACHE_DIR, MODEL_CONFIG


class AudioFeatureExtractor:
    """Extract and cache Wav2Vec2 features"""

    def __init__(self,
                 cache_dir=CACHE_DIR,
                 audio_encoder_name=MODEL_CONFIG['audio_encoder'],
                 num_chunks=AUDIO_CONFIG['num_chunks'],
                 chunk_length=AUDIO_CONFIG['chunk_length'],
                 sample_rate=AUDIO_CONFIG['sample_rate']):

        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)

        self.num_chunks = num_chunks
        self.chunk_length = chunk_length
        self.sample_rate = sample_rate

        print(f"Loading audio encoder: {audio_encoder_name}")
        self.processor = Wav2Vec2Processor.from_pretrained(audio_encoder_name)
        self.model = Wav2Vec2Model.from_pretrained(audio_encoder_name)

        # Move to GPU if available
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = self.model.to(self.device)
        self.model.eval()

        print(f"Device: {self.device}")
        print(f"Cache directory: {cache_dir}")

    def get_cache_path(self, audio_path):
        """Generate cache file path from audio path"""
        # Use MD5 hash of audio path as cache filename
        path_hash = hashlib.md5(audio_path.encode()).hexdigest()
        return os.path.join(self.cache_dir, f"{path_hash}.pkl")

    def is_cached(self, audio_path):
        """Check if features already cached"""
        cache_path = self.get_cache_path(audio_path)
        return os.path.exists(cache_path)

    def load_from_cache(self, audio_path):
        """Load features from cache"""
        cache_path = self.get_cache_path(audio_path)
        with open(cache_path, 'rb') as f:
            return pickle.load(f)

    def save_to_cache(self, audio_path, features, attention_mask):
        """Save features to cache"""
        cache_path = self.get_cache_path(audio_path)
        with open(cache_path, 'wb') as f:
            pickle.dump({
                'features': features,
                'attention_mask': attention_mask,
                'audio_path': audio_path
            }, f)

    def chunk_audio(self, audio, sr):
        """Chunk audio into fixed segments"""
        chunk_samples = int(self.chunk_length * sr)
        audio_length = len(audio)

        if audio_length < chunk_samples:
            audio = np.pad(audio, (0, chunk_samples - audio_length), mode='constant')
            audio_length = len(audio)

        if self.num_chunks == 1:
            starts = [0]
        else:
            max_start = audio_length - chunk_samples
            starts = np.linspace(0, max_start, self.num_chunks, dtype=int)

        chunks = []
        for start in starts:
            end = start + chunk_samples
            chunk = audio[start:end]
            chunks.append(chunk)

        return chunks

    def extract_features(self, audio_path, force_recompute=False):
        """
        Extract Wav2Vec2 features from audio file

        Args:
            audio_path: Path to audio file
            force_recompute: Recompute even if cached

        Returns:
            features: [num_chunks, hidden_dim] numpy array
            attention_mask: [num_chunks] numpy array
        """
        # Check cache first
        if not force_recompute and self.is_cached(audio_path):
            cached = self.load_from_cache(audio_path)
            return cached['features'], cached['attention_mask']

        # Load audio
        try:
            audio, sr = librosa.load(audio_path, sr=self.sample_rate)
        except Exception as e:
            print(f"Error loading {audio_path}: {e}")
            # Return dummy features
            return (
                np.zeros((self.num_chunks, 1024), dtype=np.float32),
                np.zeros(self.num_chunks, dtype=np.float32)
            )

        # Chunk audio
        chunks = self.chunk_audio(audio, sr)

        # Extract features
        chunk_features = []
        chunk_samples = int(self.chunk_length * self.sample_rate)

        with torch.no_grad():
            for chunk in chunks:
                # Process chunk
                inputs = self.processor(chunk, sampling_rate=self.sample_rate, return_tensors="pt")
                chunk_tensor = inputs.input_values.squeeze(0).to(self.device)

                # Pad/trim to fixed length
                if chunk_tensor.shape[0] < chunk_samples:
                    pad_length = chunk_samples - chunk_tensor.shape[0]
                    chunk_tensor = torch.nn.functional.pad(chunk_tensor, (0, pad_length), 'constant', 0)
                elif chunk_tensor.shape[0] > chunk_samples:
                    chunk_tensor = chunk_tensor[:chunk_samples]

                # Extract features
                chunk_tensor = chunk_tensor.unsqueeze(0)  # [1, waveform_len]
                features = self.model(input_values=chunk_tensor).last_hidden_state
                features = features.mean(dim=1)  # [1, hidden_dim]

                chunk_features.append(features.cpu().numpy())

        # Stack features
        features = np.vstack(chunk_features)  # [num_chunks, hidden_dim]

        # Create attention mask (all 1s since we have valid audio)
        attention_mask = np.ones(self.num_chunks, dtype=np.float32)

        # Save to cache
        self.save_to_cache(audio_path, features, attention_mask)

        return features, attention_mask


def process_dataset(data_files, cache_dir, force_recompute=False, max_files=None):
    """
    Process all audio files in dataset

    Args:
        data_files: List of JSON files containing data
        cache_dir: Cache directory
        force_recompute: Recompute even if cached
        max_files: Maximum number of files to process (for testing)
    """
    # Initialize extractor
    extractor = AudioFeatureExtractor(cache_dir=cache_dir)

    # Load all data
    all_audio_paths = []
    for data_file in tqdm(data_files, desc="Loading data files"):
        try:
            with open(data_file, 'r') as f:
                data = json.load(f)

            # Extract audio paths
            if isinstance(data, list):
                for item in data:
                    if 'audio_path' in item:
                        path = item['audio_path']
                        if isinstance(path, list):
                            all_audio_paths.extend(path)
                        else:
                            all_audio_paths.append(path)
                    elif 'absolute_paths' in item:
                        paths = item['absolute_paths']
                        if isinstance(paths, str):
                            import ast
                            paths = ast.literal_eval(paths)
                        all_audio_paths.extend(paths)
            elif isinstance(data, dict):
                if 'audio_path' in data:
                    path = data['audio_path']
                    if isinstance(path, list):
                        all_audio_paths.extend(path)
                    else:
                        all_audio_paths.append(path)

        except Exception as e:
            print(f"Error loading {data_file}: {e}")

    # Remove duplicates
    all_audio_paths = list(set(all_audio_paths))

    print(f"\nTotal unique audio files: {len(all_audio_paths)}")

    if max_files:
        all_audio_paths = all_audio_paths[:max_files]
        print(f"Processing first {max_files} files (test mode)")

    # Check how many already cached
    if not force_recompute:
        cached_count = sum(1 for p in all_audio_paths if extractor.is_cached(p))
        print(f"Already cached: {cached_count}/{len(all_audio_paths)} ({100*cached_count/len(all_audio_paths):.1f}%)")

    # Process all audio files
    success_count = 0
    error_count = 0

    for audio_path in tqdm(all_audio_paths, desc="Extracting features"):
        try:
            features, mask = extractor.extract_features(audio_path, force_recompute=force_recompute)
            success_count += 1
        except Exception as e:
            print(f"\nError processing {audio_path}: {e}")
            error_count += 1

    print(f"\n{'='*60}")
    print(f"Feature Extraction Complete!")
    print(f"{'='*60}")
    print(f"Success: {success_count}/{len(all_audio_paths)}")
    print(f"Errors: {error_count}/{len(all_audio_paths)}")
    print(f"Cache directory: {cache_dir}")
    print(f"Cache size: {len(os.listdir(cache_dir))} files")

    # Estimate cache size
    cache_size_mb = sum(os.path.getsize(os.path.join(cache_dir, f))
                        for f in os.listdir(cache_dir)) / (1024 * 1024)
    print(f"Total cache size: {cache_size_mb:.1f} MB")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Precompute audio features')
    parser.add_argument('--data_dir', type=str,
                        default='/home/user06/data/Speaking_VSTEP/Label/data_groupby_candidateID',
                        help='Directory containing data files')
    parser.add_argument('--cache_dir', type=str,
                        default=CACHE_DIR,
                        help='Cache directory')
    parser.add_argument('--force', action='store_true',
                        help='Force recompute even if cached')
    parser.add_argument('--max_files', type=int, default=None,
                        help='Maximum files to process (for testing)')
    parser.add_argument('--test', action='store_true',
                        help='Test mode: process only 10 files')

    args = parser.parse_args()

    if args.test:
        args.max_files = 10
        print("TEST MODE: Processing only 10 files\n")

    # Find all JSON files
    import glob
    data_files = glob.glob(f"{args.data_dir}/*.json")

    if len(data_files) == 0:
        print(f"ERROR: No JSON files found in {args.data_dir}")
        print("Please check DATA_DIR in config.py")
        exit(1)

    print(f"Found {len(data_files)} data files")

    # Process
    process_dataset(
        data_files=data_files,
        cache_dir=args.cache_dir,
        force_recompute=args.force,
        max_files=args.max_files
    )

    print("✅ Precomputation complete!")
    print("\nNow you can run training with cached features:")
    print("  bash stage_1/run_stage1.sh")
