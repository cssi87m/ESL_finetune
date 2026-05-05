"""
Audio Processing Utilities
Handles audio loading, chunking, normalization, and caching for the ESL scoring system
"""

import torch
import torch.nn.functional as F
import librosa
import numpy as np
import os
import pickle
import hashlib
from pathlib import Path
from typing import Tuple, Optional, List
import warnings
warnings.filterwarnings('ignore')


class AudioProcessor:
    """
    Enhanced audio processor with dynamic chunking, caching, and normalization
    """

    def __init__(self,
                 sample_rate=16000,
                 num_chunks=10,
                 chunk_length_sec=30,
                 use_dynamic_chunking=True,
                 min_chunks=3,
                 max_chunks=15,
                 normalize=True,
                 peak_normalize=True,
                 cache_dir=None):
        """
        Args:
            sample_rate: Target sampling rate
            num_chunks: Fixed number of chunks (if not using dynamic chunking)
            chunk_length_sec: Length of each chunk in seconds
            use_dynamic_chunking: Whether to use dynamic chunking based on audio length
            min_chunks: Minimum number of chunks
            max_chunks: Maximum number of chunks
            normalize: Whether to apply z-score normalization
            peak_normalize: Whether to apply peak normalization first
            cache_dir: Directory to cache processed audio features
        """
        self.sample_rate = sample_rate
        self.num_chunks = num_chunks
        self.chunk_length_sec = chunk_length_sec
        self.chunk_samples = int(chunk_length_sec * sample_rate)
        self.use_dynamic_chunking = use_dynamic_chunking
        self.min_chunks = min_chunks
        self.max_chunks = max_chunks
        self.normalize = normalize
        self.peak_normalize = peak_normalize
        self.cache_dir = cache_dir

        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)

    def load_audio(self, path: str) -> Tuple[np.ndarray, int]:
        """
        Load audio file using librosa
        Returns: (audio_array, sample_rate)
        """
        try:
            audio, sr = librosa.load(path, sr=self.sample_rate)
            return audio, sr
        except Exception as e:
            print(f"Error loading audio from {path}: {e}")
            # Return silence as fallback
            return np.zeros(self.chunk_samples), self.sample_rate

    def normalize_audio(self, audio: np.ndarray) -> np.ndarray:
        """
        Normalize audio waveform
        First applies peak normalization, then z-score normalization
        """
        if len(audio) == 0:
            return audio

        # Peak normalization: scale to [-1, 1]
        if self.peak_normalize:
            max_val = np.abs(audio).max()
            if max_val > 0:
                audio = audio / max_val

        # Z-score normalization
        if self.normalize:
            mean = audio.mean()
            std = audio.std()
            if std > 1e-6:  # Avoid division by zero
                audio = (audio - mean) / std

        return audio

    def compute_num_chunks(self, audio_length: int) -> int:
        """
        Dynamically compute optimal number of chunks based on audio length
        """
        if not self.use_dynamic_chunking:
            return self.num_chunks

        # Calculate how many chunks fit naturally
        max_chunks_possible = audio_length // self.chunk_samples

        if max_chunks_possible < self.min_chunks:
            return self.min_chunks
        elif max_chunks_possible > self.max_chunks:
            return self.max_chunks
        else:
            return max_chunks_possible

    def chunk_audio_adaptive(self, audio: np.ndarray, sr: int) -> Tuple[List[np.ndarray], int]:
        """
        Chunk audio adaptively based on its length
        Returns: (list of chunks, num_chunks)
        """
        audio_length = len(audio)
        num_chunks = self.compute_num_chunks(audio_length)

        # Pad audio if too short
        if audio_length < self.chunk_samples:
            audio = np.pad(audio, (0, self.chunk_samples - audio_length), mode='constant')
            audio_length = len(audio)

        # Calculate chunk positions
        if num_chunks == 1:
            starts = [0]
        else:
            # Use overlapping chunks if audio is shorter than total chunk coverage
            total_coverage = num_chunks * self.chunk_samples
            if total_coverage > audio_length:
                # Overlapping chunks
                stride = (audio_length - self.chunk_samples) / (num_chunks - 1)
                starts = [int(i * stride) for i in range(num_chunks)]
            else:
                # Evenly spaced non-overlapping chunks
                max_start = audio_length - self.chunk_samples
                starts = np.linspace(0, max_start, num_chunks, dtype=int).tolist()

        # Extract chunks
        chunks = []
        for start in starts:
            end = start + self.chunk_samples
            if end > audio_length:
                # Pad the last chunk if needed
                chunk = audio[start:]
                chunk = np.pad(chunk, (0, self.chunk_samples - len(chunk)), mode='constant')
            else:
                chunk = audio[start:end]
            chunks.append(chunk)

        return chunks, num_chunks

    def process_audio_file(self,
                           path: str,
                           processor=None,
                           return_tensor=True) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Process a single audio file: load, normalize, chunk, and optionally process with Wav2Vec2

        Returns:
            audio_tensor: [num_chunks, chunk_samples] or [num_chunks, hidden_dim] if processor provided
            attention_mask: [num_chunks] - 1 for valid chunks, 0 for padding
        """
        # Load audio
        audio, sr = self.load_audio(path)

        # Normalize
        audio = self.normalize_audio(audio)

        # Chunk adaptively
        chunks, actual_num_chunks = self.chunk_audio_adaptive(audio, sr)

        # Process with Wav2Vec2 if processor provided
        if processor is not None:
            from transformers import Wav2Vec2Model
            # This would require the actual model, so we skip for now
            # In practice, this would be done in the dataset or during preprocessing
            pass

        # Convert to tensor
        if return_tensor:
            audio_tensor = torch.stack([torch.from_numpy(chunk).float() for chunk in chunks])

            # Create attention mask
            attention_mask = torch.ones(len(chunks), dtype=torch.long)

            # Pad to max_chunks if needed
            if len(chunks) < self.max_chunks:
                padding_needed = self.max_chunks - len(chunks)
                audio_tensor = F.pad(audio_tensor, (0, 0, 0, padding_needed), value=0)
                attention_mask = F.pad(attention_mask, (0, padding_needed), value=0)

            return audio_tensor, attention_mask
        else:
            return chunks, actual_num_chunks

    def get_cache_path(self, audio_path: str) -> str:
        """
        Generate cache file path based on audio file path
        """
        if self.cache_dir is None:
            return None

        # Create hash of audio path for cache filename
        path_hash = hashlib.md5(audio_path.encode()).hexdigest()
        cache_file = os.path.join(self.cache_dir, f"{path_hash}.pt")
        return cache_file

    def load_from_cache(self, audio_path: str) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """
        Load processed audio from cache
        Returns None if not found or cache disabled
        """
        if self.cache_dir is None:
            return None

        cache_path = self.get_cache_path(audio_path)
        if os.path.exists(cache_path):
            try:
                cached = torch.load(cache_path)
                return cached['audio'], cached['mask']
            except Exception as e:
                print(f"Error loading cache for {audio_path}: {e}")
                return None
        return None

    def save_to_cache(self, audio_path: str, audio_tensor: torch.Tensor, attention_mask: torch.Tensor):
        """
        Save processed audio to cache
        """
        if self.cache_dir is None:
            return

        cache_path = self.get_cache_path(audio_path)
        try:
            torch.save({
                'audio': audio_tensor,
                'mask': attention_mask
            }, cache_path)
        except Exception as e:
            print(f"Error saving cache for {audio_path}: {e}")

    def process_with_cache(self, audio_path: str) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Process audio file with caching support
        """
        # Try to load from cache first
        cached = self.load_from_cache(audio_path)
        if cached is not None:
            return cached

        # Process and cache
        audio_tensor, attention_mask = self.process_audio_file(audio_path)
        self.save_to_cache(audio_path, audio_tensor, attention_mask)

        return audio_tensor, attention_mask


def batch_process_audio_files(audio_paths: List[str],
                               processor: AudioProcessor,
                               max_workers=4) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Process multiple audio files in parallel

    Returns:
        audio_batch: [batch, max_chunks, chunk_samples]
        mask_batch: [batch, max_chunks]
    """
    from concurrent.futures import ThreadPoolExecutor

    # Process files in parallel
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        results = list(executor.map(processor.process_with_cache, audio_paths))

    # Stack results
    audios, masks = zip(*results)
    audio_batch = torch.stack(audios)
    mask_batch = torch.stack(masks)

    return audio_batch, mask_batch


if __name__ == "__main__":
    # Example usage
    print("=== Audio Processor Test ===")

    processor = AudioProcessor(
        sample_rate=16000,
        num_chunks=10,
        chunk_length_sec=30,
        use_dynamic_chunking=True,
        min_chunks=3,
        max_chunks=15,
        normalize=True,
        peak_normalize=True,
        cache_dir="/home/user06/sondinh2/audio_cache"
    )

    print(f"Sample rate: {processor.sample_rate}")
    print(f"Chunk length: {processor.chunk_length_sec}s ({processor.chunk_samples} samples)")
    print(f"Dynamic chunking: {processor.use_dynamic_chunking}")
    print(f"Chunks range: {processor.min_chunks}-{processor.max_chunks}")

    # Test with a short audio (2 seconds)
    short_audio = np.random.randn(2 * 16000)
    chunks, num_chunks = processor.chunk_audio_adaptive(short_audio, 16000)
    print(f"\nShort audio (2s): {num_chunks} chunks")

    # Test with a long audio (5 minutes)
    long_audio = np.random.randn(5 * 60 * 16000)
    chunks, num_chunks = processor.chunk_audio_adaptive(long_audio, 16000)
    print(f"Long audio (5m): {num_chunks} chunks")

    print("\nAudio processor initialized successfully!")
