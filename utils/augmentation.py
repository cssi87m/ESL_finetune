"""
Data Augmentation for Text and Audio
Implements various augmentation techniques to improve model generalization
"""

import torch
import numpy as np
import random
from typing import List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')


# ========================
# TEXT AUGMENTATION
# ========================

class TextAugmentor:
    """
    Text augmentation with multiple strategies
    """

    def __init__(self,
                 synonym_prob=0.1,
                 deletion_prob=0.1,
                 swap_prob=0.1):
        """
        Args:
            synonym_prob: Probability of replacing a word with synonym
            deletion_prob: Probability of deleting a word
            swap_prob: Probability of swapping adjacent words
        """
        self.synonym_prob = synonym_prob
        self.deletion_prob = deletion_prob
        self.swap_prob = swap_prob

    def synonym_replacement(self, text: str, n: int = 3) -> str:
        """
        Replace n random words with their synonyms

        Args:
            text: Input text
            n: Number of words to replace

        Returns:
            Augmented text
        """
        words = text.split()
        if len(words) == 0:
            return text

        # Simple synonym mapping (in practice, use WordNet or similar)
        # This is a placeholder - you'd want to use a proper synonym library
        synonym_map = {
            'good': ['excellent', 'great', 'nice', 'fine'],
            'bad': ['poor', 'terrible', 'awful'],
            'big': ['large', 'huge', 'enormous'],
            'small': ['tiny', 'little', 'minor'],
            'important': ['significant', 'crucial', 'vital'],
            'think': ['believe', 'consider', 'suppose'],
        }

        new_words = words.copy()
        random_indices = random.sample(range(len(words)), min(n, len(words)))

        for idx in random_indices:
            word_lower = words[idx].lower()
            if word_lower in synonym_map and random.random() < self.synonym_prob:
                synonym = random.choice(synonym_map[word_lower])
                # Preserve capitalization
                if words[idx][0].isupper():
                    synonym = synonym.capitalize()
                new_words[idx] = synonym

        return ' '.join(new_words)

    def random_deletion(self, text: str, p: float = None) -> str:
        """
        Randomly delete words with probability p

        Args:
            text: Input text
            p: Deletion probability (uses self.deletion_prob if None)

        Returns:
            Augmented text
        """
        if p is None:
            p = self.deletion_prob

        words = text.split()
        if len(words) == 1:
            return text

        new_words = []
        for word in words:
            if random.random() > p:
                new_words.append(word)

        # If all words deleted, return original
        if len(new_words) == 0:
            return text

        return ' '.join(new_words)

    def random_swap(self, text: str, n: int = 1) -> str:
        """
        Randomly swap n pairs of adjacent words

        Args:
            text: Input text
            n: Number of swaps

        Returns:
            Augmented text
        """
        words = text.split()
        if len(words) < 2:
            return text

        new_words = words.copy()
        for _ in range(n):
            if random.random() < self.swap_prob:
                idx = random.randint(0, len(new_words) - 2)
                new_words[idx], new_words[idx + 1] = new_words[idx + 1], new_words[idx]

        return ' '.join(new_words)

    def augment(self, text: str, num_aug: int = 1) -> List[str]:
        """
        Apply random augmentations to text

        Args:
            text: Input text
            num_aug: Number of augmented versions to generate

        Returns:
            List of augmented texts (includes original)
        """
        augmented = [text]  # Include original

        for _ in range(num_aug):
            aug_text = text

            # Randomly choose augmentation techniques
            techniques = []
            if random.random() < 0.3:
                techniques.append('synonym')
            if random.random() < 0.3:
                techniques.append('deletion')
            if random.random() < 0.3:
                techniques.append('swap')

            # Apply chosen techniques
            for technique in techniques:
                if technique == 'synonym':
                    aug_text = self.synonym_replacement(aug_text, n=2)
                elif technique == 'deletion':
                    aug_text = self.random_deletion(aug_text, p=0.1)
                elif technique == 'swap':
                    aug_text = self.random_swap(aug_text, n=1)

            augmented.append(aug_text)

        return augmented


# ========================
# AUDIO AUGMENTATION
# ========================

class AudioAugmentor:
    """
    Audio augmentation with various techniques
    """

    def __init__(self,
                 speed_factors=[0.9, 1.0, 1.1],
                 noise_factor=0.005,
                 apply_spec_augment=False):
        """
        Args:
            speed_factors: List of speed perturbation factors
            noise_factor: Noise amplitude factor
            apply_spec_augment: Whether to apply SpecAugment (requires librosa)
        """
        self.speed_factors = speed_factors
        self.noise_factor = noise_factor
        self.apply_spec_augment = apply_spec_augment

    def speed_perturbation(self,
                          audio: np.ndarray,
                          sr: int,
                          speed_factor: float = None) -> Tuple[np.ndarray, int]:
        """
        Change audio playback speed

        Args:
            audio: Audio waveform
            sr: Sample rate
            speed_factor: Speed multiplier (None = random from self.speed_factors)

        Returns:
            (augmented_audio, sample_rate)
        """
        if speed_factor is None:
            speed_factor = random.choice(self.speed_factors)

        if speed_factor == 1.0:
            return audio, sr

        try:
            import librosa
            # Change speed without changing pitch
            audio_stretched = librosa.effects.time_stretch(audio, rate=speed_factor)
            return audio_stretched, sr
        except ImportError:
            # Fallback: simple resampling (changes both speed and pitch)
            indices = np.round(np.arange(0, len(audio), speed_factor)).astype(int)
            indices = indices[indices < len(audio)]
            return audio[indices], sr

    def add_noise(self, audio: np.ndarray, noise_factor: float = None) -> np.ndarray:
        """
        Add Gaussian noise to audio

        Args:
            audio: Audio waveform
            noise_factor: Noise amplitude (None = use self.noise_factor)

        Returns:
            Augmented audio
        """
        if noise_factor is None:
            noise_factor = self.noise_factor

        noise = np.random.randn(len(audio))
        augmented = audio + noise_factor * noise
        return augmented

    def add_background_noise(self,
                            audio: np.ndarray,
                            noise_audio: np.ndarray,
                            snr_db: float = 20) -> np.ndarray:
        """
        Add background noise at specified SNR

        Args:
            audio: Clean audio
            noise_audio: Noise audio (will be randomly sampled)
            snr_db: Signal-to-noise ratio in dB

        Returns:
            Augmented audio
        """
        # Sample noise segment
        if len(noise_audio) > len(audio):
            start = random.randint(0, len(noise_audio) - len(audio))
            noise_segment = noise_audio[start:start + len(audio)]
        else:
            # Repeat noise if too short
            repeats = int(np.ceil(len(audio) / len(noise_audio)))
            noise_segment = np.tile(noise_audio, repeats)[:len(audio)]

        # Calculate power
        audio_power = np.mean(audio ** 2)
        noise_power = np.mean(noise_segment ** 2)

        # Calculate desired noise power from SNR
        snr_linear = 10 ** (snr_db / 10)
        desired_noise_power = audio_power / snr_linear

        # Scale noise
        noise_scaled = noise_segment * np.sqrt(desired_noise_power / noise_power)

        # Add noise
        augmented = audio + noise_scaled

        return augmented

    def time_mask(self, audio: np.ndarray, max_mask_size: int = 100) -> np.ndarray:
        """
        Mask random time segment with zeros (SpecAugment-like)

        Args:
            audio: Audio waveform
            max_mask_size: Maximum mask length in samples

        Returns:
            Augmented audio
        """
        mask_size = random.randint(0, min(max_mask_size, len(audio) // 10))
        if mask_size == 0:
            return audio

        start = random.randint(0, len(audio) - mask_size)
        augmented = audio.copy()
        augmented[start:start + mask_size] = 0

        return augmented

    def spec_augment(self,
                    audio: np.ndarray,
                    sr: int,
                    freq_mask_param: int = 15,
                    time_mask_param: int = 35) -> np.ndarray:
        """
        Apply SpecAugment (frequency and time masking on spectrogram)

        Args:
            audio: Audio waveform
            sr: Sample rate
            freq_mask_param: Maximum frequency mask size
            time_mask_param: Maximum time mask size

        Returns:
            Augmented audio
        """
        try:
            import librosa

            # Convert to spectrogram
            spec = librosa.stft(audio)
            mag = np.abs(spec)
            phase = np.angle(spec)

            # Frequency masking
            num_freq_masks = random.randint(0, 2)
            for _ in range(num_freq_masks):
                f = random.randint(0, freq_mask_param)
                f0 = random.randint(0, mag.shape[0] - f)
                mag[f0:f0 + f, :] = 0

            # Time masking
            num_time_masks = random.randint(0, 2)
            for _ in range(num_time_masks):
                t = random.randint(0, time_mask_param)
                t0 = random.randint(0, mag.shape[1] - t)
                mag[:, t0:t0 + t] = 0

            # Convert back to audio
            spec_masked = mag * np.exp(1j * phase)
            audio_masked = librosa.istft(spec_masked, length=len(audio))

            return audio_masked

        except ImportError:
            print("SpecAugment requires librosa. Returning original audio.")
            return audio

    def augment(self, audio: np.ndarray, sr: int, num_aug: int = 1) -> List[np.ndarray]:
        """
        Apply random augmentations to audio

        Args:
            audio: Input audio waveform
            sr: Sample rate
            num_aug: Number of augmented versions

        Returns:
            List of augmented audio (includes original)
        """
        augmented = [audio]  # Include original

        for _ in range(num_aug):
            aug_audio = audio.copy()

            # Randomly apply augmentations
            if random.random() < 0.5:
                aug_audio, _ = self.speed_perturbation(aug_audio, sr)

            if random.random() < 0.3:
                aug_audio = self.add_noise(aug_audio)

            if random.random() < 0.2:
                aug_audio = self.time_mask(aug_audio)

            if self.apply_spec_augment and random.random() < 0.3:
                aug_audio = self.spec_augment(aug_audio, sr)

            augmented.append(aug_audio)

        return augmented


# ========================
# COMBINED AUGMENTATION
# ========================

def augment_text_audio_pair(text: str,
                            audio: np.ndarray,
                            sr: int,
                            text_augmentor: TextAugmentor = None,
                            audio_augmentor: AudioAugmentor = None,
                            augmentation_prob: float = 0.5) -> Tuple[str, np.ndarray]:
    """
    Augment both text and audio with some probability

    Args:
        text: Input text
        audio: Input audio
        sr: Sample rate
        text_augmentor: TextAugmentor instance
        audio_augmentor: AudioAugmentor instance
        augmentation_prob: Probability of applying augmentation

    Returns:
        (augmented_text, augmented_audio)
    """
    if random.random() > augmentation_prob:
        return text, audio

    # Initialize augmentors if not provided
    if text_augmentor is None:
        text_augmentor = TextAugmentor()
    if audio_augmentor is None:
        audio_augmentor = AudioAugmentor()

    # Augment text
    augmented_texts = text_augmentor.augment(text, num_aug=1)
    aug_text = augmented_texts[1] if len(augmented_texts) > 1 else text

    # Augment audio
    augmented_audios = audio_augmentor.augment(audio, sr, num_aug=1)
    aug_audio = augmented_audios[1] if len(augmented_audios) > 1 else audio

    return aug_text, aug_audio


if __name__ == "__main__":
    print("=== Testing Augmentation ===\n")

    # Test Text Augmentation
    print("1. Text Augmentation:")
    text_aug = TextAugmentor()
    original_text = "I think this is a good idea because it is very important for our future."

    augmented_texts = text_aug.augment(original_text, num_aug=3)
    print(f"Original: {original_text}")
    for i, aug_text in enumerate(augmented_texts[1:], 1):
        print(f"Aug {i}:    {aug_text}")

    # Test Audio Augmentation
    print("\n2. Audio Augmentation:")
    audio_aug = AudioAugmentor()

    # Create fake audio
    sr = 16000
    duration = 2  # seconds
    fake_audio = np.random.randn(sr * duration) * 0.1

    print(f"Original audio shape: {fake_audio.shape}")

    # Speed perturbation
    aug_audio, _ = audio_aug.speed_perturbation(fake_audio, sr, speed_factor=1.1)
    print(f"Speed perturbed (1.1×): {aug_audio.shape}")

    # Add noise
    aug_audio = audio_aug.add_noise(fake_audio, noise_factor=0.01)
    print(f"Noise added: {aug_audio.shape}")

    # Time mask
    aug_audio = audio_aug.time_mask(fake_audio, max_mask_size=1000)
    print(f"Time masked: {aug_audio.shape}")

    # Multiple augmentations
    augmented_audios = audio_aug.augment(fake_audio, sr, num_aug=3)
    print(f"Generated {len(augmented_audios)} augmented versions")

    print("\n✅ Augmentation tested successfully!")
