"""
Configuration file for the 3-stage English Speaking Scoring System
Contains all hyperparameters for Stage 1 (Contrastive), Stage 2 (Ordinal), and Stage 3 (Full Pipeline)
"""

import os

# ========================
# DATA PATHS
# ========================
DATA_DIR = "/home/user06/data/Speaking_VSTEP/Label/data_groupby_candidateID"
TRAIN_CSV = os.path.join(DATA_DIR, "train_data_grouped_by_candidateID.csv")
VAL_CSV = os.path.join(DATA_DIR, "val_data_grouped_by_candidateID.csv")
TEST_CSV = os.path.join(DATA_DIR, "test_data_grouped_by_candidateID.csv")

# Output directories
OUTPUT_DIR = "/home/user06/sondinh2"
MODEL_DIR = os.path.join(OUTPUT_DIR, "model")
LOG_DIR = os.path.join(OUTPUT_DIR, "logs")
RESULTS_DIR = os.path.join(OUTPUT_DIR, "results")
WANDB_DIR = os.path.join(OUTPUT_DIR, "wandb")
CACHE_DIR = os.path.join(OUTPUT_DIR, "audio_cache")

# Create directories if they don't exist
for directory in [MODEL_DIR, LOG_DIR, RESULTS_DIR, WANDB_DIR, CACHE_DIR]:
    os.makedirs(directory, exist_ok=True)

# ========================
# MODEL CONFIGS
# ========================
MODEL_CONFIG = {
    # Encoders
    "text_encoder": "Qwen/Qwen2.5-0.5B-Instruct",  # Changed from Qwen2-1.5B for lighter model
    "audio_encoder": "jonatasgrosman/wav2vec2-large-xlsr-53-english",
    "text_hidden_dim": 896,  # Qwen2.5-0.5B hidden size
    "audio_hidden_dim": 1024,

    # Fusion
    "d_fuse": 512,  # Increased from 256 to reduce information bottleneck
    "d_adapter": 512,
    "num_adapter_layers": 2,
    "num_attention_heads": 8,

    # Dropout
    "pooling_dropout": 0.3,
    "regression_dropout": 0.5,
    "adapter_dropout": 0.1,

    # Other
    "avg_last_k": 4,  # Average last k layers of text encoder
    "num_score_bins": 21,  # 0.0 to 10.0 in 0.5 increments
}

# Backward compatibility
TEXT_ENCODER_NAME = MODEL_CONFIG["text_encoder"]
AUDIO_ENCODER_NAME = MODEL_CONFIG["audio_encoder"]
TEXT_HIDDEN_DIM = MODEL_CONFIG["text_hidden_dim"]
AUDIO_HIDDEN_DIM = MODEL_CONFIG["audio_hidden_dim"]
D_FUSE = MODEL_CONFIG["d_fuse"]
D_ADAPTER = MODEL_CONFIG["d_adapter"]
NUM_ADAPTER_LAYERS = MODEL_CONFIG["num_adapter_layers"]
NUM_ATTENTION_HEADS = MODEL_CONFIG["num_attention_heads"]
POOLING_DROPOUT = MODEL_CONFIG["pooling_dropout"]
REGRESSION_DROPOUT = MODEL_CONFIG["regression_dropout"]
ADAPTER_DROPOUT = MODEL_CONFIG["adapter_dropout"]
AVG_LAST_K_LAYERS = MODEL_CONFIG["avg_last_k"]
NUM_SCORE_BINS = MODEL_CONFIG["num_score_bins"]

# ========================
# AUDIO PROCESSING
# ========================
AUDIO_CONFIG = {
    "sample_rate": 16000,
    "num_chunks": 10,
    "chunk_length": 30,  # seconds
    "max_audio_length": 300,  # 5 minutes

    # Dynamic chunking
    "use_dynamic_chunking": True,
    "min_chunks": 3,
    "max_chunks": 15,

    # Normalization
    "normalize": True,
    "peak_normalize": True,

    # Caching
    "use_cache": True,
    "cache_dir": CACHE_DIR,
    "precompute_features": True,
}

# Backward compatibility
SAMPLE_RATE = AUDIO_CONFIG["sample_rate"]
NUM_CHUNKS = AUDIO_CONFIG["num_chunks"]
CHUNK_LENGTH_SEC = AUDIO_CONFIG["chunk_length"]
MAX_AUDIO_LENGTH_SEC = AUDIO_CONFIG["max_audio_length"]
USE_DYNAMIC_CHUNKING = AUDIO_CONFIG["use_dynamic_chunking"]
USE_AUDIO_CACHE = AUDIO_CONFIG["use_cache"]

# ========================
# CRITERIA
# ========================
CRITERIA = 'final'  # Can be: grammar, vocabulary, fluency, pronunciation, content, final

# ========================
# STAGE 1: CONTRASTIVE ALIGNMENT
# ========================
STAGE1_CONFIG = {
    # Training
    "batch_size": 4,
    "epochs": 10,
    "learning_rate": 5e-4,
    "weight_decay": 0.01,
    "warmup_ratio": 0.1,

    # Contrastive loss
    "temperature": 0.07,
    "use_hard_negatives": True,
    "hard_negative_margin": 0.5,  # ±0.5 score difference
    "num_negatives": 3,

    # Model freezing
    "freeze_text_encoder": False,
    "freeze_audio_encoder": False,
    "train_projection_only": True,

    # Data augmentation
    "text_augmentation": True,
    "audio_augmentation": True,
    "augmentation_prob": 0.5,

    # Optimizer
    "optimizer": "adamw",
    "scheduler": "cosine",
    "min_lr": 1e-6,

    # Logging
    "log_interval": 10,
    "eval_interval": 100,
    "save_interval": 500,

    # WandB
    "wandb_project": "esl-stage1-contrastive",
    "wandb_name": "contrastive_qwen25_wav2vec2",
}

# ========================
# STAGE 2: ORDINAL REGRESSION
# ========================
STAGE2_CONFIG = {
    # Training
    "batch_size": 32,
    "epochs": 15,
    "learning_rate": 3e-4,
    "weight_decay": 0.01,
    "warmup_ratio": 0.1,

    # Number of classes
    "num_classes": 21,  # 0.0 to 10.0 in 0.5 increments
    "num_curriculum_levels": 5,  # 5 coarse levels for curriculum learning

    # Curriculum learning
    "use_curriculum": True,
    "curriculum_schedule": {
        "epochs_1_10": 5,  # 5 coarse levels
        "epochs_11_15": 21,  # 21 fine bins
    },

    # Loss weights
    "ordinal_weight": 0.5,
    "focal_weight": 0.4,
    "rank_weight": 0.1,

    # Focal loss parameters
    "focal_alpha": None,  # Auto-compute from class distribution
    "focal_gamma": 2.0,

    # Model freezing
    "freeze_text_encoder": True,
    "freeze_audio_encoder_base": True,  # Only unfreeze projection
    "unfreeze_adapter": True,
    "unfreeze_fusion": True,

    # Data augmentation
    "use_mixup": True,
    "mixup_alpha": 0.2,
    "label_smoothing": 0.1,
    "score_range_augmentation": True,
    "score_shift_prob": 0.3,
    "score_shift_amount": 0.5,

    # Optimizer
    "optimizer": "adamw",
    "scheduler": "cosine",
    "min_lr": 1e-6,

    # Class balancing
    "use_balanced_sampling": True,
    "sampling_alpha": 0.5,
    "effective_number_beta": 0.99,

    # Logging
    "log_interval": 10,
    "eval_interval": 50,
    "save_interval": 200,

    # WandB
    "wandb_project": "esl-stage2-ordinal",
    "wandb_name": "ordinal_qwen25_curriculum",
}

# ========================
# STAGE 3: FULL PIPELINE
# ========================
STAGE3_CONFIG = {
    # Training
    "batch_size": 32,
    "gradient_accumulation_steps": 1,
    "epochs": 30,
    "lr": 1e-5,
    "learning_rate": 1e-5,
    "weight_decay": 0.01,
    "warmup_ratio": 0.1,

    # Number of classes
    "num_classes": 21,

    # Regression type
    "regression_type": "huber",  # mse, mae, or huber

    # Multi-task loss weights (fixed weighting)
    "regression_weight": 1.0,
    "ordinal_weight": 0.3,
    "focal_weight": 0.2,
    "rank_weight": 0.1,
    "contrastive_weight": 0.1,  # Set to 0.0 to disable

    # Focal loss parameters
    "focal_gamma": 2.0,
    "huber_delta": 1.0,
    "temperature": 0.07,  # For contrastive loss

    # Model unfreezing
    "freeze_text_encoder": False,
    "freeze_audio_encoder": False,
    "use_lora": True,  # Use LoRA for audio encoder fine-tuning
    "lora_r": 8,
    "lora_alpha": 16,
    "lora_dropout": 0.1,

    # Learning rates for different components
    "text_encoder_lr": 5e-6,
    "audio_encoder_lr": 5e-6,
    "fusion_lr": 1e-4,
    "head_lr": 1e-4,

    # Self-training
    "use_self_training": False,  # Disabled initially
    "self_training_start_epoch": 15,
    "confidence_threshold": 0.9,

    # Consistency regularization
    "use_consistency_loss": True,
    "consistency_weight": 0.1,
    "num_augmented_views": 2,

    # Test-time augmentation
    "use_tta": True,
    "tta_num_augmentations": 5,

    # Data augmentation
    "text_augmentation": True,
    "audio_augmentation": True,
    "augmentation_prob": 0.5,

    # Optimizer
    "optimizer": "adamw",
    "scheduler": "cosine",
    "gradient_clip": 1.0,

    # Early stopping
    "use_early_stopping": True,
    "patience": 5,
    "min_delta": 0.001,

    # Class balancing
    "use_balanced_sampling": True,
    "sampling_alpha": 0.5,
    "effective_number_beta": 0.99,

    # Logging
    "log_interval": 10,
    "eval_interval": 50,
    "save_interval": 200,

    # WandB
    "wandb_project": "esl-stage3-full",
    "wandb_name": "full_pipeline_qwen25_multitask",
}

# ========================
# DATA AUGMENTATION
# ========================
AUGMENTATION_CONFIG = {
    # Text augmentation
    "text": {
        "prob": 0.5,  # Probability of applying augmentation
        "synonym_ratio": 0.1,  # Ratio of words to replace with synonyms
        "delete_ratio": 0.1,  # Ratio of words to delete
        "swap_ratio": 0.1,  # Ratio of words to swap
    },

    # Audio augmentation
    "audio": {
        "prob": 0.5,  # Probability of applying augmentation
        "speed_range": (0.9, 1.1),  # Speed perturbation range
        "noise_std": 0.005,  # Gaussian noise std
        "time_mask_ratio": 0.05,  # Time masking ratio
        "freq_mask_param": 15,  # Frequency mask parameter
        "time_mask_param": 35,  # Time mask parameter
    }
}

# ========================
# DATALOADER
# ========================
DATALOADER_CONFIG = {
    "num_workers": 8,
    "prefetch_factor": 4,
    "pin_memory": True,
    "persistent_workers": True,
    "drop_last": False,
}

# ========================
# TEXT TOKENIZATION
# ========================
TOKENIZATION_CONFIG = {
    "max_length": 8192,  # Qwen2.5 supports long context
    "padding": True,
    "truncation": True,
    "add_special_tokens": True,
}

# ========================
# LABEL SMOOTHING
# ========================
LABEL_SMOOTHING_CONFIG = {
    "std": 0.3,  # Standard deviation for Gaussian smoothing
    "neighbor_weight": 0.3,  # Weight for immediate neighbors
}

# ========================
# HARDWARE
# ========================
DEVICE = "cuda"
MIXED_PRECISION = True  # Use AMP for faster training
GRADIENT_CHECKPOINTING = True

# ========================
# REPRODUCIBILITY
# ========================
RANDOM_SEED = 42

# ========================
# EVALUATION METRICS
# ========================
METRICS = [
    "mse",
    "mae",
    "rmse",
    "spearman_correlation",
    "pearson_correlation",
    "per_score_f1",
    "per_score_accuracy",
]

# ========================
# CHECKPOINTING
# ========================
CHECKPOINT_CONFIG = {
    "save_best_only": False,
    "save_last": True,
    "monitor": "val_mae",  # Metric to monitor for best model
    "mode": "min",  # min for MAE, max for correlation
}

# ========================
# QUESTION TYPE DESCRIPTIONS
# ========================
QUESTION_TYPE_MAP = {
    1: "Social Interaction: Answer several questions about familiar topics",
    2: "Solution Discussion: Choose one option from a situation and justify your choice",
    3: "Topic Development: Present a given topic with supporting ideas and answer follow-up questions"
}

# ========================
# TEXT PROMPT TEMPLATES
# ========================
TEXT_PROMPTS = {
    "grammar": "Grade the grammar score based on the transcript below:",
    "vocabulary": "Grade the vocabulary score based on the transcript below:",
    "fluency": "Grade the fluency score based on the transcript below:",
    "pronunciation": "Grade the pronunciation score based on the transcript below:",
    "content": "Grade the content score based on the transcript below:",
    "final": "Grade the overall speaking score based on the transcript below:",
}

# Base prompt
BASE_PROMPT = "The following is a spoken English response by a non-native speaker."

# ========================
# HELPER FUNCTIONS
# ========================
def get_stage_config(stage):
    """Get configuration for a specific stage"""
    if stage == 1:
        return STAGE1_CONFIG
    elif stage == 2:
        return STAGE2_CONFIG
    elif stage == 3:
        return STAGE3_CONFIG
    else:
        raise ValueError(f"Invalid stage: {stage}. Must be 1, 2, or 3.")

def get_model_save_path(stage, epoch=None, best=False):
    """Generate model save path"""
    if best:
        return os.path.join(MODEL_DIR, f"stage{stage}_best.pth")
    elif epoch is not None:
        return os.path.join(MODEL_DIR, f"stage{stage}_epoch{epoch}.pth")
    else:
        return os.path.join(MODEL_DIR, f"stage{stage}_final.pth")

def get_log_path(stage):
    """Generate log file path"""
    from datetime import datetime
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return os.path.join(LOG_DIR, f"stage{stage}_{timestamp}.log")

if __name__ == "__main__":
    print("=== Configuration Summary ===")
    print(f"Text Encoder: {TEXT_ENCODER_NAME} ({TEXT_HIDDEN_DIM}D)")
    print(f"Audio Encoder: {AUDIO_ENCODER_NAME} ({AUDIO_HIDDEN_DIM}D)")
    print(f"Fusion Dimension: {D_FUSE}D")
    print(f"Criteria: {CRITERIA}")
    print(f"\nStage 1 - Contrastive:")
    print(f"  Batch Size: {STAGE1_CONFIG['batch_size']}, Epochs: {STAGE1_CONFIG['epochs']}, LR: {STAGE1_CONFIG['learning_rate']}")
    print(f"\nStage 2 - Ordinal:")
    print(f"  Batch Size: {STAGE2_CONFIG['batch_size']}, Epochs: {STAGE2_CONFIG['epochs']}, LR: {STAGE2_CONFIG['learning_rate']}")
    print(f"\nStage 3 - Full Pipeline:")
    print(f"  Batch Size: {STAGE3_CONFIG['batch_size']}, Epochs: {STAGE3_CONFIG['epochs']}, LR: {STAGE3_CONFIG['learning_rate']}")
    print(f"\nOutput Directories:")
    print(f"  Models: {MODEL_DIR}")
    print(f"  Logs: {LOG_DIR}")
    print(f"  Results: {RESULTS_DIR}")
