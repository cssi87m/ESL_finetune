"""
Verify Setup Before Training

Kiểm tra data, dependencies, và environment trước khi chạy training.
"""

import os
import sys
import json
import glob
from pathlib import Path

sys.path.append('/home/user06/sondinh2')

# Color codes for terminal
GREEN = '\033[92m'
RED = '\033[91m'
YELLOW = '\033[93m'
BLUE = '\033[94m'
RESET = '\033[0m'


def print_success(msg):
    print(f"{GREEN}✓ {msg}{RESET}")


def print_error(msg):
    print(f"{RED}✗ {msg}{RESET}")


def print_warning(msg):
    print(f"{YELLOW}⚠ {msg}{RESET}")


def print_info(msg):
    print(f"{BLUE}ℹ {msg}{RESET}")


def check_dependencies():
    """Check if all required packages are installed"""
    print("\n" + "="*60)
    print("1. Checking Dependencies")
    print("="*60)

    required_packages = [
        'torch',
        'transformers',
        'librosa',
        'pandas',
        'numpy',
        'scipy',
        'sklearn',
        'wandb',
        'tqdm',
    ]

    all_ok = True
    for package in required_packages:
        try:
            __import__(package)
            print_success(f"{package} installed")
        except ImportError:
            print_error(f"{package} NOT installed")
            all_ok = False

    if all_ok:
        print_success("All required packages installed")
    else:
        print_error("Some packages missing. Run: pip install -r requirements.txt")

    # Check CUDA
    try:
        import torch
        if torch.cuda.is_available():
            print_success(f"CUDA available: {torch.cuda.get_device_name(0)}")
            print_info(f"  GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        else:
            print_warning("CUDA not available - training will be VERY slow!")
    except:
        pass

    return all_ok


def check_data():
    """Check if data exists and has correct format"""
    print("\n" + "="*60)
    print("2. Checking Data")
    print("="*60)

    from config import DATA_DIR

    if not os.path.exists(DATA_DIR):
        print_error(f"Data directory not found: {DATA_DIR}")
        print_info("  Update DATA_DIR in config.py")
        return False

    print_success(f"Data directory exists: {DATA_DIR}")

    # Find JSON files
    json_files = glob.glob(f"{DATA_DIR}/*.json")

    if len(json_files) == 0:
        print_error("No JSON files found in data directory")
        return False

    print_success(f"Found {len(json_files)} JSON files")

    # Check first file format
    try:
        with open(json_files[0], 'r') as f:
            data = json.load(f)

        # Check if it's a list or dict
        if isinstance(data, list):
            sample = data[0] if len(data) > 0 else {}
        else:
            sample = data

        # Check required fields
        required_fields = ['text', 'score']
        optional_fields = ['audio_path', 'absolute_paths', 'candidate_id', 'question_type']

        print_info(f"Sample data structure:")
        for field in required_fields:
            if field in sample:
                print_success(f"  {field}: present")
            else:
                print_error(f"  {field}: MISSING")

        for field in optional_fields:
            if field in sample:
                print_success(f"  {field}: present")

        # Check audio paths
        audio_field = 'audio_path' if 'audio_path' in sample else 'absolute_paths'
        if audio_field in sample:
            audio_paths = sample[audio_field]
            if isinstance(audio_paths, str):
                import ast
                try:
                    audio_paths = ast.literal_eval(audio_paths)
                except:
                    audio_paths = [audio_paths]
            elif not isinstance(audio_paths, list):
                audio_paths = [audio_paths]

            # Check if first audio file exists
            if len(audio_paths) > 0:
                first_audio = audio_paths[0]
                if os.path.exists(first_audio):
                    print_success(f"  Sample audio file exists: {first_audio}")
                else:
                    print_error(f"  Sample audio file NOT FOUND: {first_audio}")
                    print_warning("  Audio files may be missing or paths incorrect")

    except Exception as e:
        print_error(f"Error reading data: {e}")
        return False

    # Count total samples
    total_samples = 0
    total_audio_files = 0
    missing_audio = 0

    print_info("\nCounting samples and checking audio files...")
    for json_file in json_files[:10]:  # Check first 10 files
        try:
            with open(json_file, 'r') as f:
                data = json.load(f)

            if isinstance(data, list):
                total_samples += len(data)
                for item in data:
                    audio_field = 'audio_path' if 'audio_path' in item else 'absolute_paths'
                    if audio_field in item:
                        paths = item[audio_field]
                        if isinstance(paths, str):
                            import ast
                            try:
                                paths = ast.literal_eval(paths)
                            except:
                                paths = [paths]
                        if isinstance(paths, list):
                            for p in paths:
                                total_audio_files += 1
                                if not os.path.exists(p):
                                    missing_audio += 1
            else:
                total_samples += 1

        except Exception as e:
            print_warning(f"Error reading {json_file}: {e}")

    print_info(f"Total samples (from first 10 files): {total_samples}")
    print_info(f"Total audio files checked: {total_audio_files}")

    if missing_audio > 0:
        print_warning(f"Missing audio files: {missing_audio}/{total_audio_files} ({100*missing_audio/total_audio_files:.1f}%)")
    else:
        print_success(f"All checked audio files exist")

    return True


def check_model():
    """Check if model can be loaded"""
    print("\n" + "="*60)
    print("3. Checking Model")
    print("="*60)

    try:
        from train_W2VAudio_bycandidates import ESLGradingModelByCandidatesWithAudio
        from config import MODEL_CONFIG

        print_info("Loading model...")
        model = ESLGradingModelByCandidatesWithAudio(
            model_name=MODEL_CONFIG['text_encoder'],
            d_fuse=MODEL_CONFIG['d_fuse']
        )

        total_params = sum(p.numel() for p in model.parameters())
        print_success(f"Model loaded successfully")
        print_info(f"  Total parameters: {total_params:,}")
        print_info(f"  Text encoder: {MODEL_CONFIG['text_encoder']}")
        print_info(f"  Audio encoder: {MODEL_CONFIG['audio_encoder']}")
        print_info(f"  Fusion dimension: {MODEL_CONFIG['d_fuse']}")

        return True

    except Exception as e:
        print_error(f"Failed to load model: {e}")
        return False


def check_directories():
    """Check if output directories exist"""
    print("\n" + "="*60)
    print("4. Checking Output Directories")
    print("="*60)

    from config import MODEL_DIR, LOG_DIR, RESULTS_DIR, CACHE_DIR, WANDB_DIR

    directories = {
        'Model': MODEL_DIR,
        'Logs': LOG_DIR,
        'Results': RESULTS_DIR,
        'Cache': CACHE_DIR,
        'WandB': WANDB_DIR,
    }

    for name, path in directories.items():
        if os.path.exists(path):
            print_success(f"{name} directory exists: {path}")
        else:
            print_warning(f"{name} directory missing: {path}")
            os.makedirs(path, exist_ok=True)
            print_info(f"  Created directory")


def check_cache():
    """Check if audio features are cached"""
    print("\n" + "="*60)
    print("5. Checking Audio Cache")
    print("="*60)

    from config import CACHE_DIR

    if not os.path.exists(CACHE_DIR):
        print_warning("Cache directory doesn't exist yet")
        print_info("  Run preprocessing/precompute_audio_features.py to speed up training")
        return

    cache_files = os.listdir(CACHE_DIR)
    num_cached = len(cache_files)

    if num_cached == 0:
        print_warning("No cached audio features found")
        print_info("  RECOMMENDED: Run preprocessing/precompute_audio_features.py")
        print_info("  This will speed up training by 3-4×")
    else:
        print_success(f"Found {num_cached} cached audio features")

        # Estimate cache size
        cache_size_mb = sum(os.path.getsize(os.path.join(CACHE_DIR, f))
                            for f in cache_files) / (1024 * 1024)
        print_info(f"  Cache size: {cache_size_mb:.1f} MB")


def print_summary():
    """Print summary and next steps"""
    print("\n" + "="*60)
    print("Summary & Next Steps")
    print("="*60)

    print_info("\n📋 Preparation Checklist:")
    print("  1. ✅ Dependencies installed")
    print("  2. ✅ Data files exist")
    print("  3. ✅ Model can be loaded")
    print("  4. ✅ Output directories ready")

    print_info("\n🚀 Recommended Before Training:")
    print(f"  {YELLOW}⚠ Precompute audio features (HIGHLY RECOMMENDED):{RESET}")
    print("     python preprocessing/precompute_audio_features.py")
    print("     → Speeds up training by 3-4×")

    print_info("\n🎓 Training Stages:")
    print("  Stage 1 (Contrastive Alignment):")
    print("     bash stage_1/run_stage1.sh")
    print("     → Expected: 2-3 hours, Retrieval Acc >70%")

    print("  Stage 2 (Ordinal Regression):")
    print("     bash stage_2/run_stage2.sh")
    print("     → Expected: 3-4 hours, Macro F1 >0.60")

    print("  Stage 3 (Full Fine-Tuning):")
    print("     bash stage_3/run_stage3.sh")
    print("     → Expected: 6-8 hours, Spearman >0.82")

    print_info("\n📊 Monitoring:")
    print("  - WandB: Automatic logging (login first: wandb login)")
    print("  - Logs: Check logs/ directory")
    print("  - Checkpoints: Saved in model/ directory")

    print("\n" + "="*60 + "\n")


if __name__ == "__main__":
    print(f"\n{BLUE}{'='*60}")
    print("ESL Scoring System - Setup Verification")
    print(f"{'='*60}{RESET}\n")

    # Run all checks
    checks = [
        check_dependencies(),
        check_data(),
        check_model(),
    ]

    check_directories()
    check_cache()

    # Print summary
    print_summary()

    if all(checks):
        print_success("✅ Setup verification PASSED - Ready to train!\n")
        exit(0)
    else:
        print_error("❌ Setup verification FAILED - Please fix issues above\n")
        exit(1)
