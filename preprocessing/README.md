# Preprocessing - Chuẩn Bị Trước Khi Train

## 📋 Tổng Quan

Các bước chuẩn bị để tăng tốc training và đảm bảo mọi thứ hoạt động đúng.

---

## 🔍 Bước 1: Verify Setup (BẮT BUỘC)

Kiểm tra dependencies, data, và model trước khi train.

```bash
cd /home/user06/sondinh2
python preprocessing/verify_setup.py
```

### Output Mong Đợi
```
============================================================
ESL Scoring System - Setup Verification
============================================================

1. Checking Dependencies
============================================================
✓ torch installed
✓ transformers installed
✓ librosa installed
...
✓ CUDA available: NVIDIA GeForce RTX 3090

2. Checking Data
============================================================
✓ Data directory exists: /home/user06/data/...
✓ Found 150 JSON files
✓ Sample audio file exists: /path/to/audio.wav

3. Checking Model
============================================================
✓ Model loaded successfully
  Total parameters: 1,234,567,890
  Text encoder: Qwen/Qwen2.5-0.5B-Instruct
  Fusion dimension: 512

4. Checking Output Directories
============================================================
✓ Model directory exists
✓ Logs directory exists
...

✅ Setup verification PASSED - Ready to train!
```

### Troubleshooting

**❌ Dependencies missing**:
```bash
pip install -r requirements.txt
```

**❌ Data directory not found**:
```python
# Edit config.py
DATA_DIR = "/correct/path/to/data"
```

**❌ CUDA not available**:
- Check: `nvidia-smi`
- Install: CUDA toolkit + PyTorch with CUDA

---

## ⚡ Bước 2: Precompute Audio Features (HIGHLY RECOMMENDED)

**Tại sao cần**: Tăng tốc training **3-4×** bằng cách precompute Wav2Vec2 embeddings offline.

### Quick Start

```bash
# Test mode (10 files)
python preprocessing/precompute_audio_features.py --test

# Full precomputation
python preprocessing/precompute_audio_features.py

# Custom cache directory
python preprocessing/precompute_audio_features.py \
    --cache_dir /path/to/cache \
    --data_dir /path/to/data
```

### Options

```bash
python preprocessing/precompute_audio_features.py --help

Options:
  --data_dir PATH      Directory containing JSON data files
  --cache_dir PATH     Cache directory (default: audio_cache/)
  --force              Force recompute even if cached
  --max_files N        Process only first N files
  --test               Test mode: process only 10 files
```

### Output

```
Loading audio encoder: jonatasgrosman/wav2vec2-large-xlsr-53-english
Device: cuda
Cache directory: /home/user06/sondinh2/audio_cache

Found 150 data files
Total unique audio files: 2,340

Extracting features: 100%|██████████| 2340/2340 [15:23<00:00, 2.53it/s]

============================================================
Feature Extraction Complete!
============================================================
Success: 2340/2340
Errors: 0/2340
Cache directory: /home/user06/sondinh2/audio_cache
Cache size: 2340 files
Total cache size: 487.3 MB
============================================================

✅ Precomputation complete!

Now you can run training with cached features:
  bash stage_1/run_stage1.sh
```

### Time & Storage

| Dataset Size | Precompute Time | Cache Size | Training Speedup |
|--------------|-----------------|------------|------------------|
| 1000 files | ~7 minutes | ~200 MB | 3-4× faster |
| 2500 files | ~15 minutes | ~500 MB | 3-4× faster |
| 5000 files | ~30 minutes | ~1 GB | 3-4× faster |

**Trade-off**: Precompute mất 15-30 phút, nhưng mỗi epoch training nhanh hơn 3-4×.
- **Không precompute**: Training ~15 giờ total
- **Có precompute**: Precompute 30 phút + Training ~5 giờ = **~5.5 giờ total**

### Verify Cache

```bash
# Check cache directory
ls -lh audio_cache/ | head

# Count cached files
ls audio_cache/*.pkl | wc -l

# Check cache size
du -sh audio_cache/
```

---

## 🧪 Bước 3: Test Components (OPTIONAL)

Test từng component riêng lẻ để đảm bảo hoạt động đúng.

```bash
# Test utils
python utils/audio_processor.py
python utils/augmentation.py
python utils/metrics.py

# Test losses
python stage_1/contrastive_loss.py
python stage_2/ordinal_loss.py
python stage_3/combined_loss.py

# Test models
python stage_1/stage1_model.py
python stage_2/stage2_model.py
python stage_3/stage3_model.py
```

---

## 📊 Bước 4: Analyze Data Distribution (OPTIONAL)

Hiểu distribution của scores để tune hyperparameters.

```bash
python -c "
import pandas as pd
import json
import glob
import numpy as np
from collections import Counter

# Load data
data_files = glob.glob('/home/user06/data/Speaking_VSTEP/Label/data_groupby_candidateID/*.json')
scores = []

for f in data_files[:50]:  # First 50 files
    with open(f) as fp:
        data = json.load(fp)
    if isinstance(data, list):
        for item in data:
            scores.append(item.get('score', 0))
    else:
        scores.append(data.get('score', 0))

# Analyze
scores = np.array(scores)
print(f'Total samples: {len(scores)}')
print(f'Score range: [{scores.min():.1f}, {scores.max():.1f}]')
print(f'Mean: {scores.mean():.2f}, Std: {scores.std():.2f}')
print(f'Median: {np.median(scores):.1f}')

# Distribution
bins = [0, 2, 4, 6, 8, 10]
hist, _ = np.histogram(scores, bins=bins)
print(f'\\nDistribution:')
for i in range(len(bins)-1):
    print(f'  {bins[i]}-{bins[i+1]}: {hist[i]} samples ({100*hist[i]/len(scores):.1f}%)')

# Check imbalance
rounded = (scores * 2).round() / 2  # Round to 0.5
counter = Counter(rounded)
print(f'\\nMost common scores:')
for score, count in counter.most_common(5):
    print(f'  {score:.1f}: {count} samples')
"
```

---

## 🚀 Ready to Train!

Sau khi verify và precompute xong:

```bash
# Stage 1
bash stage_1/run_stage1.sh

# Stage 2 (after Stage 1)
bash stage_2/run_stage2.sh

# Stage 3 (after Stage 2)
bash stage_3/run_stage3.sh
```

---

## 💡 Tips

### 1. Disk Space

Đảm bảo đủ disk space:
- Audio cache: ~500 MB per 2500 files
- Model checkpoints: ~2-3 GB per stage
- Logs: ~100 MB
- **Total**: ~4-5 GB

```bash
# Check available space
df -h /home/user06/sondinh2
```

### 2. Memory

Precompute cần GPU memory:
- RTX 3090 (24GB): OK
- RTX 2080 Ti (11GB): OK
- GTX 1080 (8GB): May OOM, reduce batch size in script

### 3. Parallel Precompute

Nếu có nhiều GPUs:
```bash
# GPU 0
CUDA_VISIBLE_DEVICES=0 python preprocessing/precompute_audio_features.py \
    --max_files 1000

# GPU 1 (terminal khác)
CUDA_VISIBLE_DEVICES=1 python preprocessing/precompute_audio_features.py \
    --max_files 1000 --force
```

### 4. Resume Precompute

Script tự động skip files đã cached:
```bash
# Run again - will skip already computed
python preprocessing/precompute_audio_features.py

# Only processes new files
```

---

## ❓ FAQ

**Q: Có bắt buộc phải precompute không?**
A: Không bắt buộc, nhưng HIGHLY RECOMMENDED. Training sẽ nhanh hơn 3-4×.

**Q: Precompute mất bao lâu?**
A: ~15-30 phút cho 2000-3000 files (on RTX 3090).

**Q: Cache ở đâu?**
A: Default: `/home/user06/sondinh2/audio_cache/`. Có thể đổi với `--cache_dir`.

**Q: Cache có expire không?**
A: Không. Cache permanent cho đến khi xóa manually.

**Q: Nếu data thay đổi?**
A: Run lại với `--force` để recompute:
```bash
python preprocessing/precompute_audio_features.py --force
```

**Q: OOM khi precompute?**
A: Edit script, giảm batch size hoặc process từng file:
```python
# In precompute_audio_features.py
# Thay vì process batch, process từng file
```

---

## 🐛 Troubleshooting

### Error: "No module named 'transformers'"
```bash
pip install transformers
```

### Error: "CUDA out of memory"
```bash
# Use CPU (slower)
CUDA_VISIBLE_DEVICES="" python preprocessing/precompute_audio_features.py
```

### Error: "Audio file not found"
```bash
# Check audio paths trong JSON files
python -c "
import json
f = '/path/to/first.json'
with open(f) as fp:
    data = json.load(fp)
print(data[0] if isinstance(data, list) else data)
"
```

### Cache corrupted
```bash
# Delete cache and recompute
rm -rf audio_cache/*
python preprocessing/precompute_audio_features.py
```

---

**Happy Preprocessing! 🚀**
