# Hệ Thống Chấm Điểm Tiếng Anh Nói - 3-Stage Training Pipeline

## 📋 Tổng Quan

Hệ thống này sử dụng kiến trúc multi-modal (text + audio) với pipeline training 3 giai đoạn để chấm điểm speaking VSTEP. Model được cải tiến từ phiên bản cũ với nhiều kỹ thuật hiện đại.

## 🎯 Vấn Đề Của Model Cũ

1. **Text encoder quá nặng**: Qwen2-1.5B (1536D) → chậm và tốn memory
2. **Fusion dimension nhỏ**: 256D → information bottleneck
3. **Audio encoder bị freeze**: `torch.no_grad()` → không học được
4. **Thiếu audio attention masks**: Padding chunks không được xử lý đúng
5. **Text-Audio alignment yếu**: Không có cơ chế alignment rõ ràng
6. **Data imbalance**: Model bias về điểm giữa (5-7 điểm)

## ✨ Các Cải Tiến Về Model Architecture

### 1. **Text Encoder Nhẹ Hơn**
- **Cũ**: `Alibaba-NLP/gte-Qwen2-1.5B-instruct` (1536D)
- **Mới**: `Qwen/Qwen2.5-0.5B-Instruct` (896D)
- **Lợi ích**: Giảm 3× parameters, nhanh hơn, ít memory hơn

### 2. **Fusion Dimension Lớn Hơn**
- **Cũ**: 256D
- **Mới**: 512D
- **Lợi ích**: Giảm information bottleneck, giữ được nhiều thông tin hơn

### 3. **Contrastive Projection Heads**
```python
# Cho Stage 1: CLIP-style contrastive learning
self.text_contrastive_proj = nn.Sequential(
    nn.Linear(d_fuse, d_fuse),
    nn.ReLU(),
    nn.Linear(d_fuse, d_fuse)
)
self.audio_contrastive_proj = nn.Sequential(...)
```
- **Mục đích**: Align text và audio trong common space
- **Huấn luyện**: Chỉ train projection heads trong Stage 1

### 4. **Adapter Layers**
```python
# 2-layer Transformer adapters cho text và audio
self.text_adapter = nn.TransformerEncoder(
    nn.TransformerEncoderLayer(d_model=512, nhead=8, dim_feedforward=2048),
    num_layers=2
)
self.audio_adapter = nn.TransformerEncoder(...)
```
- **Mục đích**: Transform features trước khi fusion
- **Lợi ích**: Tăng capacity, dễ fine-tune hơn

### 5. **Learnable Modality Fusion Weights**
```python
self.fusion_weight_text = nn.Parameter(torch.tensor(1.0))
self.fusion_weight_audio = nn.Parameter(torch.tensor(1.0))

# Softmax normalization
text_weight = softmax([fusion_weight_text, fusion_weight_audio])[0]
audio_weight = softmax([fusion_weight_text, fusion_weight_audio])[1]
```
- **Mục đích**: Model tự học balance giữa text và audio
- **Lợi ích**: Adaptive fusion, không cần manual tuning

### 6. **Proper Audio Attention Masks**
```python
def encode_audio(self, audio, audio_attention_mask=None):
    # Bỏ torch.no_grad() để cho phép fine-tuning
    audio_features = self.audio_encoder(audio_flat).last_hidden_state
    # Trả về cả attention mask
    return audio_features, audio_attention_mask
```
- **Cũ**: Không có mask → padding chunks ảnh hưởng loss
- **Mới**: Mask đúng → chỉ học từ valid chunks
- **Lợi ích**: Gradient chính xác hơn

### 7. **Residual Connections**
```python
# Adapter với residual
text_adapted = self.text_adapter(text_proj) + text_proj
audio_adapted = self.audio_adapter(audio_features) + audio_features

# Attention với residual
text_self_output = self.text_self_norm(text_self_output + text_adapted)
```
- **Lợi ích**: Gradient flow tốt hơn, dễ train hơn

### 8. **Method `get_contrastive_embeddings()`**
```python
def get_contrastive_embeddings(self, input_ids, attention_mask, audio, audio_attention_mask):
    # Pool text và audio
    text_embedding = self.text_contrastive_proj(text_pooled)
    audio_embedding = self.audio_contrastive_proj(audio_pooled)
    # L2 normalize
    return F.normalize(text_embedding), F.normalize(audio_embedding)
```
- **Mục đích**: Dùng cho Stage 1 contrastive learning

## 🚀 Các Cải Tiến Về Quá Trình Training

### **Stage 1: Contrastive Text-Audio Alignment**

#### Mục Tiêu
Align text và audio encoders trong common space bằng CLIP-style contrastive learning.

#### Loss Functions
1. **InfoNCE Loss** (CLIP-style):
   ```python
   logits = text_embeddings @ audio_embeddings.T / temperature
   loss = (cross_entropy(logits, labels) + cross_entropy(logits.T, labels)) / 2
   ```
   - Maximize cosine similarity giữa matching pairs
   - Minimize similarity với negative pairs

2. **Hard Negative InfoNCE**:
   - Focus vào hard negatives (samples có điểm gần nhau)
   - Sample negatives trong range ±0.5 điểm

3. **Supervised Contrastive Loss**:
   - Sử dụng score labels để group positive pairs
   - Samples cùng score (hoặc gần nhau) là positives

#### Freezing Strategy
- ✅ Freeze: Text encoder, Audio encoder
- 🔥 Train: Contrastive projection heads ONLY
- **Tại sao**: Preserve pre-trained knowledge, chỉ học alignment

#### Expected Results
- Text→Audio Retrieval Accuracy: **>70%**
- Audio→Text Retrieval Accuracy: **>70%**
- Training time: **2-3 giờ** (10 epochs, batch=64)

---

### **Stage 2: Ordinal Regression with Curriculum Learning**

#### Mục Tiêu
Giải quyết data imbalance và bias về điểm giữa bằng ordinal regression + curriculum learning.

#### Loss Functions
1. **Ordinal Regression Loss** (Cumulative Link Model):
   ```python
   # Dự đoán P(Y <= k) cho mỗi threshold k
   cumulative_labels[i, :target_idx] = 1  # [1,1,...,1,0,0,...,0]
   loss = binary_cross_entropy_with_logits(logits, cumulative_labels)
   ```
   - Enforce ordinal relationship: Score 5 gần 6 hơn là gần 10
   - 21 classes → 20 thresholds

2. **Focal Loss**:
   ```python
   focal_loss = (1 - pt)^gamma * cross_entropy_loss
   ```
   - Focus vào hard samples và rare classes
   - Gamma=2.0 (standard)
   - Giải quyết class imbalance

3. **Rank Consistency Loss**:
   ```python
   # Nếu score_i > score_j thì pred_i phải > pred_j
   violations = relu(margin - pred_diff * target_diff.sign())
   ```
   - Enforce pairwise ranking constraints

4. **Combined Loss**:
   ```python
   total_loss = 0.5*ordinal + 0.4*focal + 0.1*rank
   ```

#### Curriculum Learning
```python
curriculum_schedule = {
    0: True,   # Epochs 0-2: 5 levels (0-2, 2-4, 4-6, 6-8, 8-10)
    3: False   # Epochs 3+: 21 bins (0.0, 0.5, 1.0, ..., 10.0)
}
```
- **Tại sao**: Học coarse-to-fine, tránh overfit vào điểm giữa
- **Cách hoạt động**: Dataset tự động switch mode theo epoch

#### Freezing Strategy
- ✅ Freeze: Text encoder, Audio encoder
- 🔥 Train: Adapters, Fusion layers, Ordinal heads, Classification heads

#### Expected Results
- Macro F1: **0.60+** (từ 0.45)
- Edge Score F1: **0.40+** (từ 0.20)
- Training time: **3-4 giờ** (15 epochs, batch=32)

---

### **Stage 3: Full Fine-Tuning**

#### Mục Tiêu
End-to-end fine-tuning toàn bộ model với multi-task loss để đạt performance tốt nhất.

#### Loss Functions

**Option 1: Fixed Weights**
```python
Stage3CombinedLoss:
    - Regression (Huber): 1.0
    - Ordinal: 0.3
    - Focal: 0.2
    - Rank Consistency: 0.1
    - Contrastive (optional): 0.1
```

**Option 2: Adaptive Weighting** (Uncertainty-based)
```python
Stage3MultiTaskLoss:
    # Tự động học task weights
    loss = L1/exp(w1) + w1 + L2/exp(w2) + w2 + ...
```
- **Lợi ích**: Model tự balance các tasks
- **Tham khảo**: "Multi-Task Learning Using Uncertainty to Weigh Losses"

#### Regression Types
- **MSE**: Mean Squared Error
- **MAE**: Mean Absolute Error
- **Huber**: Smooth L1 (robust to outliers) ← **Recommended**

#### Freezing Strategy
- 🔥 **Unfreeze ALL**: Text encoder, Audio encoder, Adapters, Fusion, Heads
- **Learning rates**:
  - Text encoder: 5e-6 (slow)
  - Audio encoder: 5e-6 (slow)
  - Fusion & Heads: 1e-5 (faster)

#### Data Augmentation
- **Aggressive augmentation** cho generalization:
  - Text: synonym replacement, deletion, swap (prob=0.6)
  - Audio: speed perturbation, noise, time masking (prob=0.6)

#### Gradient Clipping
```python
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
```
- Tránh gradient explosion khi unfreeze encoders

#### Expected Results
- Spearman Correlation: **0.82-0.85** (từ 0.75)
- MAE: **0.9-1.0** (từ 1.2)
- Within ±0.5 Accuracy: **0.70+** (từ 0.55)
- Training time: **6-8 giờ** (30 epochs, batch=32)

---

## 📂 Cấu Trúc Thư Mục

```
/home/user06/sondinh2/
├── train_W2VAudio_bycandidates.py   # Model architecture (ĐÃ CẬP NHẬT)
├── config.py                         # Tất cả configs (ĐÃ CẬP NHẬT)
├── text_processing.py                # Text processing utils
├── requirements.txt                  # Dependencies
│
├── utils/                            # Utilities
│   ├── audio_processor.py           # Dynamic chunking, caching, masks
│   ├── text_processor.py            # Text formatting
│   ├── augmentation.py              # Text + audio augmentation
│   ├── metrics.py                   # Comprehensive metrics
│   └── visualization.py             # Plotting tools
│
├── stage_1/                          # Stage 1: Contrastive Alignment
│   ├── __init__.py
│   ├── contrastive_loss.py          # InfoNCE, HardNegative, SupCon
│   ├── stage1_model.py              # Model wrapper với freezing
│   ├── stage1_dataloader.py         # Contrastive dataset
│   ├── stage1_trainer.py            # Training loop
│   └── run_stage1.sh                # Run script ⭐
│
├── stage_2/                          # Stage 2: Ordinal Regression
│   ├── __init__.py
│   ├── ordinal_loss.py              # Ordinal, Focal, Rank losses
│   ├── stage2_model.py              # Ordinal heads + curriculum
│   ├── stage2_dataloader.py         # Curriculum dataset
│   ├── stage2_trainer.py            # Training loop
│   └── run_stage2.sh                # Run script ⭐
│
├── stage_3/                          # Stage 3: Full Fine-Tuning
│   ├── __init__.py
│   ├── combined_loss.py             # Multi-task loss (fixed + adaptive)
│   ├── stage3_model.py              # Full model (unfreeze all)
│   ├── stage3_dataloader.py         # Aggressive augmentation
│   ├── stage3_trainer.py            # Training loop
│   └── run_stage3.sh                # Run script ⭐
│
├── model/                            # Checkpoints (auto-created)
│   ├── stage1_best.pth
│   ├── stage2_best.pth
│   └── stage3_best.pth
│
├── logs/                             # Training logs (auto-created)
├── results/                          # Evaluation results (auto-created)
└── wandb/                            # WandB logs (auto-created)
```

---

## 🔧 Cài Đặt

### 1. Dependencies
```bash
cd /home/user06/sondinh2
pip install -r requirements.txt
```

**Requirements chính**:
- torch >= 2.0
- transformers >= 4.30
- librosa
- wandb
- pandas, numpy, scipy, scikit-learn
- tqdm, matplotlib, seaborn

### 2. Kiểm Tra Model
```bash
python -c "
from train_W2VAudio_bycandidates import ESLGradingModelByCandidatesWithAudio
model = ESLGradingModelByCandidatesWithAudio(
    model_name='Qwen/Qwen2.5-0.5B-Instruct',
    d_fuse=512
)
print('✅ Model loaded successfully!')
print(f'Total params: {sum(p.numel() for p in model.parameters()):,}')
"
```

### 3. Kiểm Tra Config
```bash
python config.py
```

---

## 🎓 Hướng Dẫn Training

### **QUAN TRỌNG: Chuẩn Bị Dữ Liệu**

Đảm bảo data có format đúng:
```python
# Data directory
DATA_DIR = "/home/user06/data/Speaking_VSTEP/Label/data_groupby_candidateID"

# Mỗi file JSON chứa:
{
    "candidate_id": "ABC123",
    "text": "This is my answer...",
    "audio_path": "/path/to/audio.wav",
    "score": 7.5,
    "question_type": "personal"  # hoặc "opinion", "description"
}
```

Kiểm tra data:
```bash
ls /home/user06/data/Speaking_VSTEP/Label/data_groupby_candidateID/*.json | wc -l
```

---

## 📝 Các Bước Training

### **Bước 0: WandB Setup** (Optional nhưng strongly recommended)

```bash
# Login WandB
wandb login

# Hoặc set API key trong code
export WANDB_API_KEY="your_api_key"
```

---

### **Bước 1: Stage 1 - Contrastive Alignment**

#### Mục tiêu
Align text và audio trong common space.

#### Chạy training
```bash
cd /home/user06/sondinh2

# Default settings (recommended)
bash stage_1/run_stage1.sh

# Custom settings
bash stage_1/run_stage1.sh <epochs> <batch_size> <lr> <temperature>

# Ví dụ: 15 epochs, batch=64, lr=5e-4, temp=0.07
bash stage_1/run_stage1.sh 15 64 5e-4 0.07
```

#### Parameters
- **epochs**: 10-15 (default: 10)
- **batch_size**: 32-128 tùy GPU (default: 64)
  - RTX 3090 (24GB): batch=64-128
  - RTX 2080 Ti (11GB): batch=32-64
- **learning_rate**: 3e-4 đến 1e-3 (default: 5e-4)
- **temperature**: 0.05-0.1 (default: 0.07)

#### Monitoring
```bash
# Check logs
tail -f logs/stage1_*.log

# WandB dashboard
# Project: esl-stage1-contrastive
# Metrics: loss, acc_t2a, acc_a2t, lr
```

#### Expected Output
```
=========================================
✓ Stage 1 training completed successfully!
=========================================

Epoch 10/10:
  Train Loss: 0.245
  Train Text→Audio Acc: 0.723
  Train Audio→Text Acc: 0.718

  Val Loss: 0.298
  Val Text→Audio Acc: 0.715
  Val Audio→Text Acc: 0.709

✓ Saved best checkpoint (Acc: 0.715)
  Location: model/stage1_best.pth
```

#### Kiểm tra kết quả
```python
# Verify checkpoint
import torch
checkpoint = torch.load('model/stage1_best.pth')
print(f"Epoch: {checkpoint['epoch']}")
print(f"Loss: {checkpoint['loss']:.4f}")
```

#### Troubleshooting

**OOM Error**:
```bash
# Giảm batch size
bash stage_1/run_stage1.sh 10 32 5e-4 0.07  # batch=32
bash stage_1/run_stage1.sh 10 16 5e-4 0.07  # batch=16
```

**Low Retrieval Accuracy (<50%)**:
```bash
# Try different temperature
bash stage_1/run_stage1.sh 10 64 5e-4 0.05  # Lower temp
bash stage_1/run_stage1.sh 10 64 5e-4 0.1   # Higher temp

# Try higher learning rate
bash stage_1/run_stage1.sh 10 64 1e-3 0.07
```

**Audio loading errors**:
```bash
# Verify audio paths
python -c "
import pandas as pd
import os
df = pd.read_csv('/path/to/data.csv')
missing = sum([not os.path.exists(p) for p in df['audio_path']])
print(f'Missing audio files: {missing}')
"
```

---

### **Bước 2: Stage 2 - Ordinal Regression**

#### Mục tiêu
Giải quyết data imbalance và bias về điểm giữa.

#### Chạy training
```bash
# Default settings
bash stage_2/run_stage2.sh

# Custom settings
bash stage_2/run_stage2.sh <stage1_checkpoint> <epochs> <batch_size> <lr>

# Ví dụ
bash stage_2/run_stage2.sh model/stage1_best.pth 15 32 3e-4
```

#### Parameters
- **stage1_checkpoint**: Path to Stage 1 best checkpoint
- **epochs**: 15-20 (default: 15)
- **batch_size**: 16-64 (default: 32)
- **learning_rate**: 1e-4 đến 5e-4 (default: 3e-4)

#### Curriculum Schedule
Training tự động switch:
- **Epochs 1-3**: 5 levels (coarse)
- **Epochs 4-15**: 21 bins (fine)

Check logs để xem switch:
```
Epoch 1/15 - Mode: Curriculum (5 levels)
Epoch 2/15 - Mode: Curriculum (5 levels)
Epoch 3/15 - Mode: Curriculum (5 levels)
Epoch 4/15 - Mode: Full (21 bins)
...
```

#### Monitoring
```bash
# Logs
tail -f logs/stage2_*.log

# WandB
# Project: esl-stage2-ordinal
# Metrics: loss, ordinal_loss, focal_loss, rank_loss, mae, f1, spearman
```

#### Expected Output
```
=========================================
✓ Stage 2 training completed successfully!
=========================================

Epoch 15/15:
  [Train] Loss: 0.543
  [Train] MAE: 1.05, F1: 0.58, Spearman: 0.78

  [Val] Loss: 0.612
  [Val] MAE: 1.12, F1: 0.62, Spearman: 0.76
  [Val] Edge Score F1: 0.42 (improved from 0.20!)

✓ Saved best checkpoint (F1: 0.62)
  Location: model/stage2_best.pth
```

#### Đánh giá cải thiện
```python
# Per-score F1
from utils.metrics import compute_metrics
import numpy as np

# Load predictions
targets = np.load('targets.npy')
preds = np.load('predictions.npy')

metrics = compute_metrics(targets, preds)
print(metrics['per_score_f1'])
# Should show improvement on edge scores (0-3, 8-10)
```

#### Troubleshooting

**F1 không cải thiện**:
- Kiểm tra data có đủ samples cho edge scores không
- Thử tăng focal_gamma: Edit `config.py` → `"focal_gamma": 3.0`
- Thử tăng ordinal_weight: `"ordinal_weight": 0.6`

**Curriculum learning không hiệu quả**:
- Thử train lâu hơn ở curriculum phase:
  ```python
  # config.py
  curriculum_schedule = {0: True, 5: False}  # 5 epochs coarse instead of 3
  ```

---

### **Bước 3: Stage 3 - Full Fine-Tuning**

#### Mục tiêu
End-to-end fine-tuning để đạt best performance.

#### Chạy training

**Basic (Fixed weights)**:
```bash
bash stage_3/run_stage3.sh

# Custom
bash stage_3/run_stage3.sh <stage2_checkpoint> <epochs> <batch_size> <lr>

# Ví dụ
bash stage_3/run_stage3.sh model/stage2_best.pth 30 32 1e-5
```

**Advanced (Với contrastive + adaptive weighting)**:
```bash
bash stage_3/run_stage3.sh model/stage2_best.pth 30 32 1e-5 true true
#                                                          ↑    ↑
#                                                   contrastive adaptive
```

#### Parameters
- **stage2_checkpoint**: Path to Stage 2 best checkpoint
- **epochs**: 25-40 (default: 30)
- **batch_size**: 16-32 (default: 32)
- **learning_rate**: 5e-6 đến 1e-4 (default: 1e-5)
  - **Quan trọng**: LR thấp vì unfreeze encoders!
- **use_contrastive**: true/false (maintain alignment từ Stage 1)
- **use_adaptive_weights**: true/false (adaptive task weighting)

#### Monitoring
```bash
# Logs
tail -f logs/stage3_*.log

# WandB
# Project: esl-stage3-full
# Metrics: loss, regression_loss, ordinal_loss, focal_loss, rank_loss,
#          contrastive_loss, mae, rmse, spearman, pearson, f1
```

#### Expected Output
```
=========================================
✓ Stage 3 training completed successfully!
=========================================

Epoch 30/30:
  [Train] Loss: 0.412
  [Train] MAE: 0.87, RMSE: 1.12, Spearman: 0.83

  [Val] Loss: 0.476
  [Val] MAE: 0.95, RMSE: 1.24, Spearman: 0.84
  [Val] Within ±0.5: 0.72, Within ±1.0: 0.89

✓ Saved best checkpoint (Spearman: 0.84)
  Location: model/stage3_best.pth

Expected results:
  - Spearman Correlation: 0.82-0.85
  - MAE: 0.9-1.0
  - Within ±0.5 Accuracy: 0.70+
```

#### Đánh giá chi tiết
```python
from utils.metrics import compute_metrics, print_metrics
import numpy as np

# Load
targets = np.load('targets.npy')
preds = np.load('predictions.npy')

# Metrics
metrics = compute_metrics(targets, preds)
print_metrics(metrics)

# Visualize
from utils.visualization import plot_predictions, plot_confusion_matrix
plot_predictions(targets, preds, save_path='results/predictions.png')
plot_confusion_matrix(targets, preds, save_path='results/confusion.png')
```

#### Troubleshooting

**Gradient explosion**:
```bash
# Check loss spike trong WandB
# Solution: Reduce LR
bash stage_3/run_stage3.sh model/stage2_best.pth 30 32 5e-6
```

**Overfitting**:
- Tăng augmentation probability:
  ```python
  # config.py
  AUGMENTATION_CONFIG = {
      "text": {"prob": 0.7, ...},
      "audio": {"prob": 0.7, ...}
  }
  ```
- Tăng dropout:
  ```python
  # train_W2VAudio_bycandidates.py
  model = ESLGradingModelByCandidatesWithAudio(
      pooling_dropout=0.4,  # từ 0.3
      regression_dropout=0.6  # từ 0.5
  )
  ```

**OOM (vì unfreeze all)**:
```bash
# Reduce batch size
bash stage_3/run_stage3.sh model/stage2_best.pth 30 16 1e-5

# Hoặc use gradient accumulation (edit trainer)
```

---

## 📊 So Sánh Kết Quả

### Metrics Comparison

| Metric | Baseline (Old) | Stage 1 | Stage 2 | Stage 3 (Target) |
|--------|----------------|---------|---------|------------------|
| **Spearman ρ** | 0.75 | - | 0.76-0.78 | **0.82-0.85** |
| **MAE** | 1.2 | - | 1.10-1.15 | **0.9-1.0** |
| **RMSE** | 1.5 | - | 1.35-1.40 | **1.15-1.25** |
| **Macro F1** | 0.45 | - | **0.60-0.65** | 0.65-0.70 |
| **Edge Score F1** | 0.20 | - | **0.40-0.45** | 0.45-0.50 |
| **Within ±0.5** | 0.55 | - | 0.65-0.68 | **0.70-0.75** |
| **Within ±1.0** | 0.80 | - | 0.85-0.87 | **0.88-0.92** |
| **Retrieval Acc** | - | **0.70-0.75** | - | - |

### Training Time

| Stage | Epochs | Batch Size | GPU | Time |
|-------|--------|------------|-----|------|
| Stage 1 | 10 | 64 | RTX 3090 | **2-3 giờ** |
| Stage 2 | 15 | 32 | RTX 3090 | **3-4 giờ** |
| Stage 3 | 30 | 32 | RTX 3090 | **6-8 giờ** |
| **Total** | - | - | - | **11-15 giờ** |

### Model Size

| Component | Baseline | New | Improvement |
|-----------|----------|-----|-------------|
| Text Encoder | 1.5B params | 0.5B params | **3× lighter** |
| Fusion Dim | 256 | 512 | **2× capacity** |
| Total Params | ~2.5B | ~1.5B | **40% reduction** |

---

## 🔍 Debugging & Diagnostics

### 1. Test Individual Components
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

### 2. Check Checkpoints
```python
import torch

# Stage 1
ckpt = torch.load('model/stage1_best.pth')
print(f"Stage 1 - Epoch: {ckpt['epoch']}, Loss: {ckpt['loss']:.4f}")

# Stage 2
ckpt = torch.load('model/stage2_best.pth')
print(f"Stage 2 - Epoch: {ckpt['epoch']}, F1: {ckpt.get('val_f1', 'N/A')}")

# Stage 3
ckpt = torch.load('model/stage3_best.pth')
print(f"Stage 3 - Epoch: {ckpt['epoch']}, Spearman: {ckpt.get('val_spearman', 'N/A')}")
```

### 3. Visualize Training
```bash
# WandB dashboard
wandb login
# Go to: https://wandb.ai/<your-username>/

# Hoặc plot locally
python -c "
from utils.visualization import plot_training_curves
plot_training_curves('logs/stage3_*.log', save_path='results/training_curves.png')
"
```

### 4. Error Analysis
```python
from utils.metrics import compute_metrics
from utils.visualization import plot_error_analysis
import numpy as np

targets = np.load('targets.npy')
preds = np.load('predictions.npy')

# Error analysis by score range
plot_error_analysis(targets, preds, save_path='results/error_analysis.png')

# Identify worst predictions
errors = np.abs(targets - preds)
worst_idx = np.argsort(errors)[-10:]  # Top 10 worst
print(f"Worst predictions:")
for idx in worst_idx:
    print(f"  True: {targets[idx]:.1f}, Pred: {preds[idx]:.1f}, Error: {errors[idx]:.2f}")
```

---

## 💡 Tips & Best Practices

### 1. Data Preparation
- ✅ Precompute audio features nếu có thể → tăng tốc 3-4×
- ✅ Verify tất cả audio files exist trước khi train
- ✅ Balance train/val split theo score distribution
- ✅ Check outliers: scores ngoài range [0, 10]

### 2. Training
- ✅ **Always start with Stage 1** → không skip!
- ✅ Monitor WandB để catch issues sớm
- ✅ Save checkpoints thường xuyên
- ✅ Use mixed precision (AMP) để tăng tốc
- ✅ Gradient clipping trong Stage 3 (max_norm=1.0)

### 3. Hyperparameter Tuning
- ✅ Stage 1: Temperature (0.05-0.1) quan trọng nhất
- ✅ Stage 2: Focal gamma (2.0-3.0) cho class imbalance
- ✅ Stage 3: Learning rate (5e-6 đến 1e-5) critical!
- ✅ Batch size: Càng lớn càng tốt (trong giới hạn GPU)

### 4. Evaluation
- ✅ Đánh giá trên nhiều metrics: MAE, Spearman, F1
- ✅ Check per-score performance, đặc biệt edge scores
- ✅ Visualize predictions vs targets
- ✅ Confusion matrix để identify systematic errors

### 5. Common Mistakes
- ❌ **Skip Stage 1**: Alignment rất quan trọng!
- ❌ **LR quá cao ở Stage 3**: Sẽ destroy pre-trained knowledge
- ❌ **Không dùng audio masks**: Padding gây noise
- ❌ **Ignore class imbalance**: Bias về điểm giữa
- ❌ **Overfit**: Monitor val metrics, use augmentation

---

## 📖 Advanced Topics

### 1. Precomputing Audio Features (Highly Recommended)
```bash
# TODO: Implement preprocessing/precompute_audio_features.py
# Benefits: 3-4× faster training
python preprocessing/precompute_audio_features.py \
    --data_dir /path/to/data \
    --output_dir /path/to/cache \
    --num_workers 8
```

### 2. Custom Loss Weights
Edit `config.py`:
```python
STAGE3_CONFIG = {
    "regression_weight": 1.5,  # Emphasize regression
    "ordinal_weight": 0.2,     # Reduce ordinal
    "focal_weight": 0.1,
    "rank_weight": 0.05,
    "contrastive_weight": 0.15  # Maintain alignment
}
```

### 3. Ensemble Models
```python
# Train multiple Stage 3 models với different seeds/hyperparams
models = [
    load_model('model/stage3_seed42.pth'),
    load_model('model/stage3_seed123.pth'),
    load_model('model/stage3_seed456.pth'),
]

# Ensemble predictions
preds = [model(input) for model in models]
final_pred = np.mean(preds, axis=0)
```

### 4. Test-Time Augmentation (TTA)
```python
def predict_with_tta(model, text, audio, num_augments=5):
    preds = []
    for _ in range(num_augments):
        # Apply random augmentation
        aug_text = augment_text(text)
        aug_audio = augment_audio(audio)
        pred = model(aug_text, aug_audio)
        preds.append(pred)
    return np.mean(preds)
```

---

## 🐛 Known Issues & Solutions

### Issue 1: CUDA OOM
**Solution**:
- Reduce batch size
- Enable gradient checkpointing
- Use fp16 mixed precision
- Reduce num_chunks (10 → 8)

### Issue 2: WandB Login Fails
**Solution**:
```bash
wandb login --relogin
# Or disable wandb
export WANDB_MODE=disabled
```

### Issue 3: Librosa Audio Loading Slow
**Solution**:
- Precompute audio features (recommended)
- Use caching: `AUDIO_CONFIG["use_cache"] = True`
- Reduce num_workers nếu I/O bottleneck

### Issue 4: Stage 2/3 Không Load Stage 1/2
**Solution**:
```bash
# Check checkpoint path
ls -lh model/stage1_best.pth
ls -lh model/stage2_best.pth

# Verify checkpoint valid
python -c "import torch; print(torch.load('model/stage1_best.pth').keys())"
```

---

## 📞 Support & Contact

Nếu gặp vấn đề:
1. ✅ Check QUICKSTART.md troubleshooting section
2. ✅ Review logs: `logs/stage*_*.log`
3. ✅ Test individual components (see Debugging section)
4. ✅ Check WandB dashboard for training anomalies
5. ✅ Verify config.py settings match implementation

---

## 📚 References

### Papers
1. **CLIP** (Contrastive Learning): [Radford et al., 2021](https://arxiv.org/abs/2103.00020)
2. **SimCLR** (InfoNCE Loss): [Chen et al., 2020](https://arxiv.org/abs/2002.05709)
3. **CORAL** (Ordinal Regression): [Cao et al., 2019](https://arxiv.org/abs/1901.07884)
4. **Focal Loss**: [Lin et al., 2017](https://arxiv.org/abs/1708.02002)
5. **Multi-Task Uncertainty Weighting**: [Kendall et al., 2018](https://arxiv.org/abs/1705.07115)
6. **SpecAugment**: [Park et al., 2019](https://arxiv.org/abs/1904.08779)

### Models
- **Qwen2.5-0.5B**: [Qwen Team](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
- **Wav2Vec2**: [Baevski et al., 2020](https://arxiv.org/abs/2006.11477)

---

## 🏆 Summary

### Điểm Mạnh Của Pipeline Mới

1. ✅ **Nhẹ hơn 3×**: Qwen2.5-0.5B thay vì Qwen2-1.5B
2. ✅ **Fusion tốt hơn**: 512D thay vì 256D
3. ✅ **Alignment rõ ràng**: Stage 1 contrastive learning
4. ✅ **Xử lý imbalance**: Ordinal + Focal loss
5. ✅ **Curriculum learning**: Coarse-to-fine training
6. ✅ **End-to-end fine-tuning**: Unfreeze all ở Stage 3
7. ✅ **Audio masks chính xác**: Padding được xử lý đúng
8. ✅ **Residual connections**: Gradient flow tốt hơn
9. ✅ **Comprehensive metrics**: MAE, F1, Spearman, per-score
10. ✅ **Production-ready**: Logging, checkpointing, visualization

### Expected Improvements

| Aspect | Old | New | Gain |
|--------|-----|-----|------|
| Spearman | 0.75 | **0.82-0.85** | +7-10 points |
| MAE | 1.2 | **0.9-1.0** | -20% |
| Edge Score F1 | 0.20 | **0.40-0.45** | +100% |
| Inference Speed | Baseline | **3× faster** | 3× |
| Model Size | 2.5B | **1.5B** | 40% smaller |

---

**Happy Training! 🚀**

*Last Updated: 2025-01-06*
