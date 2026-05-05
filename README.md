# ESL Speaking Scoring System - 3-Stage Training Pipeline

## 📋 Tổng Quan

Hệ thống chấm điểm tiếng Anh nói tự động với kiến trúc cải tiến và pipeline training 3 giai đoạn.

### Các Cải Tiến Chính

1. **Text Encoder Nhẹ Hơn**: Qwen/Qwen2.5-0.5B-Instruct (896D) thay vì Alibaba-NLP/gte-Qwen2.5-1.5B (1536D)
2. **Fusion Space Lớn Hơn**: d_fuse=512 (thay vì 256) để giảm thắt cổ chai thông tin
3. **Contrastive Projection Heads**: Cho Stage 1 alignment
4. **Adapter Layers**: 2-layer Transformer adapters cho text và audio
5. **Learnable Fusion Weights**: Trọng số α·text + β·audio học được
6. **Audio Attention Masks**: Xử lý đúng padding chunks
7. **Residual Connections**: Trong tất cả fusion layers

## 📁 Cấu Trúc Project

```
/home/user06/sondinh2/
├── train_W2VAudio_bycandidates.py   # ✅ Model architecture đã update
├── config.py                         # ✅ Tất cả hyperparameters
├── text_processing.py                # ✅ Copied từ QM
├── requirements.txt                  # ✅ Dependencies
│
├── utils/
│   ├── audio_processor.py           # ✅ Dynamic chunking, caching
│   ├── metrics.py                   # ✅ Comprehensive metrics
│   ├── text_processor.py            # ⏳ TODO
│   ├── augmentation.py              # ⏳ TODO
│   └── visualization.py             # ⏳ TODO
│
├── stage_1/                         # ⏳ Contrastive Alignment
│   ├── stage1_model.py
│   ├── contrastive_loss.py
│   ├── stage1_dataloader.py
│   ├── stage1_trainer.py
│   └── run_stage1.sh
│
├── stage_2/                         # ⏳ Ordinal Learning
│   ├── stage2_model.py
│   ├── ordinal_loss.py
│   ├── stage2_dataloader.py
│   ├── stage2_trainer.py
│   └── run_stage2.sh
│
├── stage_3/                         # ⏳ Full Pipeline
│   ├── stage3_model.py
│   ├── combined_loss.py
│   ├── stage3_dataloader.py
│   ├── stage3_trainer.py
│   └── run_stage3.sh
│
├── preprocessing/                   # ⏳ One-time preprocessing
│   ├── precompute_audio_features.py
│   └── analyze_data_distribution.py
│
└── [model, logs, results, wandb]/  # Output directories
```

## 🚀 Quick Start

### 1. Cài Đặt Dependencies

```bash
cd /home/user06/sondinh2
pip install -r requirements.txt
```

### 2. Phân Tích Dữ Liệu (Tùy chọn)

```bash
python preprocessing/analyze_data_distribution.py
```

### 3. Pre-compute Audio Features (Khuyến nghị)

```bash
python preprocessing/precompute_audio_features.py
```

### 4. Training Pipeline

```bash
# Stage 1: Contrastive Alignment
bash stage_1/run_stage1.sh

# Stage 2: Ordinal Regression
bash stage_2/run_stage2.sh

# Stage 3: Full Pipeline
bash stage_3/run_stage3.sh
```

## 📊 3-Stage Training Pipeline

### **Stage 1: Contrastive Text-Audio Alignment**

**Mục tiêu**: Align text encoder và audio encoder trong không gian embedding chung

**Approach**:
- InfoNCE contrastive loss (temperature=0.07)
- Positive pairs: transcript ↔ audio của cùng thí sinh
- Hard negatives: thí sinh khác có điểm gần nhau (±0.5)
- Freeze cả 2 encoder, chỉ train projection heads

**Config** (`config.py`):
```python
STAGE1_CONFIG = {
    "batch_size": 64,
    "epochs": 10,
    "learning_rate": 5e-4,
    "temperature": 0.07,
}
```

**Kết quả kỳ vọng**: Text-audio retrieval accuracy >70%

---

### **Stage 2: Ordinal Score Understanding**

**Mục tiêu**: Học quan hệ thứ tự giữa các mức điểm

**Approach**:
- Curriculum learning: 5 levels (epochs 1-10) → 21 bins (epochs 11-15)
- Ordinal regression + Focal loss (γ=2.0)
- Unfreeze audio projection + adapters
- Mixup (α=0.2) + label smoothing (ε=0.1)

**Config**:
```python
STAGE2_CONFIG = {
    "batch_size": 32,
    "epochs": 15,
    "learning_rate": 3e-4,
    "focal_gamma": 2.0,
}
```

**Kết quả kỳ vọng**: Per-score F1 cân bằng hơn, giảm bias về điểm giữa

---

### **Stage 3: Fine-Grained Score Prediction**

**Mục tiêu**: Full pipeline training cho scoring chính xác 0.5 điểm

**Approach**:
- Multi-task loss: ordinal (0.4) + distribution (0.3) + regression (0.2) + contrastive (0.1)
- Unfreeze tất cả layers (có thể dùng LoRA cho audio encoder)
- Gradient accumulation (effective batch=64)
- Test-time augmentation (TTA)

**Config**:
```python
STAGE3_CONFIG = {
    "batch_size": 16,
    "gradient_accumulation_steps": 4,
    "epochs": 30,
    "learning_rate": 1e-4,
}
```

**Kết quả kỳ vọng**: Spearman correlation 0.82-0.85, MAE < 1.0

## 🔧 Các File Cần Implement

### ⏳ **utils/text_processor.py**

```python
"""
Text Processing Utilities
- Better prompting với question type tokens
- Tokenization helpers
"""

class TextProcessor:
    def format_text(self, texts, question_types, criterion):
        """
        Format: <|question_type_1|> {text_1} <|sep|> ... <|criterion|> grammar
        """
        pass

    def tokenize_batch(self, texts, tokenizer, max_length=8192):
        """Batch tokenization với padding/truncation"""
        pass
```

### ⏳ **utils/augmentation.py**

```python
"""
Data Augmentation for Text and Audio
"""

# Text augmentation
def synonym_replacement(text, n=3):
    """Replace n words with synonyms"""
    pass

def random_deletion(text, p=0.1):
    """Randomly delete words with probability p"""
    pass

# Audio augmentation
def speed_perturbation(audio, sr, factors=[0.9, 1.1]):
    """Change audio speed"""
    pass

def add_noise(audio, noise_factor=0.005):
    """Add Gaussian noise"""
    pass

def spec_augment(audio, sr):
    """Apply SpecAugment (freq + time masking)"""
    pass
```

### ⏳ **utils/visualization.py**

```python
"""
Visualization Utilities
"""

def plot_attention_heatmap(attention_weights, save_path):
    """Plot cross-modal attention heatmaps"""
    pass

def plot_score_distribution(predictions, targets, save_path):
    """Plot predicted vs ground truth score distributions"""
    pass

def plot_confusion_matrix(predictions, targets, save_path):
    """Plot confusion matrix for rounded scores"""
    pass
```

### ⏳ **preprocessing/precompute_audio_features.py**

**Mục đích**: Pre-compute Wav2Vec2 embeddings để tăng tốc training

```python
"""
Pre-compute and cache audio features
"""

import torch
from transformers import Wav2Vec2Model, Wav2Vec2Processor
from utils.audio_processor import AudioProcessor
import pandas as pd
from tqdm import tqdm

def precompute_features():
    # Load model
    audio_model = Wav2Vec2Model.from_pretrained("jonatasgrosman/wav2vec2-large-xlsr-53-english")
    processor = Wav2Vec2Processor.from_pretrained("jonatasgrosman/wav2vec2-large-xlsr-53-english")

    # Load data
    df = pd.read_csv("/home/user06/data/Speaking_VSTEP/.../train_data.csv")

    # Process each audio file
    for idx, row in tqdm(df.iterrows()):
        audio_paths = eval(row['absolute_paths'])  # List of 3 paths
        for path in audio_paths:
            # Load and process
            audio_processor = AudioProcessor(...)
            audio_tensor, mask = audio_processor.process_audio_file(path)

            # Extract features
            with torch.no_grad():
                features = audio_model(audio_tensor).last_hidden_state

            # Save to cache
            cache_path = audio_processor.get_cache_path(path)
            torch.save({'features': features, 'mask': mask}, cache_path)

if __name__ == "__main__":
    precompute_features()
```

### ⏳ **Stage 1: Contrastive Learning**

**stage_1/contrastive_loss.py**:
```python
"""
InfoNCE Contrastive Loss
"""

import torch
import torch.nn.functional as F

class InfoNCELoss(nn.Module):
    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, text_embeddings, audio_embeddings):
        """
        Args:
            text_embeddings: [batch, dim] - normalized
            audio_embeddings: [batch, dim] - normalized
        Returns:
            loss: scalar
        """
        batch_size = text_embeddings.size(0)

        # Compute similarity matrix [batch, batch]
        sim_matrix = torch.matmul(text_embeddings, audio_embeddings.T) / self.temperature

        # Labels: diagonal elements are positives
        labels = torch.arange(batch_size, device=sim_matrix.device)

        # Bidirectional loss
        loss_t2a = F.cross_entropy(sim_matrix, labels)
        loss_a2t = F.cross_entropy(sim_matrix.T, labels)

        return (loss_t2a + loss_a2t) / 2
```

**stage_1/stage1_dataloader.py**:
```python
"""
DataLoader for Contrastive Learning
"""

class ContrastiveDataset(Dataset):
    def __init__(self, dataframe, ...):
        # Similar to ESLDatasetByCandidatesWithAudio
        # But generate positive/negative pairs
        pass

    def __getitem__(self, idx):
        # Return: positive pair + hard negatives
        return {
            'text_pos': ...,
            'audio_pos': ...,
            'text_neg': [...],  # List of negatives
            'audio_neg': [...],
        }
```

**stage_1/stage1_trainer.py**:
```python
"""
Training loop for Stage 1
"""

class Stage1Trainer:
    def train(self):
        for epoch in range(self.epochs):
            for batch in self.train_loader:
                # Get embeddings
                text_emb, audio_emb = self.model.get_contrastive_embeddings(...)

                # Contrastive loss
                loss = self.criterion(text_emb, audio_emb)

                # Backward
                loss.backward()
                self.optimizer.step()

            # Evaluate retrieval accuracy
            self.evaluate_retrieval()
```

**stage_1/run_stage1.sh**:
```bash
#!/bin/bash

python stage_1/stage1_trainer.py \
    --config config.py \
    --stage 1 \
    --epochs 10 \
    --batch_size 64 \
    --lr 5e-4
```

### ⏳ **Stage 2: Ordinal Regression**

**stage_2/ordinal_loss.py**:
```python
"""
Ordinal Regression + Focal Loss
"""

class OrdinalLoss(nn.Module):
    def forward(self, logits, targets, num_levels=21):
        """
        Ordinal loss: predict cumulative probabilities
        """
        # Convert to binary cumulative targets
        # Target 5 → [1,1,1,1,1,0,0,...,0]
        pass

class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits, targets):
        """Focal loss for imbalanced classification"""
        ce_loss = F.cross_entropy(logits, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss

        if self.alpha is not None:
            focal_loss = self.alpha[targets] * focal_loss

        return focal_loss.mean()
```

**stage_2/stage2_trainer.py**:
```python
"""
Training loop for Stage 2 with curriculum learning
"""

class Stage2Trainer:
    def train(self):
        for epoch in range(self.epochs):
            # Curriculum: epochs 1-10 use 5 levels, 11-15 use 21 bins
            if epoch < 10:
                num_levels = 5
            else:
                num_levels = 21

            for batch in self.train_loader:
                # Forward
                outputs = self.model(...)

                # Multi-task loss
                ordinal_loss = self.ordinal_criterion(outputs['logits'], targets, num_levels)
                focal_loss = self.focal_criterion(outputs['logits'], targets)

                loss = 0.5 * ordinal_loss + 0.5 * focal_loss

                # Backward
                loss.backward()
```

### ⏳ **Stage 3: Full Pipeline**

**stage_3/combined_loss.py**:
```python
"""
Multi-task loss for Stage 3
"""

class CombinedLoss(nn.Module):
    def __init__(self, weights):
        super().__init__()
        self.weights = weights  # {ordinal, distribution, regression, contrastive}

    def forward(self, outputs, targets, text_emb, audio_emb):
        # Ordinal loss
        ordinal_loss = ordinal_criterion(outputs['logits'], targets)

        # Distribution matching (KL)
        soft_targets = create_soft_targets(targets)
        kl_loss = F.kl_div(F.log_softmax(outputs['logits']), soft_targets)

        # Regression (L1)
        reg_loss = F.l1_loss(outputs['expected_score'], targets)

        # Contrastive (maintain alignment)
        contrastive_loss = contrastive_criterion(text_emb, audio_emb)

        # Combine
        total_loss = (
            self.weights['ordinal'] * ordinal_loss +
            self.weights['distribution'] * kl_loss +
            self.weights['regression'] * reg_loss +
            self.weights['contrastive'] * contrastive_loss
        )

        return total_loss, {
            'ordinal': ordinal_loss.item(),
            'kl': kl_loss.item(),
            'regression': reg_loss.item(),
            'contrastive': contrastive_loss.item()
        }
```

## 📈 Monitoring & Evaluation

### WandB Logging

Tất cả 3 stages đều log vào WandB:

```python
wandb.init(
    project=f"esl-stage{stage}",
    config=config
)

# Log metrics mỗi epoch
wandb.log({
    "train_loss": ...,
    "val_mae": ...,
    "val_correlation": ...,
})
```

### Evaluation

Sau mỗi stage, chạy evaluation:

```python
from utils.metrics import compute_all_metrics, print_metrics

# Get predictions
predictions, targets = evaluate_model(model, test_loader)

# Compute metrics
metrics = compute_all_metrics(predictions, targets)

# Print
print_metrics(metrics, title=f"Stage {stage} Results")

# Save to CSV
df = create_metrics_dataframe(metrics)
df.to_csv(f"results/stage{stage}_metrics.csv")
```

## 🐛 Debugging Tips

### 1. Kiểm tra Audio Loading

```python
from utils.audio_processor import AudioProcessor

processor = AudioProcessor(...)
audio, mask = processor.process_audio_file(path)

print(f"Audio shape: {audio.shape}")  # Should be [num_chunks, chunk_samples]
print(f"Mask: {mask}")  # Should have 1s for valid chunks, 0s for padding
print(f"Valid chunks: {mask.sum()}")
```

### 2. Kiểm tra Model Forward Pass

```python
model = ESLGradingModelByCandidatesWithAudio(...)
model.eval()

# Test with dummy data
input_ids = torch.randint(0, 1000, (2, 100))
attention_mask = torch.ones(2, 100)
audio = torch.randn(2, 10, 480000)
audio_mask = torch.ones(2, 10)

outputs = model(input_ids, attention_mask, audio, audio_mask)
print(outputs.keys())  # ['logits', 'probs', 'expected_score']
print(outputs['expected_score'])  # Should be in [0, 10]
```

### 3. Kiểm tra Fusion Weights

```python
# Sau khi train, xem fusion weights
print(f"Text weight: {model.fusion_weight_text.item()}")
print(f"Audio weight: {model.fusion_weight_audio.item()}")

# Nếu audio_weight << text_weight, model đang rely nhiều vào text
# → Cần tăng contrastive weight hoặc unfreeze audio encoder
```

## 📊 Kết Quả Kỳ Vọng

| Stage | Metric | Baseline | Expected |
|-------|--------|----------|----------|
| 1 | Text→Audio Retrieval | N/A | >70% |
| 1 | Audio→Text Retrieval | N/A | >70% |
| 2 | Macro F1 | 0.45 | 0.60+ |
| 2 | Edge Score F1 (0, 0.5, 9.5, 10) | 0.20 | 0.40+ |
| 3 | Spearman Correlation | 0.75 | 0.82-0.85 |
| 3 | MAE | 1.2 | 0.9-1.0 |
| 3 | Within ±0.5 Accuracy | 0.55 | 0.70+ |

## 🔄 Next Steps

1. ✅ Model architecture đã update
2. ✅ Config file với tất cả hyperparameters
3. ✅ Audio processor với dynamic chunking + caching
4. ✅ Comprehensive metrics
5. ⏳ Implement remaining utils (augmentation, visualization)
6. ⏳ Implement Stage 1 contrastive learning
7. ⏳ Implement Stage 2 ordinal regression
8. ⏳ Implement Stage 3 full pipeline
9. ⏳ Run preprocessing to cache audio features
10. ⏳ Train và evaluate từng stage

## 📞 Support

Nếu gặp vấn đề:
1. Check config.py xem paths có đúng không
2. Verify audio files có thể load được
3. Check GPU memory (giảm batch size nếu OOM)
4. Xem WandB logs để debug

## 📚 References

- InfoNCE Loss: [SimCLR paper](https://arxiv.org/abs/2002.05709)
- Ordinal Regression: [CORAL paper](https://arxiv.org/abs/1901.07884)
- Focal Loss: [Focal Loss paper](https://arxiv.org/abs/1708.02002)
- Qwen2.5: [Qwen2.5 docs](https://github.com/QwenLM/Qwen2.5)
- Wav2Vec2: [Wav2Vec2 paper](https://arxiv.org/abs/2006.11477)

---

**Good luck với training! 🚀**
