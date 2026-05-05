#!/bin/bash

#############################################################################
# Stage 3: Full Fine-Tuning Training Script
#############################################################################

echo "==========================================="
echo "Stage 3: Full Fine-Tuning Training"
echo "==========================================="

# Set environment variables
export PYTHONPATH="/home/user06/sondinh2:$PYTHONPATH"
export CUDA_VISIBLE_DEVICES=0

# Default parameters
STAGE2_CHECKPOINT=${1:-"model/stage2_best.pth"}
EPOCHS=${2:-1}
BATCH_SIZE=${3:-32}
LR=${4:-1e-6}
USE_CONTRASTIVE=${5:-false}
USE_ADAPTIVE=${6:-false}
AUGMENT_TRAIN=${7:-true}
AGGRESSIVE_AUGMENT=${8:-false}

echo ""
echo "Configuration:"
echo "  Stage 2 Checkpoint: $STAGE2_CHECKPOINT"
echo "  Epochs: $EPOCHS"
echo "  Batch Size: $BATCH_SIZE"
echo "  Learning Rate: $LR"
echo "  Use Contrastive: $USE_CONTRASTIVE"
echo "  Use Adaptive Weights: $USE_ADAPTIVE"
echo "  Use Augment Train: $AUGMENT_TRAIN"
echo "  Use Agressive Augment: $AGGRESSIVE_AUGMENT"
echo ""

# Check if Stage 2 checkpoint exists
if [ ! -f "$STAGE2_CHECKPOINT" ]; then
    echo "ERROR: Stage 2 checkpoint not found at $STAGE2_CHECKPOINT"
    echo "Please run Stage 2 first: bash stage_2/run_stage2.sh"
    exit 1
fi

# Check CUDA
python3 -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'GPU count: {torch.cuda.device_count()}')"

echo ""
echo "Starting training..."
echo ""

# Build command
CMD="python3 stage_3/stage3_trainer.py \
    --stage2_checkpoint $STAGE2_CHECKPOINT \
    --epochs $EPOCHS \
    --batch_size $BATCH_SIZE \
    --lr $LR"

# Add optional flags
if [ "$USE_CONTRASTIVE" = "true" ]; then
    CMD="$CMD --use_contrastive"
fi

if [ "$USE_ADAPTIVE" = "true" ]; then
    CMD="$CMD --use_adaptive_weights"
fi

if [ "AUGMENT_TRAIN" = "true" ]; then
    CMD="$CMD --augment_train"
fi

if [ "$USE_ADAPTIVE" = "true" ]; then
    CMD="$CMD --aggresive_augment"
fi

# Run training
eval $CMD

# Check exit code
if [ $? -eq 0 ]; then
    echo ""
    echo "==========================================="
    echo "✓ Stage 3 training completed successfully!"
    echo "==========================================="
    echo ""
    echo "Expected results:"
    echo "  - Spearman Correlation: 0.82-0.85"
    echo "  - MAE: 0.9-1.0"
    echo "  - Within ±0.5 Accuracy: 0.70+"
    echo ""
    echo "Next steps:"
    echo "  1. Check wandb for training curves"
    echo "  2. Evaluate on test set"
    echo "  3. Perform error analysis"
    echo "  4. Consider ensemble if needed"
    echo ""
else
    echo ""
    echo "==========================================="
    echo "✗ Stage 3 training failed!"
    echo "==========================================="
    echo ""
    echo "Troubleshooting:"
    echo "  1. Check logs in ./logs/"
    echo "  2. Verify Stage 2 checkpoint exists"
    echo "  3. Check GPU memory (reduce batch size if OOM)"
    echo "  4. Verify data paths in config.py"
    echo "  5. Check learning rate (might be too high/low)"
    echo ""
    exit 1
fi
