#!/bin/bash

#############################################################################
# Stage 2: Ordinal Regression with Curriculum Learning Training Script
#############################################################################

echo "==========================================="
echo "Stage 2: Ordinal Regression Training"
echo "==========================================="

# Set environment variables
export PYTHONPATH="/home/user06/sondinh2:$PYTHONPATH"
export CUDA_VISIBLE_DEVICES=0

# Default parameters
STAGE1_CHECKPOINT=${1:-"model/stage1_best.pth"}
EPOCHS=${2:-15}
BATCH_SIZE=${3:-32}
LR=${4:-3e-4}

echo ""
echo "Configuration:"
echo "  Stage 1 Checkpoint: $STAGE1_CHECKPOINT"
echo "  Epochs: $EPOCHS"
echo "  Batch Size: $BATCH_SIZE"
echo "  Learning Rate: $LR"
echo ""

# Check if Stage 1 checkpoint exists
if [ ! -f "$STAGE1_CHECKPOINT" ]; then
    echo "ERROR: Stage 1 checkpoint not found at $STAGE1_CHECKPOINT"
    echo "Please run Stage 1 first: bash stage_1/run_stage1.sh"
    exit 1
fi

# Check CUDA
python3 -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'GPU count: {torch.cuda.device_count()}')"

echo ""
echo "Starting training..."
echo ""

# Run training
python3 stage_2/stage2_trainer.py \
    --stage1_checkpoint $STAGE1_CHECKPOINT \
    --epochs $EPOCHS \
    --batch_size $BATCH_SIZE \
    --lr $LR

# Check exit code
if [ $? -eq 0 ]; then
    echo ""
    echo "==========================================="
    echo "✓ Stage 2 training completed successfully!"
    echo "==========================================="
    echo ""
    echo "Next steps:"
    echo "  1. Check wandb for training curves"
    echo "  2. Verify macro F1 improved (target: >0.60)"
    echo "  3. Check edge score F1 (target: >0.40)"
    echo "  4. Run Stage 3: bash stage_3/run_stage3.sh"
    echo ""
else
    echo ""
    echo "==========================================="
    echo "✗ Stage 2 training failed!"
    echo "==========================================="
    echo ""
    echo "Troubleshooting:"
    echo "  1. Check logs in ./logs/"
    echo "  2. Verify Stage 1 checkpoint exists"
    echo "  3. Check GPU memory (reduce batch size if OOM)"
    echo "  4. Verify data paths in config.py"
    echo ""
    exit 1
fi
