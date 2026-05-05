#!/bin/bash

#############################################################################
# Stage 1: Contrastive Text-Audio Alignment Training Script
#############################################################################

echo "=========================================="
echo "Stage 1: Contrastive Alignment Training"
echo "=========================================="

# Set environment variables
export PYTHONPATH="/home/user06/sondinh2:$PYTHONPATH"
export CUDA_VISIBLE_DEVICES=0  # Use GPU 0, change if needed

# Default parameters (can be overridden by command line args)
EPOCHS=${1:-10}
BATCH_SIZE=${2:-64}
LR=${3:-5e-4}
TEMPERATURE=${4:-0.07}

echo ""
echo "Configuration:"
echo "  Epochs: $EPOCHS"
echo "  Batch Size: $BATCH_SIZE"
echo "  Learning Rate: $LR"
echo "  Temperature: $TEMPERATURE"
echo ""

# Check if CUDA is available
python3 -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'GPU count: {torch.cuda.device_count()}')"

echo ""
echo "Starting training..."
echo ""

# Run training
python3 stage_1/stage1_trainer.py \
    --epochs $EPOCHS \
    --batch_size $BATCH_SIZE \
    --lr $LR \
    --temperature $TEMPERATURE

# Check exit code
if [ $? -eq 0 ]; then
    echo ""
    echo "=========================================="
    echo "✓ Stage 1 training completed successfully!"
    echo "=========================================="
    echo ""
    echo "Next steps:"
    echo "  1. Check wandb for training curves"
    echo "  2. Verify retrieval accuracy >70%"
    echo "  3. Run Stage 2: bash stage_2/run_stage2.sh"
    echo ""
else
    echo ""
    echo "=========================================="
    echo "✗ Stage 1 training failed!"
    echo "=========================================="
    echo ""
    echo "Troubleshooting:"
    echo "  1. Check logs in ./logs/"
    echo "  2. Verify data paths in config.py"
    echo "  3. Check GPU memory (reduce batch size if OOM)"
    echo "  4. Ensure audio files are accessible"
    echo ""
    exit 1
fi
