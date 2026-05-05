#!/bin/bash

#############################################################################
# Complete Preprocessing Pipeline
# Chạy tất cả bước chuẩn bị trước khi train
#############################################################################

echo "==========================================="
echo "Preprocessing Pipeline"
echo "==========================================="
echo ""

# Set environment
export PYTHONPATH="/home/user06/sondinh2:$PYTHONPATH"

# Step 1: Verify Setup
echo "Step 1: Verifying setup..."
echo "-------------------------------------------"
python preprocessing/verify_setup.py

if [ $? -ne 0 ]; then
    echo ""
    echo "❌ Setup verification failed!"
    echo "Please fix issues above before continuing."
    exit 1
fi

echo ""
echo "✅ Setup verification passed!"
echo ""

# Step 2: Ask about precomputation
echo "Step 2: Audio Feature Precomputation"
echo "-------------------------------------------"
echo "Precomputing audio features speeds up training by 3-4×"
echo "This will take 15-30 minutes but saves hours during training."
echo ""
read -p "Do you want to precompute audio features? (y/n): " -n 1 -r
echo ""

if [[ $REPLY =~ ^[Yy]$ ]]; then
    echo ""
    echo "Starting audio precomputation..."

    # Ask for test mode
    read -p "Test mode (process only 10 files)? (y/n): " -n 1 -r
    echo ""

    if [[ $REPLY =~ ^[Yy]$ ]]; then
        python preprocessing/precompute_audio_features.py --test
    else
        python preprocessing/precompute_audio_features.py
    fi

    if [ $? -eq 0 ]; then
        echo ""
        echo "✅ Audio precomputation complete!"
    else
        echo ""
        echo "❌ Audio precomputation failed!"
        echo "Training will still work but will be slower."
    fi
else
    echo ""
    echo "⚠️  Skipping audio precomputation."
    echo "Training will be 3-4× slower without cached features."
fi

# Summary
echo ""
echo "==========================================="
echo "Preprocessing Complete!"
echo "==========================================="
echo ""
echo "✅ Setup verified"
echo "✅ Directories created"

# Check if cache exists
CACHE_COUNT=$(ls -1 audio_cache/*.pkl 2>/dev/null | wc -l)
if [ $CACHE_COUNT -gt 0 ]; then
    echo "✅ Audio features cached ($CACHE_COUNT files)"
else
    echo "⚠️  No cached audio features (training will be slower)"
fi

echo ""
echo "🚀 Ready to train!"
echo ""
echo "Next steps:"
echo "  1. Stage 1: bash stage_1/run_stage1.sh"
echo "  2. Stage 2: bash stage_2/run_stage2.sh"
echo "  3. Stage 3: bash stage_3/run_stage3.sh"
echo ""
echo "For more info: cat preprocessing/README.md"
echo ""
