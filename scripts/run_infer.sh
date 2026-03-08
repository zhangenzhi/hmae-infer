#!/bin/bash
# HMAE Inference Script
# Usage:
#   bash scripts/run_infer.sh <image_path> [checkpoint_path] [mode]
#
# Examples:
#   bash scripts/run_infer.sh /path/to/image.png
#   bash scripts/run_infer.sh /path/to/image.png /path/to/checkpoint.pth reconstruct
#   bash scripts/run_infer.sh /path/to/images_dir/ /path/to/checkpoint.pth mae

IMAGE_PATH=${1:?"Usage: $0 <image_path_or_dir> [checkpoint_path] [mode]"}
CHECKPOINT=${2:-"./checkpoints/latest_checkpoint.pth"}
MODE=${3:-"reconstruct"}

cd "$(dirname "$0")/.."

# Determine if input is a file or directory
if [ -d "$IMAGE_PATH" ]; then
    python infer.py \
        --config configs/infer_hmae_vit_b.yaml \
        --image_dir "$IMAGE_PATH" \
        --checkpoint "$CHECKPOINT" \
        --mode "$MODE"
else
    python infer.py \
        --config configs/infer_hmae_vit_b.yaml \
        --image "$IMAGE_PATH" \
        --checkpoint "$CHECKPOINT" \
        --mode "$MODE"
fi
