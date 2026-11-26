#!/usr/bin/env bash
set -e

mkdir -p data/input output

echo "Step 1: Generating 200 test images (512x512 PGM)..."
python3 scripts/generate_dataset.py

echo "Step 2: Building CUDA batch image processor..."
make

echo "Step 3: Running CUDA pipeline on all 200 images..."
./bin/image_processor --input_dir data/input --output_dir output --filter both | tee output/execution_log.txt

echo "Done! Log saved to output/execution_log.txt"
