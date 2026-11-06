#!/usr/bin/env bash
set -e

echo "=== Starting Full Benchmark Protocol (Hirota-BiNN + Baselines) ==="
python src/train.py --model all --epochs 50 --batch-size 64 --lr 0.001 --device auto

echo "=== Packaging Results and Checkpoints ==="
python package_results.py

echo "=== All Experiments Completed Successfully ==="
