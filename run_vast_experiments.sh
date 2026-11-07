#!/usr/bin/env bash
# run_vast_experiments.sh
# Complete experimental execution script tailored for Vast.ai cloud instances
set -e

echo "=========================================================="
echo " Hirota-BiNN Benchmark & Ablation Suite on Vast.ai"
echo "=========================================================="

# 1. Environment & Dependencies setup
echo "[1/4] Checking Python environment and dependencies..."
python -m pip install --upgrade pip
pip install -r requirements.txt

# 2. Run Sub-Component Ablation Study (5 configurations)
echo ""
echo "[2/4] Running Sub-Component Ablation Experiments (50 Epochs, GPU)..."

# Ablation 1: Full Proposed Hirota-BiNN v2
python src/train.py --model hirota_v2 --ablation full --epochs 50 --device auto --seed 42 --run-name ablation_full

# Ablation 2: Without Differential Channel (w/o z_diff)
python src/train.py --model hirota_v2 --ablation no_diff --epochs 50 --device auto --seed 42 --run-name ablation_no_diff

# Ablation 3: Without Multiplicative Channel (w/o z_mult)
python src/train.py --model hirota_v2 --ablation no_mult --epochs 50 --device auto --seed 42 --run-name ablation_no_mult

# Ablation 4: Without Linear Skip Channel (w/o z_skip)
python src/train.py --model hirota_v2 --ablation no_skip --epochs 50 --device auto --seed 42 --run-name ablation_no_skip

# Ablation 5: Tied Weights W1 = W2 (Strict Hirota Antisymmetry)
python src/train.py --model hirota_v2 --ablation tied --epochs 50 --device auto --seed 42 --run-name ablation_tied

# 3. Run Multi-Seed Variance Suite (Seeds: 42, 100, 2024, 777, 999)
echo ""
echo "[3/4] Running Multi-Seed Robustness Evaluation across 5 Seeds..."
SEEDS=(42 100 2024 777 999)

for s in "${SEEDS[@]}"; do
    echo ">>> Running Hirota-BiNN v2 (Seed: $s) <<<"
    python src/train.py --model hirota_v2 --ablation full --epochs 50 --device auto --seed "$s" --run-name "multiseed_hirota_v2_s${s}"

    echo ">>> Running BiLSTM Baseline (Seed: $s) <<<"
    python src/train.py --model lstm --epochs 50 --device auto --seed "$s" --run-name "multiseed_lstm_s${s}"
done

# 4. Aggregate & Package Everything
echo ""
echo "[4/4] Aggregating results and packaging tarball..."
python aggregate_vast_results.py

tar -czvf results/vast_experiments_bundle.tar.gz results/*.json results/*.csv results/*.tex

echo "=========================================================="
echo " ALL EXPERIMENTS COMPLETED SUCCESSFULLY!"
echo " Archive ready at: results/vast_experiments_bundle.tar.gz"
echo "=========================================================="
