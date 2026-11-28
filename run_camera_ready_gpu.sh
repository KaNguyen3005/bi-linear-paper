set -e

echo "=========================================================="
echo " ICMLAS 2027 Camera-Ready GPU Suite (R1.3, R1.5, R2.3)"
echo "=========================================================="

echo "[1/6] Checking GPU and installing dependencies..."
python -c "import torch; print(f'PyTorch: {torch.__version__} | CUDA: {torch.cuda.is_available()} | GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"CPU\"}')"
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install "transformers>=4.40.0" "scipy>=1.12.0"

echo ""
echo "[2/6] Running dry-run smoke tests..."
python src/train.py --model hirota_v2 --dry-run
python src/train.py --model lstm --dry-run
python src/train.py --model lstm_attn --dry-run
python src/train_phobert.py --dry-run
echo "[Sanity Check Passed]"

SEEDS=(42 100 2024)
ABLATIONS=(full no_diff no_mult no_skip tied)

echo ""
echo "[3/6] R1.5: Multi-Seed Ablation Study (5 configs x 3 seeds)..."
for s in "${SEEDS[@]}"; do
    for cfg in "${ABLATIONS[@]}"; do
        echo ">>> Ablation: ${cfg} | Seed: ${s} <<<"
        python src/train.py --model hirota_v2 --ablation "${cfg}" --epochs 50 --device auto --seed "${s}" --run-name "ablation_${cfg}_s${s}"
    done
    cp "results/ablation_full_s${s}_results.json" "results/multiseed_hirota_v2_s${s}_results.json"
done

echo ""
echo "[4/6] R1.3: Multi-Seed Baselines (BiLSTM & BiLSTM+Attn x 3 seeds)..."
for s in "${SEEDS[@]}"; do
    echo ">>> BiLSTM | Seed: ${s} <<<"
    python src/train.py --model lstm --epochs 50 --device auto --seed "${s}" --run-name "multiseed_lstm_s${s}"

    echo ">>> BiLSTM+Attn | Seed: ${s} <<<"
    python src/train.py --model lstm_attn --epochs 50 --device auto --seed "${s}" --run-name "multiseed_lstm_attn_s${s}"
done

echo ""
echo "[5/6] R2.3: Fine-tuning PhoBERT-base-v2 on UIT-VSFC (3 seeds)..."
for s in "${SEEDS[@]}"; do
    echo ">>> PhoBERT-base-v2 | Seed: ${s} <<<"
    python src/train_phobert.py --pretrained-name vinai/phobert-base-v2 --epochs 5 --batch-size 32 --lr 2e-5 --max-length 128 --device auto --seed "${s}" --run-name "multiseed_phobert_s${s}"
done

echo ""
echo "[6/6] Aggregating Tables, Statistical Tests & Packaging..."
python aggregate_camera_ready_results.py

tar -czvf results/camera_ready_gpu_bundle.tar.gz \
    results/ablation_*_s*_results.json \
    results/multiseed_*_s*_results.json \
    results/camera_ready_*.csv \
    results/camera_ready_*.tex \
    results/camera_ready_*.json

echo "=========================================================="
echo " ALL CAMERA-READY GPU EXPERIMENTS COMPLETED!"
echo " Archive: results/camera_ready_gpu_bundle.tar.gz"
echo "=========================================================="
