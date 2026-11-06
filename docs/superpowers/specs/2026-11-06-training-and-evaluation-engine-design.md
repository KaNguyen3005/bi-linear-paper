# Architecture & Training Protocol Specification: Comparative Training, Evaluation, and Benchmarking Engine

**Topic:** Section 2.5 Training Protocol, Hyperparameters & Computational Efficiency Benchmarking  
**Date:** 2026-11-06  
**Status:** Approved  

---

## 1. Context & Research Objectives

To empirically validate the proposed **Hirota Bilinear Neural Network (Hirota-BiNN)** against comparative baseline architectures (**SimpleRNN**, **LSTM**, and **Multi-Head Transformer**) for Vietnamese sentiment classification (UIT-VSFC: 0 = Negative, 1 = Neutral, 2 = Positive), we define a unified, reproducible, and mathematically rigorous training and evaluation engine.

The engine serves two main requirements:
1. **Strict Protocol Parity:** Exact alignment with Section 2.5 of the publication (Categorical Cross-Entropy, Adam optimizer with $\eta = 10^{-3}$, batch size 64, 50 epochs, and macro-averaged evaluation metrics).
2. **Computational Profiling:** Measurement of wall-clock training duration, per-sample inference latency ($\text{ms}$), throughput ($\text{samples/sec}$), parameter counts, and peak VRAM.
3. **Headless Remote Deployment:** Seamless batch execution on remote GPU instances (Vast.ai) with automatic bundling of checkpoints, logs, and publication-ready LaTeX tables for one-command retrieval to the local machine.

---

## 2. Mathematical Formulations & Training Protocol

### 2.1 Loss Function
For an input sequence $\mathbf{x}_i$ with true class label $y_i \in \{0, 1, 2\}$ and predicted logits $\mathbf{z}_i \in \mathbb{R}^3$:

$$\mathcal{L}_{\text{CE}}(\mathbf{z}_i, y_i) = -\log \left( \frac{\exp(z_{i, y_i})}{\sum_{c=0}^2 \exp(z_{i, c})} \right)$$

For a mini-batch $\mathcal{B}$ of size $B = 64$:

$$\mathcal{L}_{\text{batch}} = \frac{1}{|\mathcal{B}|} \sum_{i \in \mathcal{B}} \mathcal{L}_{\text{CE}}(\mathbf{z}_i, y_i)$$

Implemented using `torch.nn.CrossEntropyLoss()`.

### 2.2 Optimization Protocol
- **Optimizer:** Adam ($\beta_1 = 0.9, \beta_2 = 0.999, \epsilon = 10^{-8}$)
- **Base Learning Rate:** $\eta = 10^{-3}$ ($0.001$)
- **Batch Size:** $64$ (using `collate_batch` with dynamic padding from `src/data/dataset.py`)
- **Total Training Budget:** $50$ epochs
- **Regularization:** Gradient norm clipping with max norm $5.0$ to ensure stability across recurrent and attention architectures.

### 2.3 Evaluation Metrics (Macro Multi-Class Formulation)
Let $C = 3$ be the number of classes. For each class $c \in \{0, 1, 2\}$, let $TP_c$, $FP_c$, and $FN_c$ denote true positives, false positives, and false negatives respectively:

- **Accuracy:**
  $$\text{Accuracy} = \frac{\sum_{c=0}^{C-1} TP_c}{N_{\text{samples}}}$$

- **Macro-Precision:**
  $$\text{Macro-P} = \frac{1}{C} \sum_{c=0}^{C-1} \frac{TP_c}{TP_c + FP_c + \delta}$$

- **Macro-Recall:**
  $$\text{Macro-R} = \frac{1}{C} \sum_{c=0}^{C-1} \frac{TP_c}{TP_c + FN_c + \delta}$$

- **Macro-F1:**
  $$\text{Macro-F1} = \frac{1}{C} \sum_{c=0}^{C-1} \frac{2 \cdot P_c \cdot R_c}{P_c + R_c + \delta}$$

*(Computed via `scikit-learn` with `zero_division=0`)*

---

## 3. Computational Efficiency & Timing Methodology

### 3.1 Timing Synchronization
In PyTorch on CUDA (Vast.ai), operations execute asynchronously. Timers must synchronize kernels to avoid distorted measurements:
- On CUDA: Enclose measurement blocks within `torch.cuda.synchronize()` before calling `time.perf_counter()`, or use `torch.cuda.Event(enable_timing=True)`.
- On CPU: High-resolution timing via `time.perf_counter()`.

### 3.2 Metrics Captured
1. **Total Training Wall-Clock Time ($T_{\text{train}}$):** Cumulative elapsed time across all 50 epochs.
2. **Mean Epoch Duration ($T_{\text{epoch}}$):** Average seconds per training epoch.
3. **Inference Latency ($\tau_{\text{inf}}$):** Average milliseconds required to process a single sequence:
   $$\tau_{\text{inf}} = \frac{T_{\text{eval}}}{N_{\text{test}}} \times 1000 \quad (\text{ms/sample})$$
   *Protocol:* 5 warm-up mini-batches prior to recording $T_{\text{eval}}$ on the test set.
4. **Inference Throughput ($\Phi$):** Sequences processed per second:
   $$\Phi = \frac{N_{\text{test}}}{T_{\text{eval}}} \quad (\text{samples/sec})$$
5. **Model Parameter Count:** Total trainable parameters ($\sum \text{numel}$ where `p.requires_grad`).
6. **Peak Memory Footprint:** Peak allocated VRAM via `torch.cuda.max_memory_allocated()` (in MB).

---

## 4. Architecture & Directory Layout

```text
src/
├── training/
│   ├── __init__.py           # Exports ModelTrainer, compute_metrics, BenchmarkTimer
│   ├── metrics.py            # Classification & timing metric calculations
│   └── trainer.py            # Encapsulates train_epoch, validate, test, checkpointing
├── train.py                  # CLI runner with model registry & --dry-run option
package_results.py            # Bundles checkpoints, CSV, JSON & LaTeX table into tar.gz
run_experiments.sh            # Bash runner executing all 4 models sequentially on Vast.ai
tests/
├── test_metrics.py           # Unit tests for accuracy, macro-P/R/F1, and timer correctness
├── test_trainer.py           # Integration smoke test verifying training & checkpointing
└── test_package_results.py   # Verifies archive packaging and LaTeX table generation
```

### 4.1 Module Specifications

#### `src/training/metrics.py`
- `compute_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]`
  Returns `{"accuracy": ..., "macro_precision": ..., "macro_recall": ..., "macro_f1": ...}`.
- `BenchmarkTimer`: Context manager and class supporting CUDA synchronization, warm-up iterations, and elapsed time recording.

#### `src/training/trainer.py` (`ModelTrainer`)
- **Initialization:** Takes model, `train_loader`, `val_loader`, `test_loader`, optimizer, criterion, device, `epochs=50`, and `checkpoint_dir`.
- **`train_epoch()`:** Executes forward pass, Cross-Entropy loss computation, backward pass, gradient clipping ($5.0$), and optimizer step. Returns training loss and elapsed epoch time.
- **`validate()`:** Evaluates current weights on validation set; returns validation loss and metrics.
- **Checkpointing Policy:** If `val_macro_f1 > best_val_macro_f1`, persists model state dict to `<checkpoint_dir>/<model_name>_best.pt`.
- **`evaluate_test()`:** Loads `<model_name>_best.pt`, performs 5 warm-up batches, runs timed evaluation over the test set, and calculates latency, throughput, and test classification metrics.
- **`fit()`:** Coordinates the full 50-epoch run and returns an execution summary dictionary.

#### `src/train.py`
- Exposes CLI arguments:
  - `--model`: `hirota`, `rnn`, `lstm`, `transformer`, or `all`.
  - `--epochs`: default `50`.
  - `--batch-size`: default `64`.
  - `--lr`: default `0.001` ($10^{-3}$).
  - `--data-dir`: default `data`.
  - `--output-dir`: default `results`.
  - `--checkpoint-dir`: default `checkpoints`.
  - `--dry-run`: Flag running $1$ epoch on $2$ mini-batches to verify end-to-end functionality without training locally.
  - `--device`: `auto` (default), `cuda`, or `cpu`.

#### `package_results.py`
- Consolidates test metrics across all trained models into:
  - `results/summary.json`
  - `results/summary.csv`
  - `results/table.tex` (ready-to-paste LaTeX table for the paper).
- Compresses `checkpoints/`, `results/`, and logs into `experiments_bundle.tar.gz`.
- Prints the exact copy command:
  ```bash
  scp -P <SSH_PORT> root@<VAST_IP>:/workspace/Bi-Linear-Paper/experiments_bundle.tar.gz ./
  ```

---

## 5. Verification & Testing Strategy

1. **Unit Tests (`tests/test_metrics.py`):**
   - Verify accuracy, precision, recall, and Macro-F1 calculations against hand-crafted confusion matrices.
   - Verify division-by-zero resilience when certain classes have zero predictions.
   - Verify `BenchmarkTimer` elapsed time reporting on CPU and simulated CUDA.
2. **Integration Tests (`tests/test_trainer.py`):**
   - Execute `ModelTrainer` with a synthetic vocabulary and synthetic dataset for each model class.
   - Verify that one epoch completes, gradients update weights, and `_best.pt` is written to disk.
   - Ensure the entire suite passes with zero errors and leaves no orphaned temporary files.
3. **Packaging Tests (`tests/test_package_results.py`):**
   - Verify that test summary dictionary is correctly exported to valid JSON, CSV, and formatted LaTeX tabular code.
   - Verify that `.tar.gz` bundle contains all expected assets.

---

## 6. Vast.ai Execution Runbook

```bash
# 1. On Vast.ai instance:
git clone <REPO_URL>
cd Bi-Linear-Paper
pip install -r requirements.txt

# 2. Run the complete benchmark suite (all 4 models sequentially):
bash run_experiments.sh

# 3. On your local machine (retrieve results):
scp -P <SSH_PORT> root@<VAST_IP>:/workspace/Bi-Linear-Paper/experiments_bundle.tar.gz ./
tar -xzf experiments_bundle.tar.gz
```
