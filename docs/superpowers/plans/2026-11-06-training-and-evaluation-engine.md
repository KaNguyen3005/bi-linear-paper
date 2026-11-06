# Training & Evaluation Engine Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement a unified, publication-aligned PyTorch training, evaluation, efficiency benchmarking, and result-packaging engine for Hirota-BiNN and three comparative baseline models (SimpleRNN, LSTM, Transformer) on the UIT-VSFC sentiment dataset.

**Architecture:** A modular four-tier architecture consisting of `src/training/metrics.py` (classification metrics and CUDA-synchronized timing), `src/training/trainer.py` (encapsulating training loops, checkpointing, and test evaluation), `src/train.py` (CLI entry point with model registry and dry-run safety mode), and `package_results.py` / `run_experiments.sh` (consolidating test results, generating publication LaTeX tables, and bundling archives for Vast.ai retrieval).

**Tech Stack:** Python 3.12, PyTorch >= 2.2.0, scikit-learn >= 1.4.0, pandas >= 2.2.0, tqdm, pytest.

**Spec:** `docs/superpowers/specs/2026-11-06-training-and-evaluation-engine-design.md`

## Global Constraints

- Loss function must strictly be Categorical Cross-Entropy (`nn.CrossEntropyLoss()`).
- Optimizer must strictly be Adam with learning rate $\eta = 10^{-3}$ ($0.001$).
- Default batch size is 64; default training budget is 50 epochs.
- Evaluation metrics must compute Accuracy, Macro-Precision, Macro-Recall, and Macro-F1 with `zero_division=0`.
- All CUDA timing measurements must use synchronization (`torch.cuda.synchronize()` or CUDA events) with 5 warm-up batches to avoid kernel compilation skew.
- Local verification must use `--dry-run` or synthetic data to avoid heavy local training before remote deployment to Vast.ai.
- No temporary test files may remain after test execution; standard pytest tests live in `tests/`.

## Review Focus

1. Zero-division in Macro metrics when a model fails to predict one or more classes: Expect zero values for those classes without runtime exceptions or NaN values.
2. Incompatible batch dimensions or empty batches in collate / training loop: Expect explicit assertion or standard dimension handling without crashing.
3. Asynchronous GPU execution skewing latency measurements on CUDA: Expect explicit CUDA synchronization before and after inference timing.
4. Checkpointing regression if validation Macro-F1 never improves: Expect best checkpoint to remain the initial valid weights and not crash during test reloading.
5. Missing or unbuilt processed vocabulary when running `src/train.py`: Expect clear error message directing user to run pipeline or automatic on-the-fly vocab loading.

---

### Task 1: Classification & Timing Metrics Module

**Files:**
- Create: `src/training/__init__.py`
- Create: `src/training/metrics.py`
- Create: `tests/test_metrics.py`

**Interfaces:**
- Consumes: `numpy`, `torch`, `sklearn.metrics`
- Produces:
  - `compute_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]`
    Returns dictionary with keys: `"accuracy"`, `"macro_precision"`, `"macro_recall"`, `"macro_f1"`.
  - `class BenchmarkTimer`:
    Methods: `start()`, `stop() -> float`, `sync()`.

- [ ] **Step 1: Write the failing unit tests for metrics and timing**

```python
# tests/test_metrics.py
import pytest
import numpy as np
import torch
import time
from src.training.metrics import compute_classification_metrics, BenchmarkTimer

def test_compute_classification_metrics_exact():
    # 3 classes: 0, 1, 2
    # y_true: [0, 0, 1, 1, 2, 2]
    # y_pred: [0, 1, 1, 1, 2, 0]
    y_true = np.array([0, 0, 1, 1, 2, 2])
    y_pred = np.array([0, 1, 1, 1, 2, 0])
    # Accuracy: 4/6 = 0.666666...
    # Class 0: TP=1, FP=1 (pred 0 at idx 5 is true 2), FN=1 (pred 1 at idx 1 is true 0). P=1/2, R=1/2, F1=0.5
    # Class 1: TP=2, FP=1 (pred 1 at idx 1 is true 0), FN=0. P=2/3, R=2/2=1.0, F1=0.8
    # Class 2: TP=1, FP=0, FN=1. P=1/1=1.0, R=1/2=0.5, F1=2/3=0.66666...
    # Macro-P: (0.5 + 0.666667 + 1.0) / 3 = 0.722222
    # Macro-R: (0.5 + 1.0 + 0.5) / 3 = 0.666667
    metrics = compute_classification_metrics(y_true, y_pred)
    assert pytest.approx(metrics["accuracy"], 1e-4) == 4 / 6
    assert pytest.approx(metrics["macro_precision"], 1e-4) == (0.5 + 2/3 + 1.0) / 3
    assert pytest.approx(metrics["macro_recall"], 1e-4) == (0.5 + 1.0 + 0.5) / 3
    assert "macro_f1" in metrics

def test_compute_classification_metrics_zero_division():
    # Class 2 never predicted
    y_true = np.array([0, 1, 2])
    y_pred = np.array([0, 1, 1])
    metrics = compute_classification_metrics(y_true, y_pred)
    assert 0.0 <= metrics["macro_precision"] <= 1.0
    assert 0.0 <= metrics["macro_f1"] <= 1.0

def test_benchmark_timer():
    device = torch.device("cpu")
    timer = BenchmarkTimer(device=device)
    timer.start()
    time.sleep(0.05)
    elapsed = timer.stop()
    assert 0.04 <= elapsed <= 0.2
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_metrics.py -v`  
Expected: FAIL with `ModuleNotFoundError: No module named 'src.training'`

- [ ] **Step 3: Implement minimal metrics and timer**

```python
# src/training/__init__.py
from src.training.metrics import compute_classification_metrics, BenchmarkTimer

__all__ = ["compute_classification_metrics", "BenchmarkTimer"]
```

```python
# src/training/metrics.py
import time
from typing import Dict
import numpy as np
import torch
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

def compute_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Computes Accuracy, Macro-Precision, Macro-Recall, and Macro-F1 with zero_division=0.
    """
    acc = float(accuracy_score(y_true, y_pred))
    p_macro = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    r_macro = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    f1_macro = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    return {
        "accuracy": acc,
        "macro_precision": p_macro,
        "macro_recall": r_macro,
        "macro_f1": f1_macro
    }

class BenchmarkTimer:
    """
    High-resolution timer with CUDA synchronization support.
    """
    def __init__(self, device: torch.device):
        self.device = device
        self.is_cuda = device.type == "cuda" and torch.cuda.is_available()
        self.start_time: float = 0.0

    def sync(self) -> None:
        if self.is_cuda:
            torch.cuda.synchronize(self.device)

    def start(self) -> None:
        self.sync()
        self.start_time = time.perf_counter()

    def stop(self) -> float:
        self.sync()
        return time.perf_counter() - self.start_time
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_metrics.py -v`  
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/training/__init__.py src/training/metrics.py tests/test_metrics.py
git commit -m "feat(training): implement classification metrics and CUDA-synchronized benchmark timer"
```

---

### Task 2: ModelTrainer Loop & Checkpointing

**Files:**
- Create: `src/training/trainer.py`
- Modify: `src/training/__init__.py`
- Create: `tests/test_trainer.py`

**Interfaces:**
- Consumes: `src.training.metrics`, `torch`, `torch.nn`
- Produces:
  - `class ModelTrainer`:
    - `__init__(model, train_loader, val_loader, test_loader, optimizer, criterion, device, epochs, checkpoint_dir, max_grad_norm)`
    - `train_epoch() -> Tuple[float, float]` (loss, epoch_time)
    - `validate() -> Tuple[float, Dict[str, float]]` (loss, metrics)
    - `evaluate_test(warmup_batches=5) -> Dict[str, any]`
    - `fit() -> Dict[str, any]`

- [ ] **Step 1: Write integration tests for ModelTrainer**

```python
# tests/test_trainer.py
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from pathlib import Path
from src.training.trainer import ModelTrainer

class DummyClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(10, 3)

    def forward(self, input_ids: torch.Tensor, lengths=None):
        return self.linear(input_ids.float())

def create_dummy_dataloader(num_samples=32, batch_size=8):
    x = torch.randn(num_samples, 10)
    y = torch.randint(0, 3, (num_samples,))
    dataset = TensorDataset(x, y)
    def collate_fn(batch):
        xs = torch.stack([b[0] for b in batch])
        ys = torch.stack([b[1] for b in batch])
        return {"input_ids": xs, "lengths": torch.tensor([10]*len(batch)), "labels": ys}
    return DataLoader(dataset, batch_size=batch_size, collate_fn=collate_fn)

def test_trainer_fit_and_checkpoint(tmp_path: Path):
    model = DummyClassifier()
    train_loader = create_dummy_dataloader(16, 8)
    val_loader = create_dummy_dataloader(8, 8)
    test_loader = create_dummy_dataloader(8, 8)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    device = torch.device("cpu")

    trainer = ModelTrainer(
        model=model,
        model_name="dummy",
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        optimizer=optimizer,
        criterion=criterion,
        device=device,
        epochs=2,
        checkpoint_dir=tmp_path / "checkpoints"
    )

    summary = trainer.fit()
    assert "test_metrics" in summary
    assert "total_train_time" in summary
    assert "latency_ms" in summary
    assert (tmp_path / "checkpoints" / "dummy_best.pt").exists()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_trainer.py -v`  
Expected: FAIL with `ModuleNotFoundError: No module named 'src.training.trainer'`

- [ ] **Step 3: Implement ModelTrainer**

```python
# src/training/trainer.py
import time
from pathlib import Path
from typing import Dict, Optional, Tuple, Any
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from src.training.metrics import compute_classification_metrics, BenchmarkTimer

class ModelTrainer:
    def __init__(
        self,
        model: nn.Module,
        model_name: str,
        train_loader: DataLoader,
        val_loader: DataLoader,
        test_loader: DataLoader,
        optimizer: torch.optim.Optimizer,
        criterion: nn.Module,
        device: torch.device,
        epochs: int = 50,
        checkpoint_dir: Path = Path("checkpoints"),
        max_grad_norm: float = 5.0
    ):
        self.model = model.to(device)
        self.model_name = model_name
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.optimizer = optimizer
        self.criterion = criterion
        self.device = device
        self.epochs = epochs
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.max_grad_norm = max_grad_norm
        self.best_checkpoint_path = self.checkpoint_dir / f"{self.model_name}_best.pt"
        self.timer = BenchmarkTimer(device=device)

    def train_epoch(self) -> Tuple[float, float]:
        self.model.train()
        total_loss = 0.0
        start_time = time.perf_counter()

        for batch in self.train_loader:
            input_ids = batch["input_ids"].to(self.device)
            lengths = batch.get("lengths")
            if lengths is not None:
                lengths = lengths.to(self.device)
            labels = batch["labels"].to(self.device)

            self.optimizer.zero_grad()
            logits = self.model(input_ids, lengths=lengths)
            loss = self.criterion(logits, labels)
            loss.backward()

            if self.max_grad_norm > 0:
                nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)

            self.optimizer.step()
            total_loss += loss.item() * input_ids.size(0)

        epoch_time = time.perf_counter() - start_time
        mean_loss = total_loss / max(len(self.train_loader.dataset), 1)
        return mean_loss, epoch_time

    @torch.no_grad()
    def validate(self) -> Tuple[float, Dict[str, float]]:
        self.model.eval()
        total_loss = 0.0
        all_preds = []
        all_labels = []

        for batch in self.val_loader:
            input_ids = batch["input_ids"].to(self.device)
            lengths = batch.get("lengths")
            if lengths is not None:
                lengths = lengths.to(self.device)
            labels = batch["labels"].to(self.device)

            logits = self.model(input_ids, lengths=lengths)
            loss = self.criterion(logits, labels)
            total_loss += loss.item() * input_ids.size(0)

            preds = torch.argmax(logits, dim=-1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

        mean_loss = total_loss / max(len(self.val_loader.dataset), 1)
        metrics = compute_classification_metrics(np.array(all_labels), np.array(all_preds))
        return mean_loss, metrics

    @torch.no_grad()
    def evaluate_test(self, warmup_batches: int = 5) -> Dict[str, Any]:
        if self.best_checkpoint_path.exists():
            state = torch.load(self.best_checkpoint_path, map_location=self.device)
            self.model.load_state_dict(state)

        self.model.eval()

        # Warm-up runs to prime GPU kernels
        warmup_count = 0
        for batch in self.test_loader:
            if warmup_count >= warmup_batches:
                break
            input_ids = batch["input_ids"].to(self.device)
            lengths = batch.get("lengths")
            if lengths is not None:
                lengths = lengths.to(self.device)
            _ = self.model(input_ids, lengths=lengths)
            warmup_count += 1

        all_preds = []
        all_labels = []
        total_samples = 0

        self.timer.start()
        for batch in self.test_loader:
            input_ids = batch["input_ids"].to(self.device)
            lengths = batch.get("lengths")
            if lengths is not None:
                lengths = lengths.to(self.device)
            labels = batch["labels"].to(self.device)

            logits = self.model(input_ids, lengths=lengths)
            preds = torch.argmax(logits, dim=-1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            total_samples += input_ids.size(0)

        eval_duration = self.timer.stop()

        metrics = compute_classification_metrics(np.array(all_labels), np.array(all_preds))
        latency_ms = (eval_duration / max(total_samples, 1)) * 1000.0
        throughput = total_samples / max(eval_duration, 1e-6)

        param_count = sum(p.numel() for p in self.model.parameters() if p.requires_grad)

        return {
            "metrics": metrics,
            "latency_ms": latency_ms,
            "throughput": throughput,
            "eval_duration_sec": eval_duration,
            "total_samples": total_samples,
            "param_count": param_count
        }

    def fit(self) -> Dict[str, Any]:
        best_val_f1 = -1.0
        history = []
        total_train_start = time.perf_counter()

        for epoch in range(1, self.epochs + 1):
            train_loss, epoch_duration = self.train_epoch()
            val_loss, val_metrics = self.validate()

            history.append({
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_metrics": val_metrics,
                "epoch_duration_sec": epoch_duration
            })

            if val_metrics["macro_f1"] > best_val_f1:
                best_val_f1 = val_metrics["macro_f1"]
                torch.save(self.model.state_dict(), self.best_checkpoint_path)

        total_train_duration = time.perf_counter() - total_train_start
        test_results = self.evaluate_test()

        return {
            "model_name": self.model_name,
            "epochs_trained": self.epochs,
            "total_train_time": total_train_duration,
            "best_val_macro_f1": best_val_f1,
            "test_metrics": test_results["metrics"],
            "latency_ms": test_results["latency_ms"],
            "throughput": test_results["throughput"],
            "param_count": test_results["param_count"],
            "history": history
        }
```

```python
# src/training/__init__.py
from src.training.metrics import compute_classification_metrics, BenchmarkTimer
from src.training.trainer import ModelTrainer

__all__ = ["compute_classification_metrics", "BenchmarkTimer", "ModelTrainer"]
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_trainer.py -v`  
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/training/trainer.py src/training/__init__.py tests/test_trainer.py
git commit -m "feat(training): implement ModelTrainer with checkpointing and test evaluation"
```

---

### Task 3: CLI Runner, Model Registry & Dry-Run Integration

**Files:**
- Create: `src/train.py`
- Create: `tests/test_train_cli.py`

**Interfaces:**
- Consumes: `src.models`, `src.data.pipeline`, `src.data.dataset`, `src.training.trainer`
- Produces: CLI interface supporting `--model`, `--epochs`, `--batch-size`, `--lr`, `--dry-run`, `--device`, `--output-dir`

- [ ] **Step 1: Write unit tests for CLI runner logic and model registry**

```python
# tests/test_train_cli.py
import pytest
from pathlib import Path
from src.train import build_model, get_device, run_training

def test_build_model_registry():
    vocab_size = 100
    for name in ["hirota", "rnn", "lstm", "transformer"]:
        model = build_model(name, vocab_size=vocab_size, embed_dim=32, hidden_dim=32)
        assert model is not None

def test_dry_run_execution(tmp_path: Path):
    output_dir = tmp_path / "results"
    checkpoint_dir = tmp_path / "checkpoints"
    results = run_training(
        model_name="hirota",
        data_dir=Path("data"),
        output_dir=output_dir,
        checkpoint_dir=checkpoint_dir,
        epochs=1,
        batch_size=8,
        lr=1e-3,
        device="cpu",
        dry_run=True
    )
    assert results is not None
    assert "test_metrics" in results
    assert (output_dir / "hirota_results.json").exists()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_train_cli.py -v`  
Expected: FAIL with `ModuleNotFoundError: No module named 'src.train'`

- [ ] **Step 3: Implement `src/train.py`**

```python
# src/train.py
import argparse
import json
from pathlib import Path
from typing import Dict, Any, Optional
import torch
import torch.nn as nn
from src.models import (
    HirotaBiNN,
    SimpleRNNClassifier,
    LSTMClassifier,
    TransformerClassifier
)
from src.data.vocab import Vocabulary
from src.data.dataset import create_dataloader
from src.data.download import load_or_download_uit_vsfc
from src.data.pipeline import run_pipeline
from src.training.trainer import ModelTrainer

MODEL_REGISTRY = {
    "hirota": HirotaBiNN,
    "rnn": SimpleRNNClassifier,
    "lstm": LSTMClassifier,
    "transformer": TransformerClassifier,
}

def get_device(device_arg: str) -> torch.device:
    if device_arg == "cuda" or (device_arg == "auto" and torch.cuda.is_available()):
        return torch.device("cuda")
    return torch.device("cpu")

def build_model(
    model_name: str,
    vocab_size: int,
    embed_dim: int = 128,
    hidden_dim: int = 128,
    num_classes: int = 3,
    dropout: float = 0.3,
    pad_idx: int = 0
) -> nn.Module:
    if model_name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model: {model_name}. Choices: {list(MODEL_REGISTRY.keys())}")
    cls = MODEL_REGISTRY[model_name]
    return cls(
        vocab_size=vocab_size,
        embed_dim=embed_dim,
        hidden_dim=hidden_dim,
        num_classes=num_classes,
        dropout=dropout,
        pad_idx=pad_idx
    )

def run_training(
    model_name: str,
    data_dir: Path = Path("data"),
    output_dir: Path = Path("results"),
    checkpoint_dir: Path = Path("checkpoints"),
    epochs: int = 50,
    batch_size: int = 64,
    lr: float = 1e-3,
    device: str = "auto",
    dry_run: bool = False
) -> Dict[str, Any]:
    dev = get_device(device)
    output_dir = Path(output_dir)
    checkpoint_dir = Path(checkpoint_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    data_dir = Path(data_dir)
    vocab_path = data_dir / "processed" / "vocab.json"
    if not vocab_path.exists():
        vocab = run_pipeline(data_dir=data_dir)
    else:
        vocab = Vocabulary.load(vocab_path)

    raw_data = load_or_download_uit_vsfc(data_dir)

    if dry_run:
        # Use a small slice of data for instant verification
        train_records = raw_data["train"][:16]
        val_records = raw_data["val"][:16]
        test_records = raw_data["test"][:16]
        epochs = 1
        batch_size = min(batch_size, 8)
    else:
        train_records = raw_data["train"]
        val_records = raw_data["val"]
        test_records = raw_data["test"]

    train_loader = create_dataloader(train_records, vocab, batch_size=batch_size, shuffle=True)
    val_loader = create_dataloader(val_records, vocab, batch_size=batch_size, shuffle=False)
    test_loader = create_dataloader(test_records, vocab, batch_size=batch_size, shuffle=False)

    model = build_model(model_name, vocab_size=len(vocab), pad_idx=vocab.pad_idx)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    trainer = ModelTrainer(
        model=model,
        model_name=model_name,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        optimizer=optimizer,
        criterion=criterion,
        device=dev,
        epochs=epochs,
        checkpoint_dir=checkpoint_dir
    )

    summary = trainer.fit()

    result_file = output_dir / f"{model_name}_results.json"
    with open(result_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary

def main():
    parser = argparse.ArgumentParser(description="UIT-VSFC Sentiment Training & Evaluation Engine")
    parser.add_argument("--model", type=str, default="hirota", choices=["hirota", "rnn", "lstm", "transformer", "all"], help="Model to train")
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--data-dir", type=str, default="data", help="Root data folder")
    parser.add_argument("--output-dir", type=str, default="results", help="Directory for metric summaries")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints", help="Directory for model checkpoints")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"], help="Computation device")
    parser.add_argument("--dry-run", action="store_true", help="Run 1 epoch over a tiny slice for smoke-testing")

    args = parser.parse_args()

    models_to_run = list(MODEL_REGISTRY.keys()) if args.model == "all" else [args.model]

    for m in models_to_run:
        print(f"\n================ Running Training for: {m.upper()} ================")
        run_training(
            model_name=m,
            data_dir=Path(args.data_dir),
            output_dir=Path(args.output_dir),
            checkpoint_dir=Path(args.checkpoint_dir),
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            device=args.device,
            dry_run=args.dry_run
        )

if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_train_cli.py -v`  
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/train.py tests/test_train_cli.py
git commit -m "feat(training): add CLI runner with model registry and dry-run safety mode"
```

---

### Task 4: Packaging & Automation Runner

**Files:**
- Create: `package_results.py`
- Create: `run_experiments.sh`
- Create: `tests/test_package_results.py`

**Interfaces:**
- Consumes: `results/*.json`, `checkpoints/*.pt`
- Produces:
  - `results/summary.csv`, `results/summary.json`, `results/table.tex`
  - `experiments_bundle.tar.gz`
  - Printed SCP retrieval command

- [ ] **Step 1: Write unit tests for result consolidation and LaTeX generation**

```python
# tests/test_package_results.py
import pytest
import json
from pathlib import Path
from package_results import generate_consolidated_summary, create_archive

def test_generate_consolidated_summary(tmp_path: Path):
    results_dir = tmp_path / "results"
    results_dir.mkdir()

    dummy_result = {
        "model_name": "hirota",
        "total_train_time": 120.5,
        "test_metrics": {
            "accuracy": 0.885,
            "macro_precision": 0.871,
            "macro_recall": 0.865,
            "macro_f1": 0.868
        },
        "latency_ms": 1.25,
        "throughput": 800.0,
        "param_count": 250000
    }
    with open(results_dir / "hirota_results.json", "w") as f:
        json.dump(dummy_result, f)

    df, latex_str = generate_consolidated_summary(results_dir)
    assert len(df) == 1
    assert "tabular" in latex_str
    assert "Hirota-BiNN" in latex_str
    assert (results_dir / "summary.csv").exists()
    assert (results_dir / "table.tex").exists()

def test_create_archive(tmp_path: Path):
    bundle_path = tmp_path / "bundle.tar.gz"
    res_dir = tmp_path / "results"
    res_dir.mkdir()
    (res_dir / "dummy.txt").write_text("hello")
    chk_dir = tmp_path / "checkpoints"
    chk_dir.mkdir()
    (chk_dir / "model.pt").write_text("weights")

    create_archive(bundle_path, [res_dir, chk_dir])
    assert bundle_path.exists()
    assert bundle_path.stat().st_size > 0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_package_results.py -v`  
Expected: FAIL with `ModuleNotFoundError: No module named 'package_results'`

- [ ] **Step 3: Implement `package_results.py` and `run_experiments.sh`**

```python
# package_results.py
import json
import tarfile
from pathlib import Path
from typing import List, Tuple
import pandas as pd

DISPLAY_NAMES = {
    "hirota": "Hirota-BiNN (Ours)",
    "rnn": "SimpleRNN",
    "lstm": "LSTM",
    "transformer": "Transformer"
}

def generate_consolidated_summary(results_dir: Path) -> Tuple[pd.DataFrame, str]:
    results_dir = Path(results_dir)
    rows = []

    for f in results_dir.glob("*_results.json"):
        if f.name == "summary.json":
            continue
        with open(f, "r", encoding="utf-8") as fp:
            data = json.load(fp)

        name = data.get("model_name", f.stem.replace("_results", ""))
        metrics = data.get("test_metrics", {})
        rows.append({
            "Model": DISPLAY_NAMES.get(name, name),
            "Accuracy (%)": metrics.get("accuracy", 0.0) * 100.0,
            "Macro-Precision (%)": metrics.get("macro_precision", 0.0) * 100.0,
            "Macro-Recall (%)": metrics.get("macro_recall", 0.0) * 100.0,
            "Macro-F1 (%)": metrics.get("macro_f1", 0.0) * 100.0,
            "Latency (ms)": data.get("latency_ms", 0.0),
            "Throughput (samples/s)": data.get("throughput", 0.0),
            "Train Time (s)": data.get("total_train_time", 0.0),
            "Params": data.get("param_count", 0)
        })

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(by="Macro-F1 (%)", ascending=False)

    csv_path = results_dir / "summary.csv"
    json_path = results_dir / "summary.json"
    tex_path = results_dir / "table.tex"

    df.to_csv(csv_path, index=False)
    with open(json_path, "w", encoding="utf-8") as fp:
        json.dump(rows, fp, indent=2)

    # Format LaTeX table
    latex_lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Empirical Comparison on UIT-VSFC Benchmark (50 Epochs, Adam $\eta=10^{-3}$)}",
        r"\label{tab:comparative_results}",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"\textbf{Model} & \textbf{Acc (\%)} & \textbf{Macro-F1 (\%)} & \textbf{Latency (ms)} & \textbf{Throughput} & \textbf{Train Time (s)} & \textbf{Params} \\",
        r"\midrule"
    ]
    for _, r in df.iterrows():
        is_ours = "Hirota" in r["Model"]
        prefix = r"\textbf{" if is_ours else ""
        suffix = "}" if is_ours else ""
        line = (
            f"{prefix}{r['Model']}{suffix} & "
            f"{r['Accuracy (%)']:.2f} & "
            f"{r['Macro-F1 (%)']:.2f} & "
            f"{r['Latency (ms)']:.2f} & "
            f"{r['Throughput (samples/s)']:.1f} & "
            f"{r['Train Time (s)']:.1f} & "
            f"{int(r['Params']):,} \\\\"
        )
        latex_lines.append(line)

    latex_lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}"
    ])
    latex_str = "\n".join(latex_lines)
    tex_path.write_text(latex_str, encoding="utf-8")

    return df, latex_str

def create_archive(bundle_path: Path, directories: List[Path]) -> None:
    bundle_path = Path(bundle_path)
    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(bundle_path, "w:gz") as tar:
        for d in directories:
            d = Path(d)
            if d.exists():
                tar.add(d, arcname=d.name)

def main():
    results_dir = Path("results")
    checkpoint_dir = Path("checkpoints")
    bundle_path = Path("experiments_bundle.tar.gz")

    df, _ = generate_consolidated_summary(results_dir)
    print("\n================ BENCHMARK RESULTS SUMMARY ================")
    if not df.empty:
        print(df.to_string(index=False))
    else:
        print("No individual model results found in results/")

    create_archive(bundle_path, [results_dir, checkpoint_dir])
    print(f"\n[+] Bundled checkpoints and results into: {bundle_path.resolve()}")
    print("\n--------------------------------------------------------------")
    print("To download the bundle to your local machine, run:")
    print(f"scp -P <SSH_PORT> root@<VAST_IP>:{Path.cwd() / 'experiments_bundle.tar.gz'} ./")
    print("--------------------------------------------------------------\n")

if __name__ == "__main__":
    main()
```

```bash
# run_experiments.sh
#!/usr/bin/env bash
set -e

echo "=== Starting Full Benchmark Protocol (Hirota-BiNN + Baselines) ==="
python src/train.py --model all --epochs 50 --batch-size 64 --lr 0.001 --device auto

echo "=== Packaging Results and Checkpoints ==="
python package_results.py

echo "=== All Experiments Completed Successfully ==="
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_package_results.py -v`  
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add package_results.py run_experiments.sh tests/test_package_results.py
git commit -m "feat(automation): add result summarization, LaTeX table exporter, and Vast.ai packaging script"
```

---

### Task 5: End-to-End Dry-Run Verification

**Files:**
- Test: Full dry-run execution via CLI

- [ ] **Step 1: Execute dry run for all models**

Run: `python src/train.py --model all --dry-run`  
Expected: 
- Trains 1 mini-epoch for `hirota`, `rnn`, `lstm`, `transformer`.
- Produces individual JSON files in `results/`.
- Saves checkpoint `.pt` files in `checkpoints/`.
- Exits with return code 0.

- [ ] **Step 2: Run packaging script**

Run: `python package_results.py`  
Expected:
- Outputs unified summary table.
- Generates `results/summary.csv`, `results/summary.json`, and `results/table.tex`.
- Generates `experiments_bundle.tar.gz`.

- [ ] **Step 3: Run entire pytest test suite**

Run: `pytest tests/ -v`  
Expected: All tests pass.

- [ ] **Step 4: Commit**

```bash
git add -A
git commit -m "chore(training): verify end-to-end dry-run pipeline and packaging"
```
