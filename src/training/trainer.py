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
        max_grad_norm: float = 5.0,
        patience: int = 5,
        early_stopping_metric: str = "val_loss",
        lr_scheduler: Optional[Any] = None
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
        self.patience = patience
        self.early_stopping_metric = early_stopping_metric.lower()
        self.lr_scheduler = lr_scheduler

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
            state = torch.load(self.best_checkpoint_path, map_location=self.device, weights_only=True)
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
        best_val_loss = float("inf")
        best_metric_val = float("inf") if self.early_stopping_metric == "val_loss" else -1.0
        best_epoch = 1
        patience_counter = 0
        early_stopped = False
        history = []
        total_train_start = time.perf_counter()

        for epoch in range(1, self.epochs + 1):
            train_loss, epoch_duration = self.train_epoch()
            val_loss, val_metrics = self.validate()
            current_lr = self.optimizer.param_groups[0]["lr"]

            history.append({
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_metrics": val_metrics,
                "epoch_duration_sec": epoch_duration,
                "lr": current_lr
            })

            # Track global bests
            if val_metrics["macro_f1"] > best_val_f1:
                best_val_f1 = val_metrics["macro_f1"]
            if val_loss < best_val_loss:
                best_val_loss = val_loss

            # Check improvement for early stopping metric
            improved = False
            if self.early_stopping_metric == "val_loss":
                if val_loss < best_metric_val - 1e-5:
                    improved = True
                    best_metric_val = val_loss
            else:  # macro_f1 or val_macro_f1
                if val_metrics["macro_f1"] > best_metric_val + 1e-5:
                    improved = True
                    best_metric_val = val_metrics["macro_f1"]

            if improved:
                best_epoch = epoch
                patience_counter = 0
                torch.save(self.model.state_dict(), self.best_checkpoint_path)
            else:
                patience_counter += 1

            if self.lr_scheduler is not None:
                if isinstance(self.lr_scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.lr_scheduler.step(val_loss)
                else:
                    self.lr_scheduler.step()

            if self.patience > 0 and patience_counter >= self.patience:
                print(f"[{self.model_name.upper()}] Early stopping triggered at epoch {epoch} "
                      f"(best epoch: {best_epoch}, best {self.early_stopping_metric}: {best_metric_val:.4f})")
                early_stopped = True
                break

        total_train_duration = time.perf_counter() - total_train_start
        test_results = self.evaluate_test()

        return {
            "model_name": self.model_name,
            "epochs_trained": len(history),
            "total_train_time": total_train_duration,
            "best_epoch": best_epoch,
            "best_val_macro_f1": best_val_f1,
            "best_val_loss": best_val_loss,
            "early_stopped": early_stopped,
            "early_stopping_metric": self.early_stopping_metric,
            "test_metrics": test_results["metrics"],
            "latency_ms": test_results["latency_ms"],
            "throughput": test_results["throughput"],
            "param_count": test_results["param_count"],
            "history": history
        }
