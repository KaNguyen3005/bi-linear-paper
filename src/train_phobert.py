import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from src.data.download import load_or_download_uit_vsfc
from src.data.pipeline import compute_class_weights
from src.training.metrics import BenchmarkTimer, compute_classification_metrics


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(device_arg: str) -> torch.device:
    if device_arg == "cuda" or (device_arg == "auto" and torch.cuda.is_available()):
        return torch.device("cuda")
    return torch.device("cpu")


class TextClassificationDataset(Dataset):
    def __init__(self, records: List[Dict[str, Any]]):
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.records[idx]


def build_collate_fn(tokenizer: Any, max_length: int):
    def collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        texts = [item["text"] for item in batch]
        labels = torch.tensor([item["sentiment"] for item in batch], dtype=torch.long)
        encoded = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        encoded["labels"] = labels
        return encoded

    return collate_fn


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    criterion: nn.Module,
    device: torch.device,
    scaler: torch.amp.GradScaler,
    use_amp: bool,
    max_grad_norm: float = 1.0,
) -> tuple[float, float]:
    model.train()
    total_loss = 0.0
    start_time = time.perf_counter()

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        optimizer.zero_grad()
        with torch.amp.autocast("cuda", enabled=use_amp):
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            loss = criterion(outputs.logits, labels)

        scaler.scale(loss).backward()
        if max_grad_norm > 0:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        total_loss += loss.item() * input_ids.size(0)

    duration = time.perf_counter() - start_time
    mean_loss = total_loss / max(len(loader.dataset), 1)
    return mean_loss, duration


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
) -> tuple[float, Dict[str, Any]]:
    model.eval()
    total_loss = 0.0
    all_preds: List[int] = []
    all_labels: List[int] = []

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        with torch.amp.autocast("cuda", enabled=use_amp):
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            loss = criterion(outputs.logits, labels)

        total_loss += loss.item() * input_ids.size(0)
        preds = torch.argmax(outputs.logits, dim=-1)
        all_preds.extend(preds.cpu().numpy().tolist())
        all_labels.extend(labels.cpu().numpy().tolist())

    mean_loss = total_loss / max(len(loader.dataset), 1)
    metrics = compute_classification_metrics(np.array(all_labels), np.array(all_preds))
    return mean_loss, metrics


@torch.no_grad()
def benchmark_test(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    warmup_batches: int = 5,
) -> Dict[str, Any]:
    model.eval()
    timer = BenchmarkTimer(device=device)

    warmup_count = 0
    for batch in loader:
        if warmup_count >= warmup_batches:
            break
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        with torch.amp.autocast("cuda", enabled=use_amp):
            _ = model(input_ids=input_ids, attention_mask=attention_mask)
        warmup_count += 1

    all_preds: List[int] = []
    all_labels: List[int] = []
    total_samples = 0

    timer.start()
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        with torch.amp.autocast("cuda", enabled=use_amp):
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        preds = torch.argmax(outputs.logits, dim=-1)
        all_preds.extend(preds.cpu().numpy().tolist())
        all_labels.extend(labels.cpu().numpy().tolist())
        total_samples += input_ids.size(0)
    eval_duration = timer.stop()

    metrics = compute_classification_metrics(np.array(all_labels), np.array(all_preds))
    latency_ms = (eval_duration / max(total_samples, 1)) * 1000.0
    throughput = total_samples / max(eval_duration, 1e-6)
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)

    return {
        "metrics": metrics,
        "latency_ms": latency_ms,
        "throughput": throughput,
        "eval_duration_sec": eval_duration,
        "total_samples": total_samples,
        "param_count": param_count,
    }


def run_phobert_training(
    pretrained_name: str = "vinai/phobert-base-v2",
    data_dir: Path = Path("data"),
    output_dir: Path = Path("results"),
    checkpoint_dir: Path = Path("checkpoints"),
    epochs: int = 5,
    batch_size: int = 32,
    lr: float = 2e-5,
    weight_decay: float = 0.01,
    max_length: int = 128,
    device: str = "auto",
    seed: int = 42,
    run_name: Optional[str] = None,
    dry_run: bool = False,
    use_class_weights: bool = True,
) -> Dict[str, Any]:
    set_seed(seed)
    dev = get_device(device)
    use_amp = dev.type == "cuda"

    output_dir = Path(output_dir)
    checkpoint_dir = Path(checkpoint_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    raw_data = load_or_download_uit_vsfc(Path(data_dir))
    if dry_run:
        train_records = raw_data["train"][:16]
        val_records = raw_data["val"][:16]
        test_records = raw_data["test"][:16]
        epochs = 1
        batch_size = min(batch_size, 8)
    else:
        train_records = raw_data["train"]
        val_records = raw_data["val"]
        test_records = raw_data["test"]

    tokenizer = AutoTokenizer.from_pretrained(pretrained_name)
    collate_fn = build_collate_fn(tokenizer, max_length=max_length)

    train_loader = DataLoader(
        TextClassificationDataset(train_records),
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        TextClassificationDataset(val_records),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
    )
    test_loader = DataLoader(
        TextClassificationDataset(test_records),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        pretrained_name,
        num_labels=3,
    ).to(dev)

    if use_class_weights:
        weights_dict = compute_class_weights(train_records, num_classes=3)
        weights_tensor = torch.tensor(
            [weights_dict["weights"][str(c)] for c in range(3)],
            dtype=torch.float32,
            device=dev,
        )
        criterion = nn.CrossEntropyLoss(weight=weights_tensor)
    else:
        criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total_steps = max(len(train_loader) * epochs, 1)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.1 * total_steps),
        num_training_steps=total_steps,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    effective_name = run_name if run_name else f"phobert_s{seed}"
    best_ckpt = checkpoint_dir / f"{effective_name}_best.pt"

    best_val_f1 = -1.0
    history: List[Dict[str, Any]] = []
    total_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        train_loss, epoch_sec = train_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            criterion=criterion,
            device=dev,
            scaler=scaler,
            use_amp=use_amp,
        )
        val_loss, val_metrics = evaluate_loader(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=dev,
            use_amp=use_amp,
        )
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_metrics": val_metrics,
                "epoch_duration_sec": epoch_sec,
            }
        )
        print(
            f"[{effective_name}] Epoch {epoch}/{epochs} | "
            f"Train Loss: {train_loss:.4f} | Val Macro-F1: {val_metrics['macro_f1']*100:.2f}% | "
            f"Val Acc: {val_metrics['accuracy']*100:.2f}%"
        )
        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = val_metrics["macro_f1"]
            torch.save(model.state_dict(), best_ckpt)

    total_train_time = time.perf_counter() - total_start

    if best_ckpt.exists():
        state = torch.load(best_ckpt, map_location=dev, weights_only=True)
        model.load_state_dict(state)

    test_results = benchmark_test(
        model=model,
        loader=test_loader,
        device=dev,
        use_amp=use_amp,
    )

    summary = {
        "model_name": effective_name,
        "pretrained_name": pretrained_name,
        "epochs_trained": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "max_length": max_length,
        "total_train_time": total_train_time,
        "best_val_macro_f1": best_val_f1,
        "test_metrics": test_results["metrics"],
        "latency_ms": test_results["latency_ms"],
        "throughput": test_results["throughput"],
        "param_count": test_results["param_count"],
        "seed": seed,
        "run_name": effective_name,
        "history": history,
    }

    result_file = output_dir / f"{effective_name}_results.json"
    with open(result_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(
        f"[{effective_name}] TEST Acc: {test_results['metrics']['accuracy']*100:.2f}% | "
        f"Macro-F1: {test_results['metrics']['macro_f1']*100:.2f}% | "
        f"Neu-Rec: {test_results['metrics']['recall_neu']*100:.2f}% | "
        f"Latency: {test_results['latency_ms']:.3f} ms/sample | "
        f"Params: {test_results['param_count']:,}"
    )

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune PhoBERT on UIT-VSFC")
    parser.add_argument("--pretrained-name", type=str, default="vinai/phobert-base-v2")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--output-dir", type=str, default="results")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-class-weights", action="store_true")

    args = parser.parse_args()
    run_phobert_training(
        pretrained_name=args.pretrained_name,
        data_dir=Path(args.data_dir),
        output_dir=Path(args.output_dir),
        checkpoint_dir=Path(args.checkpoint_dir),
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        max_length=args.max_length,
        device=args.device,
        seed=args.seed,
        run_name=args.run_name,
        dry_run=args.dry_run,
        use_class_weights=not args.no_class_weights,
    )


if __name__ == "__main__":
    main()
