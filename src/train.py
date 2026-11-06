# src/train.py
import sys
from pathlib import Path

# Ensure repo root is on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import argparse
import json
from typing import Dict, Any, Optional
import torch
import torch.nn as nn
from src.models import (
    HirotaBiNN,
    HirotaBiNNv2,
    SimpleRNNClassifier,
    LSTMClassifier,
    TransformerClassifier
)
from src.data.vocab import Vocabulary
from src.data.dataset import create_dataloader
from src.data.download import load_or_download_uit_vsfc
from src.data.pipeline import run_pipeline, compute_class_weights
from src.training.trainer import ModelTrainer

MODEL_REGISTRY = {
    "hirota": HirotaBiNN,
    "hirota_v2": HirotaBiNNv2,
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
    if model_name == "transformer":
        return cls(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            num_classes=num_classes,
            dropout=dropout,
            pad_idx=pad_idx
        )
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
    weight_decay: float = 1e-4,
    label_smoothing: float = 0.1,
    patience: int = 5,
    early_stopping_metric: str = "val_loss",
    scheduler_type: str = "cosine",
    device: str = "auto",
    dry_run: bool = False,
    use_class_weights: bool = True,
    use_balanced_sampler: bool = False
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

    train_loader = create_dataloader(
        train_records,
        vocab,
        batch_size=batch_size,
        shuffle=True,
        use_balanced_sampler=use_balanced_sampler
    )
    if use_balanced_sampler:
        print(f"[{model_name.upper()}] Enabled Balanced Mini-Batch Resampling (WeightedRandomSampler)")
    val_loader = create_dataloader(val_records, vocab, batch_size=batch_size, shuffle=False)
    test_loader = create_dataloader(test_records, vocab, batch_size=batch_size, shuffle=False)

    model = build_model(model_name, vocab_size=len(vocab), pad_idx=vocab.pad_idx)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    lr_scheduler = None
    if scheduler_type == "cosine" and epochs > 1:
        lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    elif scheduler_type == "plateau":
        lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)

    if use_class_weights:
        weights_dict = compute_class_weights(train_records, num_classes=3)
        weights_tensor = torch.tensor(
            [weights_dict["weights"][str(c)] for c in range(3)],
            dtype=torch.float32,
            device=dev
        )
        criterion = nn.CrossEntropyLoss(weight=weights_tensor, label_smoothing=label_smoothing)
        weights_str = ", ".join([f"Class {c}: {w:.3f}" for c, w in enumerate(weights_tensor.tolist())])
        print(f"[{model_name.upper()}] Applied Balanced Class-Weighted Loss (label_smoothing={label_smoothing}) -> {weights_str}")
    else:
        criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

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
        checkpoint_dir=checkpoint_dir,
        patience=patience,
        early_stopping_metric=early_stopping_metric,
        lr_scheduler=lr_scheduler
    )

    summary = trainer.fit()

    result_file = output_dir / f"{model_name}_results.json"
    with open(result_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary

def main():
    parser = argparse.ArgumentParser(description="UIT-VSFC Sentiment Training & Evaluation Engine")
    parser.add_argument("--model", type=str, default="hirota", choices=["hirota", "hirota_v2", "rnn", "lstm", "transformer", "all"], help="Model to train")
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--data-dir", type=str, default="data", help="Root data folder")
    parser.add_argument("--output-dir", type=str, default="results", help="Directory for metric summaries")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints", help="Directory for model checkpoints")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"], help="Computation device")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="L2 regularization / weight decay for Adam")
    parser.add_argument("--label-smoothing", type=float, default=0.1, help="Label smoothing factor for CrossEntropyLoss")
    parser.add_argument("--patience", type=int, default=5, help="Patience epochs for early stopping (0 to disable)")
    parser.add_argument("--early-stopping-metric", type=str, default="val_loss", choices=["val_loss", "macro_f1"], help="Metric to monitor for early stopping")
    parser.add_argument("--scheduler", type=str, default="cosine", choices=["cosine", "plateau", "none"], help="Learning rate scheduler")
    parser.add_argument("--dry-run", action="store_true", help="Run 1 epoch over a tiny slice for smoke-testing")
    parser.add_argument("--no-class-weights", action="store_true", help="Disable balanced class weighting in Cross-Entropy loss")
    parser.add_argument("--use-balanced-sampler", action="store_true", help="Enable balanced mini-batch resampling (WeightedRandomSampler)")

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
            weight_decay=args.weight_decay,
            label_smoothing=args.label_smoothing,
            patience=args.patience,
            early_stopping_metric=args.early_stopping_metric,
            scheduler_type=args.scheduler,
            device=args.device,
            dry_run=args.dry_run,
            use_class_weights=not args.no_class_weights,
            use_balanced_sampler=args.use_balanced_sampler
        )

if __name__ == "__main__":
    main()
