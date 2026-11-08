# src/train.py
import sys
from pathlib import Path
import random
import numpy as np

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
    BiLSTMAttentionClassifier,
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
    "lstm_attn": BiLSTMAttentionClassifier,
    "transformer": TransformerClassifier,
}

def set_seed(seed: int = 42):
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

def build_model(
    model_name: str,
    vocab_size: int,
    embed_dim: int = 128,
    hidden_dim: int = 128,
    num_classes: int = 3,
    dropout: float = 0.3,
    pad_idx: int = 0,
    ablation: str = "full"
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
    if model_name == "hirota_v2":
        return cls(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            num_classes=num_classes,
            dropout=dropout,
            pad_idx=pad_idx,
            ablation=ablation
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
    device: str = "auto",
    seed: int = 42,
    ablation: str = "full",
    run_name: Optional[str] = None,
    dry_run: bool = False,
    use_class_weights: bool = True,
    use_balanced_sampler: bool = False
) -> Dict[str, Any]:
    set_seed(seed)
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

    model = build_model(
        model_name,
        vocab_size=len(vocab),
        pad_idx=vocab.pad_idx,
        ablation=ablation
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    if use_class_weights:
        weights_dict = compute_class_weights(train_records, num_classes=3)
        weights_tensor = torch.tensor(
            [weights_dict["weights"][str(c)] for c in range(3)],
            dtype=torch.float32,
            device=dev
        )
        criterion = nn.CrossEntropyLoss(weight=weights_tensor)
        weights_str = ", ".join([f"Class {c}: {w:.3f}" for c, w in enumerate(weights_tensor.tolist())])
        print(f"[{model_name.upper()}] Applied Balanced Class-Weighted Loss -> {weights_str}")
    else:
        criterion = nn.CrossEntropyLoss()

    effective_name = run_name if run_name else model_name

    trainer = ModelTrainer(
        model=model,
        model_name=effective_name,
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
    summary["seed"] = seed
    summary["ablation"] = ablation
    summary["run_name"] = effective_name

    result_file = output_dir / f"{effective_name}_results.json"
    with open(result_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary

def main():
    parser = argparse.ArgumentParser(description="UIT-VSFC Sentiment Training & Evaluation Engine")
    parser.add_argument("--model", type=str, default="hirota_v2", choices=["hirota", "hirota_v2", "rnn", "lstm", "lstm_attn", "transformer", "all"], help="Model to train")
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--ablation", type=str, default="full", choices=["full", "no_diff", "no_mult", "no_skip", "tied"], help="Ablation mode for HirotaBiNNv2")
    parser.add_argument("--run-name", type=str, default=None, help="Custom identifier for saved results and checkpoints")
    parser.add_argument("--data-dir", type=str, default="data", help="Root data folder")
    parser.add_argument("--output-dir", type=str, default="results", help="Directory for metric summaries")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints", help="Directory for model checkpoints")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"], help="Computation device")
    parser.add_argument("--dry-run", action="store_true", help="Run 1 epoch over a tiny slice for smoke-testing")
    parser.add_argument("--no-class-weights", action="store_true", help="Disable balanced class weighting in Cross-Entropy loss")
    parser.add_argument("--use-balanced-sampler", action="store_true", help="Enable balanced mini-batch resampling (WeightedRandomSampler)")

    args = parser.parse_args()

    models_to_run = list(MODEL_REGISTRY.keys()) if args.model == "all" else [args.model]

    for m in models_to_run:
        print(f"\n================ Running Training for: {m.upper()} (Seed={args.seed}, Ablation={args.ablation}) ================")
        run_training(
            model_name=m,
            data_dir=Path(args.data_dir),
            output_dir=Path(args.output_dir),
            checkpoint_dir=Path(args.checkpoint_dir),
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=args.seed,
            ablation=args.ablation,
            run_name=args.run_name,
            device=args.device,
            dry_run=args.dry_run,
            use_class_weights=not args.no_class_weights,
            use_balanced_sampler=args.use_balanced_sampler
        )

if __name__ == "__main__":
    main()
