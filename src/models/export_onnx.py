# src/models/export_onnx.py
"""
Export PyTorch sequence models to ONNX format for interactive visualization in Netron
(https://netron.app) or hardware deployment.
"""
import sys
import argparse
from pathlib import Path
from typing import Dict, Optional, Tuple

repo_root = Path(__file__).resolve().parent.parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

import torch
import torch.nn as nn
import onnx

from src.models.hirota_binn import HirotaBiNN
from src.models.lstm import LSTMClassifier
from src.models.simple_rnn import SimpleRNNClassifier
from src.models.transformer import TransformerClassifier


MODEL_FACTORIES = {
    "hirota_binn": lambda v, e, h, c, d: HirotaBiNN(vocab_size=v, embed_dim=e, hidden_dim=h, num_classes=c, dropout=d),
    "lstm": lambda v, e, h, c, d: LSTMClassifier(vocab_size=v, embed_dim=e, hidden_dim=h, num_classes=c, dropout=d),
    "rnn": lambda v, e, h, c, d: SimpleRNNClassifier(vocab_size=v, embed_dim=e, hidden_dim=h, num_classes=c, dropout=d),
    "transformer": lambda v, e, h, c, d: TransformerClassifier(vocab_size=v, embed_dim=e, num_heads=4, dim_feedforward=h*4, num_layers=2, num_classes=c, dropout=d),
}


def export_model_to_onnx(
    model_name: str,
    output_dir: str = "docs/models",
    vocab_size: int = 5000,
    embed_dim: int = 128,
    hidden_dim: int = 128,
    num_classes: int = 3,
    seq_len: int = 32,
    opset_version: int = 17,
) -> Path:
    """Exports a specified model to ONNX and validates the graph structure."""
    canonical = model_name.lower().replace("-", "_")
    if canonical not in MODEL_FACTORIES:
        raise ValueError(f"Unknown model name '{model_name}'. Choose from: {list(MODEL_FACTORIES.keys())}")

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    onnx_file = out_path / f"{canonical}.onnx"

    model = MODEL_FACTORIES[canonical](vocab_size, embed_dim, hidden_dim, num_classes, 0.0)
    model.eval()

    # Dummy input with batch_size=1 to avoid symbolic RNN shape warnings
    dummy_input = torch.randint(1, vocab_size, (1, seq_len), dtype=torch.long)

    print(f"[*] Exporting '{canonical}' to ONNX at: {onnx_file}...")
    torch.onnx.export(
        model,
        dummy_input,
        str(onnx_file),
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=["input_ids"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch_size", 1: "seq_len"},
            "logits": {0: "batch_size"},
        },
    )

    # Validate ONNX model integrity
    onnx_model = onnx.load(str(onnx_file))
    onnx.checker.check_model(onnx_model)
    file_size_kb = onnx_file.stat().st_size / 1024
    print(f"[+] Successfully exported and verified: {onnx_file} ({file_size_kb:.1f} KB)")
    return onnx_file


def main():
    parser = argparse.ArgumentParser(description="Export PyTorch sequence models to ONNX for Netron")
    parser.add_argument(
        "--model",
        type=str,
        default="hirota_binn",
        choices=["hirota_binn", "lstm", "rnn", "transformer", "all"],
        help="Model to export (default: hirota_binn)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="docs/models",
        help="Destination directory (default: docs/models)",
    )
    parser.add_argument("--vocab-size", type=int, default=5000, help="Vocabulary size")
    parser.add_argument("--embed-dim", type=int, default=128, help="Embedding dimension")
    parser.add_argument("--hidden-dim", type=int, default=128, help="Hidden state dimension")
    parser.add_argument("--num-classes", type=int, default=3, help="Number of classes")
    parser.add_argument("--seq-len", type=int, default=32, help="Sequence length for tracing")
    args = parser.parse_args()

    targets = list(MODEL_FACTORIES.keys()) if args.model == "all" else [args.model]
    for m in targets:
        export_model_to_onnx(
            model_name=m,
            output_dir=args.output_dir,
            vocab_size=args.vocab_size,
            embed_dim=args.embed_dim,
            hidden_dim=args.hidden_dim,
            num_classes=args.num_classes,
            seq_len=args.seq_len,
        )


if __name__ == "__main__":
    main()
