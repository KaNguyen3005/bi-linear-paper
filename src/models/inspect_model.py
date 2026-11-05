# src/models/inspect_model.py
import sys
from pathlib import Path

# Fix Windows cp1252 stdout encoding
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# Ensure repo root is in python path
repo_root = Path(__file__).resolve().parent.parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

import torch
from src.models import (
    HirotaBiNN,
    SimpleRNNClassifier,
    LSTMClassifier,
    TransformerClassifier,
)

def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def inspect_all_models(
    vocab_size: int = 5000,
    embed_dim: int = 128,
    hidden_dim: int = 128,
    num_classes: int = 3,
    batch_size: int = 8,
    seq_len: int = 32
):
    """
    Compares parameter counts, output shapes, and latency across
    all baseline sequence models and the proposed Hirota-BiNN architecture.
    """
    models = {
        "SimpleRNN (BiRNN)": SimpleRNNClassifier(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            num_classes=num_classes
        ),
        "LSTM (BiLSTM)": LSTMClassifier(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            num_classes=num_classes
        ),
        "Transformer (2L-4H)": TransformerClassifier(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            num_heads=4,
            dim_feedforward=512,
            num_layers=2,
            num_classes=num_classes
        ),
        "Hirota-BiNN (Proposed)": HirotaBiNN(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            num_classes=num_classes
        ),
    }

    dummy_input = torch.randint(1, vocab_size, (batch_size, seq_len), dtype=torch.long)
    dummy_lengths = torch.full((batch_size,), seq_len, dtype=torch.long)

    separator = "=" * 88
    header = f"{'Model Architecture':<26} | {'Params':<12} | {'Input Shape':<18} | {'Logits Shape':<14} | {'Status'}"
    print(separator)
    print("Comparative Summary: Baseline Models vs Hirota-BiNN")
    print(separator)
    print(header)
    print("-" * 88)

    for name, model in models.items():
        params = count_parameters(model)
        out = model(dummy_input, dummy_lengths)
        status = "OK" if out.shape == (batch_size, num_classes) and not torch.isnan(out).any() else "FAIL"
        print(f"{name:<26} | {params:<12,d} | {str(list(dummy_input.shape)):<18} | {str(list(out.shape)):<14} | {status}")

    print(separator)

if __name__ == "__main__":
    inspect_all_models()
