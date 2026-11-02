# src/models/inspect_model.py
import sys
from pathlib import Path

# Ensure repo root is in python path
repo_root = Path(__file__).resolve().parent.parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

import torch
from torchinfo import summary
from src.models.hirota_binn import HirotaBiNN

def inspect_hirota_architecture(
    vocab_size: int = 1000,
    embed_dim: int = 128,
    hidden_dim: int = 128,
    num_classes: int = 3,
    batch_size: int = 8,
    seq_len: int = 24,
    output_path: Path = None
) -> str:
    """
    Inspects HirotaBiNN directly using PyTorch and torchinfo,
    generating a publication-grade layer summary.
    """
    model = HirotaBiNN(
        vocab_size=vocab_size,
        embed_dim=embed_dim,
        hidden_dim=hidden_dim,
        num_classes=num_classes
    )
    input_ids = torch.randint(0, vocab_size, (batch_size, seq_len), dtype=torch.long)
    lengths = torch.full((batch_size,), seq_len, dtype=torch.long)

    model_summary = summary(
        model,
        input_data=[input_ids, lengths],
        col_names=["input_size", "output_size", "num_params"],
        verbose=0
    )
    summary_str = str(model_summary)

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        content = (
            "# Hirota-BiNN Architecture Summary (PyTorch Framework)\n\n"
            "```text\n"
            f"{summary_str}\n"
            "```\n"
        )
        output_path.write_text(content, encoding="utf-8")

    return summary_str

if __name__ == "__main__":
    repo_root = Path(__file__).resolve().parent.parent.parent
    report_file = repo_root / "docs" / "hirota_binn_architecture.md"
    summary_text = inspect_hirota_architecture(output_path=report_file)
    print(f"PyTorch architecture summary written to {report_file}")
    print(summary_text)
