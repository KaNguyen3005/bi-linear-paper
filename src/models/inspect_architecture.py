# src/models/inspect_architecture.py
import sys
import json
import argparse
from pathlib import Path
from typing import Tuple

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

repo_root = Path(__file__).resolve().parent.parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

import torch
import torch.nn as nn
from src.models import (
    HirotaBiNN,
    SimpleRNNClassifier,
    LSTMClassifier,
    TransformerClassifier,
    trace_model,
)

def get_model_and_inputs(
    model_name: str,
    vocab_size: int = 5000,
    embed_dim: int = 128,
    hidden_dim: int = 128,
    num_classes: int = 3,
    batch_size: int = 8,
    seq_len: int = 32,
) -> Tuple[nn.Module, torch.Tensor, torch.Tensor]:
    name = model_name.lower().replace("-", "_")
    dummy_x = torch.randint(1, vocab_size, (batch_size, seq_len), dtype=torch.long)
    dummy_lengths = torch.full((batch_size,), seq_len, dtype=torch.long)

    if name in ("hirota_binn", "hirota", "proposed"):
        model = HirotaBiNN(vocab_size=vocab_size, embed_dim=embed_dim, hidden_dim=hidden_dim, num_classes=num_classes)
    elif name in ("lstm", "bilstm"):
        model = LSTMClassifier(vocab_size=vocab_size, embed_dim=embed_dim, hidden_dim=hidden_dim, num_classes=num_classes)
    elif name in ("transformer", "trans"):
        model = TransformerClassifier(vocab_size=vocab_size, embed_dim=embed_dim, num_heads=4, dim_feedforward=512, num_layers=2, num_classes=num_classes)
    elif name in ("rnn", "birnn", "simplernn"):
        model = SimpleRNNClassifier(vocab_size=vocab_size, embed_dim=embed_dim, hidden_dim=hidden_dim, num_classes=num_classes)
    else:
        raise ValueError(f"Unknown model name: {model_name}. Choose from: hirota_binn, lstm, transformer, rnn")

    return model, dummy_x, dummy_lengths

def main():
    parser = argparse.ArgumentParser(description="Inspect PyTorch Model Architecture (No Images / No Graphviz)")
    parser.add_argument("--model", type=str, default="hirota_binn", choices=["hirota_binn", "lstm", "transformer", "rnn", "all"])
    parser.add_argument("--depth", type=int, default=1, help="Module hierarchy depth (default: 1)")
    parser.add_argument("--format", type=str, default="table", choices=["table", "mermaid", "json", "summary"], help="Output format")
    parser.add_argument("--output", type=str, default=None, help="Optional output text file path")

    args = parser.parse_args()
    models = ["hirota_binn", "lstm", "transformer", "rnn"] if args.model == "all" else [args.model]

    if args.format == "json":
        if args.model == "all":
            all_dict = {}
            for m in models:
                model, dummy_x, dummy_lengths = get_model_and_inputs(m)
                graph = trace_model(model, dummy_x, dummy_lengths, depth=args.depth)
                all_dict[m] = graph.to_dict()
            final_text = json.dumps(all_dict, indent=2)
        else:
            model, dummy_x, dummy_lengths = get_model_and_inputs(models[0])
            graph = trace_model(model, dummy_x, dummy_lengths, depth=args.depth)
            final_text = json.dumps(graph.to_dict(), indent=2)
    else:
        all_outputs = []
        for m in models:
            model, dummy_x, dummy_lengths = get_model_and_inputs(m)
            graph = trace_model(model, dummy_x, dummy_lengths, depth=args.depth)

            if args.format == "table":
                header = f"\n=== Model Architecture: {model.__class__.__name__} (Depth={args.depth}) ===\n"
                content = header + graph.to_table()
            elif args.format == "mermaid":
                header = f"\n### Mermaid Flowchart: {model.__class__.__name__}\n```mermaid\n"
                content = header + graph.to_mermaid() + "\n```"
            else:
                content = f"\n=== {model.__class__.__name__} ===\n" + graph.summary()

            all_outputs.append(content)
        final_text = "\n\n".join(all_outputs)

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(final_text, encoding="utf-8")
        print(f"[+] Output successfully saved to: {out_path}")
    else:
        print(final_text)

if __name__ == "__main__":
    main()
