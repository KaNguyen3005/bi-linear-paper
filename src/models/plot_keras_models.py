# src/models/plot_keras_models.py
"""
Generates publication-quality neural network architecture diagrams
using Keras 3 and Graphviz (matching the iconic Keras black-header table format).
"""
import os
import sys
import argparse
from pathlib import Path

# Automatically ensure Graphviz bin is in PATH on Windows
potential_graphviz_paths = [
    Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Graphviz" / "Graphviz-16.1.0-win64" / "bin",
    Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Graphviz" / "bin",
    Path("C:/Program Files/Graphviz/bin"),
    Path("C:/Program Files (x86)/Graphviz/bin"),
]
for p in potential_graphviz_paths:
    if p.exists() and str(p) not in os.environ.get("PATH", ""):
        os.environ["PATH"] = str(p) + os.pathsep + os.environ.get("PATH", "")

# Default backend to PyTorch
if "KERAS_BACKEND" not in os.environ:
    os.environ["KERAS_BACKEND"] = "torch"

repo_root = Path(__file__).resolve().parent.parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

import keras
from src.models.keras_models import (
    build_hirota_binn,
    build_lstm_classifier,
    build_simplernn_classifier,
    build_transformer_classifier,
)


def get_keras_model(
    model_name: str,
    vocab_size: int = 5000,
    embed_dim: int = 128,
    hidden_dim: int = 128,
    num_classes: int = 3,
    seq_len: int = 32,
) -> keras.Model:
    name = model_name.lower().replace("-", "_")
    if name in ("hirota_binn", "hirota", "proposed"):
        return build_hirota_binn(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            num_classes=num_classes,
            seq_len=seq_len,
        )
    elif name in ("lstm", "bilstm"):
        return build_lstm_classifier(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            num_classes=num_classes,
            seq_len=seq_len,
        )
    elif name in ("rnn", "birnn", "simplernn"):
        return build_simplernn_classifier(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            num_classes=num_classes,
            seq_len=seq_len,
        )
    elif name in ("transformer", "trans"):
        return build_transformer_classifier(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            num_heads=4,
            dim_feedforward=512,
            num_layers=2,
            num_classes=num_classes,
            seq_len=seq_len,
        )
    else:
        raise ValueError(f"Unknown model name: {model_name}. Choose from: hirota_binn, lstm, transformer, rnn")


def plot_model_diagram(
    model_name: str = "hirota_binn",
    output_dir: str = "docs/figures/keras",
    file_format: str = "png",
    dpi: int = 300,
    expand_nested: bool = True,
    show_layer_names: bool = True,
    show_shapes: bool = True,
) -> Path:
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    model = get_keras_model(model_name)
    filename = f"{model_name.lower().replace('-', '_')}_keras.{file_format}"
    filepath = out_path / filename

    print(f"[*] Rendering Keras diagram for {model.name} to {filepath} (dpi={dpi})...")

    keras.utils.plot_model(
        model,
        to_file=str(filepath),
        show_shapes=show_shapes,
        show_layer_names=show_layer_names,
        rankdir="TB",
        expand_nested=expand_nested,
        dpi=dpi,
    )
    print(f"[+] Successfully saved Keras architecture diagram to: {filepath}")
    return filepath


def main():
    parser = argparse.ArgumentParser(description="Plot Keras 3 Neural Network Architecture Diagrams")
    parser.add_argument(
        "--model",
        type=str,
        default="all",
        choices=["hirota_binn", "lstm", "transformer", "rnn", "all"],
        help="Model architecture to plot (default: all)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="docs/figures/keras",
        help="Directory to save the diagram (default: docs/figures/keras)",
    )
    parser.add_argument(
        "--format",
        type=str,
        default="png",
        choices=["png", "pdf"],
        help="Output format (default: png)",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Resolution DPI (default: 300)",
    )

    args = parser.parse_args()
    models = ["hirota_binn", "lstm", "transformer", "rnn"] if args.model == "all" else [args.model]

    for m in models:
        plot_model_diagram(
            model_name=m,
            output_dir=args.output_dir,
            file_format=args.format,
            dpi=args.dpi,
        )


if __name__ == "__main__":
    main()
