# src/models/visualize_torchview.py
import os
import sys
import re
import argparse
from pathlib import Path
from collections import defaultdict
from typing import Optional, List, Tuple

# Ensure Graphviz bin is in PATH on Windows if installed in local AppData or Program Files
potential_graphviz_paths = [
    Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Graphviz" / "Graphviz-16.1.0-win64" / "bin",
    Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Graphviz" / "bin",
    Path("C:/Program Files/Graphviz/bin"),
    Path("C:/Program Files (x86)/Graphviz/bin"),
]
for p in potential_graphviz_paths:
    if p.exists() and str(p) not in os.environ.get("PATH", ""):
        os.environ["PATH"] = str(p) + os.pathsep + os.environ.get("PATH", "")

repo_root = Path(__file__).resolve().parent.parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

import torch
import torch.nn as nn
from torchview import draw_graph
from graphviz import Source

from src.models import (
    HirotaBiNN,
    SimpleRNNClassifier,
    LSTMClassifier,
    TransformerClassifier,
)


def prune_graphviz_dot(dot_string: str, dpi: int = 300) -> str:
    """
    Prunes low-level intermediate tensor operations (FunctionNodes with fillcolor=aliceblue)
    such as __getitem__, __eq__, unsqueeze, float, clamp, div, sum, mul.
    Directly connects preceding ModuleNodes/TensorNodes to subsequent ModuleNodes/TensorNodes
    while preserving high DPI and cluster groupings.
    """
    node_pattern = re.compile(
        r'^\s*(\d+)\s+\[label=(<.*?>|".*?")\s+fillcolor=(\w+)\]',
        re.MULTILINE | re.DOTALL,
    )
    edge_pattern = re.compile(r'^\s*(\d+)\s*->\s*(\d+)', re.MULTILINE)

    keep_nodes = {}
    remove_nodes = set()

    for match in node_pattern.finditer(dot_string):
        nid, label, color = match.groups()
        # Keep only neural network modules (darkseagreen1) and input/output tensors (lightyellow)
        if color in ("darkseagreen1", "lightyellow"):
            keep_nodes[nid] = (label, color)
        else:
            remove_nodes.add(nid)

    adj = defaultdict(list)
    for src, dst in edge_pattern.findall(dot_string):
        adj[src].append(dst)

    # For each keep node, traverse through remove_nodes to find reachable keep_nodes
    new_edges = set()
    for start_node in keep_nodes:
        queue = list(adj[start_node])
        visited = set(queue)
        while queue:
            curr = queue.pop(0)
            if curr in keep_nodes:
                if curr != start_node:
                    new_edges.add((start_node, curr))
            elif curr in remove_nodes:
                for nxt in adj[curr]:
                    if nxt not in visited:
                        visited.add(nxt)
                        queue.append(nxt)

    # Reconstruct pure architecture DOT definition with high DPI
    lines = [
        "strict digraph model {",
        f'    graph [ordering=in rankdir=TB dpi={dpi}];',
        '    node [align=left fontname="Arial" fontsize=11 height=0.25 margin=0 ranksep=0.15 shape=plaintext style=filled];',
        '    edge [fontsize=10 fontname="Arial"];',
    ]
    for nid, (label, color) in keep_nodes.items():
        lines.append(f"    {nid} [label={label} fillcolor={color}]")
    for src, dst in sorted(new_edges, key=lambda x: (int(x[0]), int(x[1]))):
        lines.append(f"    {src} -> {dst}")
    lines.append("}")
    return "\n".join(lines)


def get_model_and_input(
    model_name: str,
    vocab_size: int = 5000,
    embed_dim: int = 128,
    hidden_dim: int = 128,
    num_classes: int = 3,
    batch_size: int = 8,
    seq_len: int = 32,
) -> Tuple[nn.Module, Tuple[int, ...]]:
    name = model_name.lower().replace("-", "_")
    input_size = (batch_size, seq_len)

    if name in ("hirota_binn", "hirota", "proposed"):
        model = HirotaBiNN(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            num_classes=num_classes,
        )
    elif name in ("lstm", "bilstm"):
        model = LSTMClassifier(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            num_classes=num_classes,
        )
    elif name in ("transformer", "trans"):
        model = TransformerClassifier(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            num_heads=4,
            dim_feedforward=512,
            num_layers=2,
            num_classes=num_classes,
        )
    elif name in ("rnn", "birnn", "simplernn"):
        model = SimpleRNNClassifier(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            num_classes=num_classes,
        )
    else:
        raise ValueError(
            f"Unknown model name: {model_name}. "
            f"Choose from: 'hirota_binn', 'lstm', 'transformer', 'rnn'"
        )

    return model, input_size


def generate_torchview_image(
    model_name: str = "hirota_binn",
    depth: int = 2,
    out_format: str = "png",
    output_dir: str = "docs/figures",
    batch_size: int = 8,
    seq_len: int = 32,
    expand_nested: bool = True,
    prune_ops: bool = False,
    dpi: int = 300,
    save: bool = True,
):
    """
    Renders high-resolution, informative neural network architecture diagrams using TorchView.

    - depth=2 reveals nested submodule architectures (e.g. differential & multiplicative
      branches inside HirotaBilinearFusion, multi-layer encoder blocks in Transformer).
    - expand_nested=True draws labeled cluster bounding boxes around nested submodules.
    - dpi=300 outputs large, crisp, razor-sharp images suitable for publications.
    - prune_ops=False displays operational dataflow (slicing, pooling, additions, multiplications).
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    model, input_size = get_model_and_input(
        model_name=model_name,
        batch_size=batch_size,
        seq_len=seq_len,
    )
    model.eval()

    filename = f"{model_name.lower().replace('-', '_')}_architecture"
    print(f"[*] Visualizing {model.__class__.__name__} (depth={depth}, expand_nested={expand_nested}, dpi={dpi}, format={out_format})...")

    # Draw computational graph via torchview
    model_graph = draw_graph(
        model=model,
        input_size=input_size,
        dtypes=[torch.long],
        depth=depth,
        expand_nested=expand_nested,
        show_shapes=True,
        hide_inner_tensors=True,
        hide_module_functions=True,
        graph_name=model.__class__.__name__,
        roll=False,
    )

    # Set high-resolution rendering and clean fonts
    model_graph.visual_graph.graph_attr["dpi"] = str(dpi)
    model_graph.visual_graph.node_attr["fontname"] = "Arial"
    model_graph.visual_graph.edge_attr["fontname"] = "Arial"

    if prune_ops:
        dot_source = prune_graphviz_dot(model_graph.visual_graph.source, dpi=dpi)
        clean_graph = Source(dot_source)
    else:
        clean_graph = model_graph.visual_graph

    if save:
        rendered_file = clean_graph.render(
            filename=filename,
            directory=str(out_path),
            format=out_format,
            cleanup=True,
        )
        print(f"[+] Successfully saved high-res diagram to: {rendered_file}")
        return clean_graph, Path(rendered_file)

    return model_graph, None


def main():
    parser = argparse.ArgumentParser(description="Create High-Resolution Architecture Diagrams with TorchView")
    parser.add_argument(
        "--model",
        type=str,
        default="all",
        choices=["hirota_binn", "lstm", "transformer", "rnn", "all"],
        help="Model architecture to draw (default: all)",
    )
    parser.add_argument(
        "--depth",
        type=int,
        default=2,
        help="Hierarchy depth to unroll sub-modules in the graph (default: 2)",
    )
    parser.add_argument(
        "--format",
        type=str,
        default="png",
        choices=["png", "pdf", "svg"],
        help="Output image format (default: png)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="docs/figures",
        help="Directory to save the diagram (default: docs/figures)",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Image resolution DPI (default: 300 for crisp, large diagrams)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Dummy batch size (default: 8)",
    )
    parser.add_argument(
        "--seq-len",
        type=int,
        default=32,
        help="Sequence length (default: 32)",
    )
    parser.add_argument(
        "--no-expand-nested",
        action="store_true",
        help="Do not draw cluster boxes around nested submodules",
    )
    parser.add_argument(
        "--prune-ops",
        action="store_true",
        help="Prune intermediate tensor operations, showing only module nodes",
    )

    args = parser.parse_args()
    models_to_draw = (
        ["hirota_binn", "lstm", "transformer", "rnn"]
        if args.model == "all"
        else [args.model]
    )

    for m in models_to_draw:
        generate_torchview_image(
            model_name=m,
            depth=args.depth,
            out_format=args.format,
            output_dir=args.output_dir,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            expand_nested=not args.no_expand_nested,
            prune_ops=args.prune_ops,
            dpi=args.dpi,
        )


if __name__ == "__main__":
    main()
