# Recreate Model Architecture Graph (No Images / No Graphviz) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Recreate PyTorch model architecture DAG extraction (inspired by `torchview`) in pure Python, providing structured JSON, formatted ASCII tables, and native text-based Mermaid flowcharts while completely removing all image files, Graphviz dependencies, and image-generation scripts.

**Architecture:** A lightweight dynamic execution tracer (`ArchitectureTracer`) using a custom `torch.Tensor` subclass (`TracedTensor`) to propagate module provenance through tensor operations (such as slicing, packing, and pooling) during a forward pass. Traced modules are compiled into an `ArchitectureGraph` comprising `ArchitectureNode` instances and directed edges, exportable to JSON, ASCII tables, and Mermaid flowcharts without external binaries.

**Tech Stack:** Python 3.12, PyTorch 2.2+, pytest, standard library (`typing`, `dataclasses`, `argparse`).

**Spec:** [`docs/superpowers/specs/2026-11-05-model-architecture-graph-spec.md`](file:///e:/2027/NCKH/Bi-Linear%20Paper/docs/superpowers/specs/2026-11-05-model-architecture-graph-spec.md)

## Global Constraints

- Absolutely no external binary dependencies (no Graphviz, `dot.exe`, or pygraphviz).
- Zero image generation: no PNG, PDF, JPG, or SVG image files may be written to disk.
- Remove `torchview` and `graphviz` from `requirements.txt`.
- Support arbitrary PyTorch `nn.Module` models, specifically `HirotaBiNN`, `LSTMClassifier`, `TransformerClassifier`, and `SimpleRNNClassifier`.
- Safely handle multi-branch DAG topology (e.g., forward and backward pooling branches merging into `HirotaBilinearFusion`).
- Strictly adhere to the Global Test File Cleanup Policy: delete any scratch verification files immediately after use.

## Review Focus

1. **Non-Module Tensor Ops & Slicing:** Verify that provenance propagates across non-module tensor operations (e.g., `rnn_out[:, :, :hidden_dim]`) so downstream modules (`hirota_fusion`) connect properly to upstream modules (`rnn`).
2. **Multi-Input / Multi-Branch Fusion:** Verify that multi-input modules (like `HirotaBilinearFusion(f, g)`) record directed edges from all input parent branches.
3. **Variable Module Hierarchy Depth:** Verify that `depth=1` keeps top-level modules while `depth=2` unfolds composite submodules (like `Linear` and `LayerNorm` inside `HirotaBilinearFusion`).
4. **PackedSequence Compatibility:** Verify that `nn.utils.rnn.pack_padded_sequence` and `pad_packed_sequence` in RNN/LSTM/HirotaBiNN do not fail or lose batch sizes during forward tracing.
5. **Clean Working Tree:** Verify all image assets in `docs/figures/` and `src/models/visualize_architecture.py` are deleted, and `requirements.txt` has no Graphviz/torchview entries.

---

### Task 1: Clean Up Obsolete Image Files, Generator Script, and Dependencies

**Files:**
- Delete: `docs/figures/hirota_binn_architecture.pdf`
- Delete: `docs/figures/hirota_binn_architecture.png`
- Delete: `docs/figures/lstm_architecture.png`
- Delete: `docs/figures/rnn_architecture.png`
- Delete: `docs/figures/transformer_architecture.png`
- Delete: `src/models/visualize_architecture.py`
- Modify: `requirements.txt`

**Interfaces:**
- Consumes: Existing files in `docs/figures/`, `src/models/visualize_architecture.py`, and `requirements.txt`.
- Produces: Cleaned working tree with no image dependencies.

- [ ] **Step 1: Check existing image files and requirements**

Run: `git status --short docs/figures src/models/visualize_architecture.py requirements.txt`

- [ ] **Step 2: Remove image files and obsolete visualization script**

Run in PowerShell:
```powershell
Remove-Item -Recurse -Force docs/figures
Remove-Item -Force src/models/visualize_architecture.py
```

- [ ] **Step 3: Update `requirements.txt` to remove `torchview` and `graphviz`**

Ensure `requirements.txt` contains only:
```text
torch>=2.2.0
scikit-learn>=1.4.0
pandas>=2.2.0
matplotlib>=3.8.0
seaborn>=0.13.0
tqdm>=4.66.0
pytest>=8.0.0
```

- [ ] **Step 4: Verify test suite runs cleanly without missing packages**

Run: `pytest`
Expected: 17 passed.

- [ ] **Step 5: Commit cleanup**

```bash
git add requirements.txt
git commit -m "chore(models): remove torchview, graphviz, and obsolete image generation assets"
```

---

### Task 2: Implement Data Structures `ArchitectureNode` and Provenance Tensor `TracedTensor`

**Files:**
- Create: `src/models/architecture_tracer.py`
- Create: `tests/test_architecture_tracer.py`

**Interfaces:**
- Consumes: `torch.Tensor`, `torch.nn.Module`.
- Produces: `ArchitectureNode` dataclass, `TracedTensor` class propagating `tensor_nodes` across `__torch_function__`.

- [ ] **Step 1: Write failing test for `ArchitectureNode` and `TracedTensor`**

In `tests/test_architecture_tracer.py`:
```python
import torch
import pytest
from src.models.architecture_tracer import ArchitectureNode, TracedTensor

def test_architecture_node_initialization():
    node = ArchitectureNode(
        node_id="embedding",
        name="embedding",
        module_type="Embedding",
        depth=1,
        input_shapes=[(8, 32)],
        output_shapes=[(8, 32, 128)],
        num_parameters=640000,
        trainable_parameters=640000,
    )
    assert node.node_id == "embedding"
    assert node.module_type == "Embedding"
    assert node.num_parameters == 640000
    assert node.to_dict()["module_type"] == "Embedding"

def test_traced_tensor_provenance_propagation():
    t = torch.randn(8, 32, 128)
    traced = t.as_subclass(TracedTensor)
    traced.tensor_nodes = ["layer_a"]

    # Slicing should propagate provenance
    sliced = traced[:, :, :64]
    assert isinstance(sliced, TracedTensor)
    assert "layer_a" in sliced.tensor_nodes

    # Arithmetic / concatenation should propagate
    t2 = torch.randn(8, 32, 64).as_subclass(TracedTensor)
    t2.tensor_nodes = ["layer_b"]
    combined = sliced + t2
    assert isinstance(combined, TracedTensor)
    assert "layer_a" in combined.tensor_nodes
    assert "layer_b" in combined.tensor_nodes
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_architecture_tracer.py::test_architecture_node_initialization -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.models.architecture_tracer'`

- [ ] **Step 3: Write minimal implementation of `ArchitectureNode` and `TracedTensor`**

In `src/models/architecture_tracer.py`:
```python
# src/models/architecture_tracer.py
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Set, Tuple, Optional
from collections.abc import Iterable, Mapping
import torch
import torch.nn as nn

@dataclass
class ArchitectureNode:
    node_id: str
    name: str
    module_type: str
    depth: int
    input_shapes: List[Tuple[int, ...]] = field(default_factory=list)
    output_shapes: List[Tuple[int, ...]] = field(default_factory=list)
    num_parameters: int = 0
    trainable_parameters: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

class TracedTensor(torch.Tensor):
    tensor_nodes: List[str]

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        if kwargs is None:
            kwargs = {}
        out = super().__torch_function__(func, types, args, kwargs)

        parents: Set[str] = set()

        def collect_nodes(obj: Any) -> None:
            if isinstance(obj, TracedTensor):
                parents.update(getattr(obj, "tensor_nodes", []))
            elif isinstance(obj, Mapping):
                for v in obj.values():
                    collect_nodes(v)
            elif isinstance(obj, Iterable) and not isinstance(obj, (str, torch.Tensor)):
                for item in obj:
                    collect_nodes(item)

        collect_nodes(args)
        collect_nodes(kwargs)

        def tag_tensor(obj: Any) -> Any:
            if isinstance(obj, torch.Tensor):
                sub = obj.as_subclass(TracedTensor)
                existing = getattr(sub, "tensor_nodes", [])
                sub.tensor_nodes = list(set(existing) | parents)
                return sub
            elif isinstance(obj, tuple):
                if hasattr(obj, "_fields"):
                    return type(obj)(*(tag_tensor(x) for x in obj))
                return tuple(tag_tensor(x) for x in obj)
            elif isinstance(obj, list):
                return [tag_tensor(x) for x in obj]
            return obj

        return tag_tensor(out)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_architecture_tracer.py -v`
Expected: 2 passed.

- [ ] **Step 5: Commit**

```bash
git add src/models/architecture_tracer.py tests/test_architecture_tracer.py
git commit -m "feat(models): implement ArchitectureNode and TracedTensor with provenance propagation"
```

---

### Task 3: Implement `ArchitectureGraph` with Table, JSON, and Mermaid Export

**Files:**
- Modify: `src/models/architecture_tracer.py`
- Modify: `tests/test_architecture_tracer.py`

**Interfaces:**
- Consumes: `ArchitectureNode`, list of edges `Tuple[str, str]`.
- Produces: `ArchitectureGraph` class with `to_dict()`, `to_table()`, `to_mermaid()`, and `summary()`.

- [ ] **Step 1: Write failing test for `ArchitectureGraph` formats**

Append to `tests/test_architecture_tracer.py`:
```python
from src.models.architecture_tracer import ArchitectureGraph

def test_architecture_graph_exporters():
    graph = ArchitectureGraph()
    node_a = ArchitectureNode(
        node_id="embed",
        name="embedding",
        module_type="Embedding",
        depth=1,
        input_shapes=[(8, 32)],
        output_shapes=[(8, 32, 128)],
        num_parameters=640000,
        trainable_parameters=640000,
    )
    node_b = ArchitectureNode(
        node_id="fc",
        name="classifier",
        module_type="Linear",
        depth=1,
        input_shapes=[(8, 128)],
        output_shapes=[(8, 3)],
        num_parameters=387,
        trainable_parameters=387,
    )
    graph.add_node(node_a)
    graph.add_node(node_b)
    graph.add_edge("embed", "fc")

    # JSON export
    data = graph.to_dict()
    assert len(data["nodes"]) == 2
    assert data["edges"] == [("embed", "fc")]
    assert data["total_parameters"] == 640387

    # Table export
    table = graph.to_table()
    assert "Embedding" in table
    assert "classifier" in table
    assert "640,000" in table

    # Mermaid export
    mermaid = graph.to_mermaid()
    assert "flowchart TD" in mermaid
    assert "embed" in mermaid
    assert "fc" in mermaid
    assert "-->" in mermaid
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_architecture_tracer.py::test_architecture_graph_exporters -v`
Expected: FAIL with `ImportError: cannot import name 'ArchitectureGraph'`

- [ ] **Step 3: Implement `ArchitectureGraph`**

In `src/models/architecture_tracer.py`, append:
```python
@dataclass
class ArchitectureGraph:
    nodes: Dict[str, ArchitectureNode] = field(default_factory=dict)
    edges: List[Tuple[str, str]] = field(default_factory=list)

    def add_node(self, node: ArchitectureNode) -> None:
        self.nodes[node.node_id] = node

    def add_edge(self, source_id: str, target_id: str) -> None:
        edge = (source_id, target_id)
        if edge not in self.edges:
            self.edges.append(edge)

    @property
    def total_parameters(self) -> int:
        return sum(n.num_parameters for n in self.nodes.values())

    @property
    def trainable_parameters(self) -> int:
        return sum(n.trainable_parameters for n in self.nodes.values())

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_parameters": self.total_parameters,
            "trainable_parameters": self.trainable_parameters,
            "nodes": [node.to_dict() for node in self.nodes.values()],
            "edges": list(self.edges),
        }

    def to_table(self) -> str:
        sep = "=" * 105
        subsep = "-" * 105
        lines = [
            sep,
            f"{'Layer (Node ID)':<24} | {'Type':<22} | {'Input Shape':<24} | {'Output Shape':<20} | {'Param #'}",
            sep,
        ]
        for node in self.nodes.values():
            in_str = ", ".join(str(list(s)) for s in node.input_shapes) if node.input_shapes else "[]"
            out_str = ", ".join(str(list(s)) for s in node.output_shapes) if node.output_shapes else "[]"
            lines.append(
                f"{node.node_id:<24} | {node.module_type:<22} | {in_str:<24} | {out_str:<20} | {node.num_parameters:>10,d}"
            )
        lines.append(subsep)
        lines.append(f"Total Parameters:     {self.total_parameters:>12,d}")
        lines.append(f"Trainable Parameters: {self.trainable_parameters:>12,d}")
        lines.append(sep)
        return "\n".join(lines)

    def to_mermaid(self, direction: str = "TD") -> str:
        lines = [f"flowchart {direction}"]
        # Define nodes
        for node in self.nodes.values():
            out_shape_str = ", ".join(str(list(s)) for s in node.output_shapes)
            label = f"\"{node.name}<br/><b>{node.module_type}</b><br/>{out_shape_str}\""
            lines.append(f"    {node.node_id}[{label}]")

        # Define edges
        for src, dst in self.edges:
            lines.append(f"    {src} --> {dst}")
        return "\n".join(lines)

    def summary(self) -> str:
        table_str = self.to_table()
        edge_str = "\n".join(f"  {src} --> {dst}" for src, dst in self.edges)
        return f"{table_str}\n\nComputational Dataflow Graph:\n{edge_str}"
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_architecture_tracer.py -v`
Expected: 3 passed.

- [ ] **Step 5: Commit**

```bash
git add src/models/architecture_tracer.py tests/test_architecture_tracer.py
git commit -m "feat(models): implement ArchitectureGraph with table, JSON, and Mermaid exports"
```

---

### Task 4: Implement `ArchitectureTracer` and `trace_model` Function

**Files:**
- Modify: `src/models/architecture_tracer.py`
- Modify: `src/models/__init__.py`
- Modify: `tests/test_architecture_tracer.py`

**Interfaces:**
- Consumes: PyTorch `nn.Module`, input tensors / args / kwargs, `depth: int`.
- Produces: `trace_model(model: nn.Module, *args, depth: int = 1, **kwargs) -> ArchitectureGraph`.

- [ ] **Step 1: Write failing test for `trace_model`**

Append to `tests/test_architecture_tracer.py`:
```python
from src.models.architecture_tracer import trace_model

class SimpleToyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(10, 20)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(20, 5)

    def forward(self, x):
        return self.fc2(self.relu(self.fc1(x)))

def test_trace_model_simple():
    model = SimpleToyModel()
    dummy_input = torch.randn(4, 10)
    graph = trace_model(model, dummy_input, depth=1)

    assert "fc1" in graph.nodes
    assert "fc2" in graph.nodes
    assert ("fc1", "relu") in graph.edges or ("fc1", "fc2") in graph.edges
    assert graph.nodes["fc1"].input_shapes == [(4, 10)]
    assert graph.nodes["fc1"].output_shapes == [(4, 20)]
    assert graph.nodes["fc2"].output_shapes == [(4, 5)]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_architecture_tracer.py::test_trace_model_simple -v`
Expected: FAIL with `ImportError: cannot import name 'trace_model'`

- [ ] **Step 3: Implement `ArchitectureTracer` and `trace_model`**

In `src/models/architecture_tracer.py`, append:
```python
class ArchitectureTracer:
    def __init__(self, depth: int = 1):
        self.max_depth = depth
        self.graph = ArchitectureGraph()
        self.module_stack: List[Tuple[str, nn.Module]] = []
        self._orig_call = nn.Module.__call__

    def _get_shapes(self, obj: Any) -> List[Tuple[int, ...]]:
        shapes: List[Tuple[int, ...]] = []
        if isinstance(obj, torch.Tensor):
            shapes.append(tuple(obj.shape))
        elif isinstance(obj, Mapping):
            for v in obj.values():
                shapes.extend(self._get_shapes(v))
        elif isinstance(obj, Iterable) and not isinstance(obj, (str, torch.Tensor)):
            for x in obj:
                shapes.extend(self._get_shapes(x))
        return shapes

    def _collect_producers(self, obj: Any) -> Set[str]:
        prods: Set[str] = set()
        if isinstance(obj, TracedTensor):
            prods.update(getattr(obj, "tensor_nodes", []))
        elif isinstance(obj, Mapping):
            for v in obj.values():
                prods.update(self._collect_producers(v))
        elif isinstance(obj, Iterable) and not isinstance(obj, (str, torch.Tensor)):
            for item in obj:
                prods.update(self._collect_producers(item))
        return prods

    def _tag_producers(self, obj: Any, node_id: str) -> Any:
        if isinstance(obj, torch.Tensor):
            sub = obj.as_subclass(TracedTensor)
            sub.tensor_nodes = [node_id]
            return sub
        elif isinstance(obj, tuple):
            if hasattr(obj, "_fields"):
                return type(obj)(*(self._tag_producers(x, node_id) for x in obj))
            return tuple(self._tag_producers(x, node_id) for x in obj)
        elif isinstance(obj, list):
            return [self._tag_producers(x, node_id) for x in obj]
        return obj

    def trace(self, model: nn.Module, *args: Any, **kwargs: Any) -> ArchitectureGraph:
        tracer = self
        module_names: Dict[nn.Module, str] = {}
        for name, mod in model.named_modules():
            module_names[mod] = name if name else model.__class__.__name__

        def custom_call(mod: nn.Module, *m_args: Any, **m_kwargs: Any) -> Any:
            depth = len(tracer.module_stack)
            mod_name = module_names.get(mod, mod.__class__.__name__)
            is_root = (mod is model)

            if not is_root and depth <= tracer.max_depth:
                node_id = mod_name
                prods = tracer._collect_producers((m_args, m_kwargs))
                for p in prods:
                    if p != node_id and p != "input":
                        tracer.graph.add_edge(p, node_id)

                tracer.module_stack.append((node_id, mod))
                try:
                    out = tracer._orig_call(mod, *m_args, **m_kwargs)
                finally:
                    tracer.module_stack.pop()

                in_shapes = tracer._get_shapes((m_args, m_kwargs))
                out_shapes = tracer._get_shapes(out)
                total_params = sum(p.numel() for p in mod.parameters())
                trainable_params = sum(p.numel() for p in mod.parameters() if p.requires_grad)

                node = ArchitectureNode(
                    node_id=node_id,
                    name=mod_name,
                    module_type=mod.__class__.__name__,
                    depth=depth,
                    input_shapes=in_shapes,
                    output_shapes=out_shapes,
                    num_parameters=total_params,
                    trainable_parameters=trainable_params,
                )
                tracer.graph.add_node(node)
                return tracer._tag_producers(out, node_id)
            else:
                tracer.module_stack.append(("internal", mod))
                try:
                    return tracer._orig_call(mod, *m_args, **m_kwargs)
                finally:
                    tracer.module_stack.pop()

        nn.Module.__call__ = custom_call
        try:
            traced_args = [self._tag_producers(a, "input") for a in args]
            traced_kwargs = {k: self._tag_producers(v, "input") for k, v in kwargs.items()}
            was_training = model.training
            model.eval()
            with torch.no_grad():
                _ = model(*traced_args, **traced_kwargs)
            model.train(was_training)
        finally:
            nn.Module.__call__ = self._orig_call

        return self.graph

def trace_model(
    model: nn.Module,
    *args: Any,
    depth: int = 1,
    **kwargs: Any,
) -> ArchitectureGraph:
    tracer = ArchitectureTracer(depth=depth)
    return tracer.trace(model, *args, **kwargs)
```

Also update `src/models/__init__.py` to export `ArchitectureNode`, `ArchitectureGraph`, `ArchitectureTracer`, and `trace_model`.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_architecture_tracer.py -v`
Expected: 4 passed.

- [ ] **Step 5: Commit**

```bash
git add src/models/architecture_tracer.py src/models/__init__.py tests/test_architecture_tracer.py
git commit -m "feat(models): implement ArchitectureTracer and trace_model"
```

---

### Task 5: Implement Pure-Text CLI Tool `src/models/inspect_architecture.py`

**Files:**
- Create: `src/models/inspect_architecture.py`
- Modify: `tests/test_architecture_tracer.py`

**Interfaces:**
- Consumes: Models from `src.models`, `trace_model`.
- Produces: Executable CLI tool outputting tables, Mermaid strings, or JSON without any image generation.

- [ ] **Step 1: Write failing test for `inspect_architecture.py`**

Append to `tests/test_architecture_tracer.py`:
```python
import subprocess
import sys

def test_cli_inspect_architecture():
    cmd = [
        sys.executable,
        "src/models/inspect_architecture.py",
        "--model", "hirota_binn",
        "--format", "table"
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    assert res.returncode == 0
    assert "HirotaBilinearFusion" in res.stdout
    assert "Total Parameters:" in res.stdout
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_architecture_tracer.py::test_cli_inspect_architecture -v`
Expected: FAIL because `src/models/inspect_architecture.py` does not exist yet.

- [ ] **Step 3: Implement `src/models/inspect_architecture.py`**

Write `src/models/inspect_architecture.py`:
```python
# src/models/inspect_architecture.py
import sys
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
        elif args.format == "json":
            import json
            content = json.dumps(graph.to_dict(), indent=2)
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_architecture_tracer.py::test_cli_inspect_architecture -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/models/inspect_architecture.py tests/test_architecture_tracer.py
git commit -m "feat(models): implement inspect_architecture CLI tool"
```

---

### Task 6: End-to-End Tracing Verification Across All Project Models

**Files:**
- Modify: `tests/test_architecture_tracer.py`

**Interfaces:**
- Consumes: All models (`HirotaBiNN`, `LSTMClassifier`, `TransformerClassifier`, `SimpleRNNClassifier`), `trace_model`.
- Produces: Comprehensive test suite verifying architecture tracing, edge connectivity, and zero image generation across all models.

- [ ] **Step 1: Write integration tests for all models**

Append to `tests/test_architecture_tracer.py`:
```python
from src.models import (
    HirotaBiNN,
    SimpleRNNClassifier,
    LSTMClassifier,
    TransformerClassifier,
)

def test_trace_hirota_binn_topology():
    model = HirotaBiNN(vocab_size=5000, embed_dim=128, hidden_dim=128, num_classes=3)
    x = torch.randint(1, 5000, (8, 24))
    lengths = torch.full((8,), 24)

    graph = trace_model(model, x, lengths, depth=1)

    # Required nodes
    assert "embedding" in graph.nodes
    assert "embedding_dropout" in graph.nodes
    assert "rnn" in graph.nodes
    assert "hirota_fusion" in graph.nodes
    assert "classifier" in graph.nodes

    # Required edges
    assert ("embedding", "embedding_dropout") in graph.edges
    assert ("embedding_dropout", "rnn") in graph.edges
    assert ("rnn", "hirota_fusion") in graph.edges
    assert ("hirota_fusion", "classifier") in graph.edges

    # Output shapes
    assert graph.nodes["classifier"].output_shapes == [(8, 3)]

def test_trace_hirota_binn_nested_depth():
    model = HirotaBiNN(vocab_size=5000, embed_dim=128, hidden_dim=128, num_classes=3)
    x = torch.randint(1, 5000, (8, 24))
    lengths = torch.full((8,), 24)

    graph = trace_model(model, x, lengths, depth=2)
    # Inside hirota_fusion (depth=2), submodules should be visible
    node_types = [n.module_type for n in graph.nodes.values()]
    assert "LayerNorm" in node_types
    assert "GELU" in node_types

def test_trace_lstm_and_rnn_classifiers():
    for cls in [LSTMClassifier, SimpleRNNClassifier]:
        model = cls(vocab_size=1000, embed_dim=64, hidden_dim=64, num_classes=3)
        x = torch.randint(1, 1000, (4, 16))
        lengths = torch.full((4,), 16)
        graph = trace_model(model, x, lengths, depth=1)

        assert "embedding" in graph.nodes
        assert "rnn" in graph.nodes
        assert "classifier" in graph.nodes
        assert ("embedding", "dropout") in graph.edges or ("dropout", "rnn") in graph.edges
        assert ("rnn", "classifier") in graph.edges

def test_trace_transformer_classifier():
    model = TransformerClassifier(
        vocab_size=1000, embed_dim=64, num_heads=4, dim_feedforward=128, num_layers=2, num_classes=3
    )
    x = torch.randint(1, 1000, (4, 16))
    lengths = torch.full((4,), 16)
    graph = trace_model(model, x, lengths, depth=1)

    assert "embedding" in graph.nodes
    assert "transformer_encoder" in graph.nodes
    assert "classifier" in graph.nodes
    assert ("embedding", "pos_encoder") in graph.edges
    assert ("transformer_encoder", "classifier") in graph.edges or ("final_norm", "classifier") in graph.edges
```

- [ ] **Step 2: Run all tests in test suite**

Run: `pytest tests/test_architecture_tracer.py -v`
Expected: All tests pass.

- [ ] **Step 3: Run entire repository test suite**

Run: `pytest -v`
Expected: All 22+ tests pass without warnings or failures.

- [ ] **Step 4: Verify zero image files are generated in repo**

Run in PowerShell:
```powershell
Get-ChildItem -Recurse -Include *.png, *.pdf, *.svg, *.gv
```
Expected: Empty list.

- [ ] **Step 5: Commit**

```bash
git add tests/test_architecture_tracer.py
git commit -m "test(models): add comprehensive integration tests for architecture tracing across all baseline models"
```
