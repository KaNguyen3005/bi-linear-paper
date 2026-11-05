# Model Architecture Graph & Pure-Text Inspection Specification

## 1. Background & Problem Statement

In previous iterations, model visualization in this repository relied on `torchview` and `graphviz`, which generated raster PNG and vector PDF images in `docs/figures/` via `src/models/visualize_architecture.py`.

This approach introduced several major pain points:
1. **Heavy Binary & System Dependencies:** Requires external Graphviz binaries (`dot.exe`), causing Windows PATH issues and brittle CI/CD execution.
2. **Repository Clutter:** Generates binary image files (`.png`, `.pdf`) in the repo that are difficult to diff and manage across git branches.
3. **Rigid Presentation:** Rendered images cannot be embedded into text-based markdown documentation (like GitHub / Obsidian / Notion) dynamically, nor can their graph structure be queried programmatically.

## 2. Objective

Recreate the model architecture extraction and DAG tracing capabilities inspired by `torchview`, but:
1. **Completely eliminate all image rendering and Graphviz dependencies:** No `graphviz`, no `torchview`, no `dot` engine, and no PNG/PDF generation.
2. **Pure Python Architecture Tracer:** Trace PyTorch `nn.Module` forward passes dynamically, recording module hierarchies, input/output tensor shapes, parameter counts, and exact directed dataflow edges (even across non-module operations like tensor slicing and packing).
3. **Multi-Format Structured Export:** Support structured JSON dictionary export, formatted ASCII/Markdown summary tables, and text-based Mermaid flowchart syntax (`flowchart TD`) for native rendering in GitHub and documentation viewers.
4. **Clean Up Obsolete Assets:** Permanently delete all generated images in `docs/figures/`, remove `src/models/visualize_architecture.py`, and remove `torchview` and `graphviz` from `requirements.txt`.

## 3. Architecture & Core Components

### 3.1 `TracedTensor` (Tensor Dataflow Provenance)
Subclasses `torch.Tensor` and overrides `__torch_function__`:
- Attaches provenance metadata (`tensor_nodes: List[str]`) representing producer module IDs.
- Automatically propagates producer IDs across built-in PyTorch operations (slices `x[:, :, :H]`, indexing, arithmetic, concat) so that downstream modules receive explicit provenance of where their inputs originated.
- Handles container types safely (tuples, lists, dicts, and `PackedSequence`).

### 3.2 `ArchitectureNode`
Data class representing a single executed module node in the model graph:
- `node_id: str`: Unique identifier (e.g., `embedding`, `rnn`, `hirota_fusion`).
- `name: str`: Attribute path in parent module.
- `module_type: str`: Class name (e.g., `Embedding`, `LSTM`, `HirotaBilinearFusion`).
- `depth: int`: Nesting depth in module hierarchy (1 for top-level modules).
- `input_shapes: List[Tuple[int, ...]]`: Shapes of all input tensors.
- `output_shapes: List[Tuple[int, ...]]`: Shapes of all output tensors.
- `num_parameters: int`: Total number of parameters in this module.
- `trainable_parameters: int`: Trainable parameter count.

### 3.3 `ArchitectureGraph`
Encapsulates the complete traced architecture:
- `nodes: Dict[str, ArchitectureNode]`
- `edges: List[Tuple[str, str]]`: Directed pairs `(source_id, target_id)`.
- `total_parameters: int`
- `trainable_parameters: int`
- `to_dict() -> Dict[str, Any]`: JSON-serializable representation of nodes and edges.
- `to_table() -> str`: Formatted text table with columns `Layer (Depth)`, `Type`, `Input Shape`, `Output Shape`, `Param #`.
- `to_mermaid(direction: str = "TD") -> str`: Generates standard Mermaid flowchart syntax (`flowchart TD`) with layer labels and tensor dimensions.

### 3.4 `ArchitectureTracer` & `trace_model`
- Context manager that intercepts `torch.nn.Module.__call__`.
- Allows configurable `depth` filtering (e.g., `depth=1` keeps top-level pipeline modules, `depth=2` unfolds composite layers like `HirotaBilinearFusion`).
- Thread-safe and properly resets `nn.Module.__call__` even if exceptions occur during forward pass.

### 3.5 CLI Tool: `src/models/inspect_architecture.py`
A CLI tool replacing `visualize_architecture.py`:
- Arguments: `--model [hirota_binn|lstm|transformer|rnn|all]`, `--depth [int]`, `--format [table|mermaid|json]`, `--output [path]`.
- Prints directly to stdout or writes text/markdown files. Never generates image files.

## 4. Asset Cleanup Plan
- Delete `docs/figures/hirota_binn_architecture.pdf`
- Delete `docs/figures/hirota_binn_architecture.png`
- Delete `docs/figures/lstm_architecture.png`
- Delete `docs/figures/rnn_architecture.png`
- Delete `docs/figures/transformer_architecture.png`
- Remove `docs/figures/` folder.
- Delete `src/models/visualize_architecture.py`.
- Remove `torchview>=0.2.7` and `graphviz>=0.21.0` from `requirements.txt`.
