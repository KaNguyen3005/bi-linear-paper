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


import torch.nn as nn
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
    for cls, recurrent_layer in [(LSTMClassifier, "lstm"), (SimpleRNNClassifier, "rnn")]:
        model = cls(vocab_size=1000, embed_dim=64, hidden_dim=64, num_classes=3)
        x = torch.randint(1, 1000, (4, 16))
        lengths = torch.full((4,), 16)
        graph = trace_model(model, x, lengths, depth=1)

        assert "embedding" in graph.nodes
        assert recurrent_layer in graph.nodes
        assert "classifier" in graph.nodes
        assert ("embedding", "embedding_dropout") in graph.edges or ("embedding", recurrent_layer) in graph.edges
        assert (recurrent_layer, "dropout") in graph.edges or (recurrent_layer, "classifier") in graph.edges

def test_trace_transformer_classifier():
    model = TransformerClassifier(
        vocab_size=1000, embed_dim=64, num_heads=4, dim_feedforward=128, num_layers=2, num_classes=3
    )
    x = torch.randint(1, 1000, (4, 16))
    lengths = torch.full((4,), 16)
    graph = trace_model(model, x, lengths, depth=1)

    assert "embedding" in graph.nodes
    assert "pos_encoder" in graph.nodes
    assert "transformer_encoder" in graph.nodes
    assert "classifier" in graph.nodes
    assert ("embedding", "pos_encoder") in graph.edges
    assert ("pos_encoder", "transformer_encoder") in graph.edges
    assert ("transformer_encoder", "dropout") in graph.edges
    assert ("dropout", "classifier") in graph.edges


def test_nested_depth_parameter_count_no_double_counting():
    model = HirotaBiNN(vocab_size=5000, embed_dim=128, hidden_dim=128, num_classes=3)
    x = torch.randint(1, 5000, (8, 24))
    lengths = torch.full((8,), 24)

    expected_total = sum(p.numel() for p in model.parameters())
    graph_d1 = trace_model(model, x, lengths, depth=1)
    graph_d2 = trace_model(model, x, lengths, depth=2)

    assert graph_d1.total_parameters == expected_total
    assert graph_d2.total_parameters == expected_total

def test_mermaid_export_sanitizes_nested_ids():
    model = HirotaBiNN(vocab_size=5000, embed_dim=128, hidden_dim=128, num_classes=3)
    x = torch.randint(1, 5000, (8, 24))
    lengths = torch.full((8,), 24)

    graph_d2 = trace_model(model, x, lengths, depth=2)
    mermaid = graph_d2.to_mermaid()

    # In Mermaid, unquoted node IDs must not have '.'
    for line in mermaid.splitlines():
        line = line.strip()
        if "-->" in line:
            src, dst = [part.strip() for part in line.split("-->")]
            assert "." not in src, f"Mermaid edge source contains dot: {src}"
            assert "." not in dst, f"Mermaid edge destination contains dot: {dst}"
        elif line.startswith("flowchart"):
            continue
        elif "[" in line and "]" in line:
            node_id_part = line.split("[")[0].strip()
            assert "." not in node_id_part, f"Mermaid node ID contains dot: {node_id_part}"

def test_tracer_context_manager_protocol():
    from src.models.architecture_tracer import ArchitectureTracer
    model = HirotaBiNN(vocab_size=1000, embed_dim=64, hidden_dim=64, num_classes=3)
    x = torch.randint(1, 1000, (4, 16))
    lengths = torch.full((4,), 16)

    orig_call = nn.Module.__call__
    with ArchitectureTracer(depth=1) as tracer:
        assert nn.Module.__call__ != orig_call
        graph = tracer.trace(model, x, lengths)
        assert len(graph.nodes) > 0
    assert nn.Module.__call__ == orig_call

def test_multi_branch_fusion_edges():
    class TwoBranchFusionToy(nn.Module):
        def __init__(self):
            super().__init__()
            self.branch_a = nn.Linear(10, 20)
            self.branch_b = nn.Linear(10, 20)
            self.fusion = nn.Linear(40, 5)

        def forward(self, x):
            a = self.branch_a(x)
            b = self.branch_b(x)
            return self.fusion(torch.cat([a, b], dim=-1))

    toy = TwoBranchFusionToy()
    dummy = torch.randn(4, 10)
    graph = trace_model(toy, dummy, depth=1)

    assert "branch_a" in graph.nodes
    assert "branch_b" in graph.nodes
    assert "fusion" in graph.nodes
    assert ("branch_a", "fusion") in graph.edges
    assert ("branch_b", "fusion") in graph.edges

def test_packed_sequence_shape_clean():
    model = LSTMClassifier(vocab_size=1000, embed_dim=64, hidden_dim=64, num_classes=3)
    x = torch.randint(1, 1000, (4, 16))
    lengths = torch.full((4,), 16)
    graph = trace_model(model, x, lengths, depth=1)

    # The LSTM node should only show tensor data shapes, not aux (batch_sizes, sorted_indices, etc.)
    lstm_node = graph.nodes["lstm"]
    # All input shapes must be at least 2D tensors (e.g. [64, 64]) without 1D batch size arrays
    assert all(len(s) >= 2 for s in lstm_node.input_shapes), f"Unexpected 1D aux shapes in {lstm_node.input_shapes}"
