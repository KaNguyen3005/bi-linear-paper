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
