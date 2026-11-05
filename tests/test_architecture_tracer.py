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
