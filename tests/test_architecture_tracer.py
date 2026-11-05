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
