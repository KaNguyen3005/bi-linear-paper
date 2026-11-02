# tests/test_hirota_layer.py
import pytest
import torch
from src.models.hirota_layer import HirotaBilinearFusion

def test_hirota_layer_shape_and_forward():
    batch_size = 8
    hidden_dim = 32
    out_dim = 64
    layer = HirotaBilinearFusion(hidden_dim=hidden_dim, out_dim=out_dim, dropout=0.1)

    f = torch.randn(batch_size, hidden_dim, requires_grad=True)
    g = torch.randn(batch_size, hidden_dim, requires_grad=True)

    output = layer(f, g)
    assert output.shape == (batch_size, out_dim)

    # Verify gradient backpropagation to inputs
    loss = output.sum()
    loss.backward()
    assert f.grad is not None and not torch.isnan(f.grad).any()
    assert g.grad is not None and not torch.isnan(g.grad).any()

    # Verify gradient backpropagation to all internal weight parameters
    for name, param in layer.named_parameters():
        assert param.grad is not None, f"Parameter {name} has no gradient"
        assert not torch.isnan(param.grad).any(), f"Parameter {name} has NaN gradient"

def test_hirota_layer_single_sample():
    layer = HirotaBilinearFusion(hidden_dim=32)
    f = torch.randn(1, 32)
    g = torch.randn(1, 32)
    out = layer(f, g)
    assert out.shape == (1, 32)
