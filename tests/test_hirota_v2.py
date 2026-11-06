# tests/test_hirota_v2.py
import pytest
import torch
from src.models.hirota_binn_v2 import HirotaBiNNv2

def test_hirota_v2_forward_shape():
    vocab_size = 100
    model = HirotaBiNNv2(vocab_size=vocab_size, embed_dim=32, hidden_dim=32, num_classes=3)
    batch_size = 4
    seq_len = 16
    input_ids = torch.randint(0, vocab_size, (batch_size, seq_len))
    lengths = torch.tensor([16, 12, 8, 4])

    logits = model(input_ids, lengths=lengths)
    assert logits.shape == (batch_size, 3)

def test_hirota_v2_forward_no_lengths():
    vocab_size = 100
    model = HirotaBiNNv2(vocab_size=vocab_size, embed_dim=32, hidden_dim=32, num_classes=3)
    input_ids = torch.randint(0, vocab_size, (2, 10))

    logits = model(input_ids, lengths=None)
    assert logits.shape == (2, 3)

def test_hirota_v2_backward_gradients():
    vocab_size = 100
    model = HirotaBiNNv2(vocab_size=vocab_size, embed_dim=32, hidden_dim=32, num_classes=3)
    input_ids = torch.randint(0, vocab_size, (2, 12))
    lengths = torch.tensor([12, 7])

    logits = model(input_ids, lengths=lengths)
    loss = logits.sum()
    loss.backward()

    # Check that attention_proj and hirota_fusion receive gradients
    assert model.attention_proj.weight.grad is not None
    assert model.attention_proj.weight.grad.abs().sum() > 0
    assert model.hirota_fusion.w1.weight.grad is not None
    assert model.hirota_fusion.w1.weight.grad.abs().sum() > 0
    assert model.classifier.weight.grad is not None
    assert model.classifier.weight.grad.abs().sum() > 0

def test_hirota_v2_padding_invariance():
    torch.manual_seed(42)
    vocab_size = 100
    model = HirotaBiNNv2(vocab_size=vocab_size, embed_dim=32, hidden_dim=32, num_classes=3, dropout=0.0)
    model.eval()

    # Sequence of length 5
    tokens = [10, 25, 30, 45, 12]
    ids_unpadded = torch.tensor([tokens], dtype=torch.long)
    len_unpadded = torch.tensor([5], dtype=torch.long)

    # Sequence with 3 padding tokens added
    ids_padded = torch.tensor([tokens + [0, 0, 0]], dtype=torch.long)
    len_padded = torch.tensor([5], dtype=torch.long)

    with torch.no_grad():
        out_unpadded = model(ids_unpadded, lengths=len_unpadded)
        out_padded = model(ids_padded, lengths=len_padded)

    torch.testing.assert_close(out_unpadded, out_padded, rtol=1e-4, atol=1e-4)

def test_hirota_v2_parameter_count():
    vocab_size = 1536
    model = HirotaBiNNv2(vocab_size=vocab_size, embed_dim=128, hidden_dim=128, num_classes=3)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    # 592,643 (base) + 128 (attention query) = 592,771
    assert total_params == 592771
