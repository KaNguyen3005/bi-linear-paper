import torch
import pytest
from src.models.simple_rnn import SimpleRNNClassifier

def test_simple_rnn_forward_shape():
    vocab_size = 50
    model = SimpleRNNClassifier(vocab_size=vocab_size, embed_dim=32, hidden_dim=32, num_classes=3)
    input_ids = torch.randint(1, vocab_size, (4, 16))
    lengths = torch.tensor([16, 12, 8, 4])
    
    logits = model(input_ids, lengths)
    assert logits.shape == (4, 3)

def test_simple_rnn_forward_no_lengths():
    vocab_size = 50
    model = SimpleRNNClassifier(vocab_size=vocab_size, embed_dim=32, hidden_dim=32, num_classes=3)
    input_ids = torch.randint(1, vocab_size, (2, 10))
    logits = model(input_ids)
    assert logits.shape == (2, 3)

def test_simple_rnn_padding_invariance():
    vocab_size = 50
    pad_idx = 0
    model = SimpleRNNClassifier(vocab_size=vocab_size, embed_dim=32, hidden_dim=32, num_classes=3, dropout=0.0, pad_idx=pad_idx)
    model.eval()
    
    # Sequence A: 3 valid tokens
    seq_a = torch.tensor([[5, 8, 12, pad_idx, pad_idx]])
    len_a = torch.tensor([3])
    
    # Same tokens but padded further
    seq_b = torch.tensor([[5, 8, 12, pad_idx, pad_idx, pad_idx, pad_idx]])
    len_b = torch.tensor([3])
    
    with torch.no_grad():
        out_a = model(seq_a, len_a)
        out_b = model(seq_b, len_b)
    
    assert torch.allclose(out_a, out_b, atol=1e-5)

def test_simple_rnn_backward_gradients():
    vocab_size = 50
    model = SimpleRNNClassifier(vocab_size=vocab_size, embed_dim=32, hidden_dim=32, num_classes=3)
    input_ids = torch.randint(1, vocab_size, (2, 8))
    lengths = torch.tensor([8, 6])
    
    logits = model(input_ids, lengths)
    loss = logits.sum()
    loss.backward()
    
    for name, param in model.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"Gradient missing for {name}"
