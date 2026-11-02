# tests/test_hirota_binn.py
import pytest
import torch
import torch.nn as nn
from src.models.hirota_binn import HirotaBiNN
from src.data.vocab import Vocabulary
from src.data.dataset import create_dataloader

def test_hirota_binn_fast_forward_and_backward():
    """Fast smoke test checking forward pass, loss calculation, and backward pass."""
    vocab_size = 50
    batch_size = 4
    seq_len = 12
    model = HirotaBiNN(
        vocab_size=vocab_size,
        embed_dim=16,
        hidden_dim=16,
        num_classes=3,
        dropout=0.1,
        pad_idx=0
    )

    input_ids = torch.randint(0, vocab_size, (batch_size, seq_len), dtype=torch.long)
    lengths = torch.tensor([12, 10, 8, 5], dtype=torch.long)
    labels = torch.randint(0, 3, (batch_size,), dtype=torch.long)

    logits = model(input_ids, lengths)
    assert logits.shape == (batch_size, 3)

    # Verify single loss computation & backward pass
    criterion = nn.CrossEntropyLoss()
    loss = criterion(logits, labels)
    loss.backward()
    assert loss.item() > 0
    assert model.embedding.weight.grad is not None
    assert model.classifier.weight.grad is not None

def test_hirota_binn_without_lengths_branch():
    """Verify that forward pass succeeds when lengths is None (mean pooling path)."""
    vocab_size = 30
    model = HirotaBiNN(vocab_size=vocab_size, embed_dim=16, hidden_dim=16, num_classes=3)
    input_ids = torch.randint(0, vocab_size, (2, 8), dtype=torch.long)

    logits = model(input_ids, lengths=None)
    assert logits.shape == (2, 3)

def test_hirota_binn_eval_mode_deterministic():
    """Verify evaluation mode disables dropout and produces identical outputs for identical inputs."""
    model = HirotaBiNN(vocab_size=40, embed_dim=16, hidden_dim=16, num_classes=3, dropout=0.5)
    model.eval()

    input_ids = torch.randint(0, 40, (3, 6), dtype=torch.long)
    lengths = torch.tensor([6, 5, 4], dtype=torch.long)

    with torch.no_grad():
        out1 = model(input_ids, lengths)
        out2 = model(input_ids, lengths)

    assert torch.allclose(out1, out2, atol=1e-6)

def test_hirota_binn_with_real_batch():
    """Verify compatibility with dataset create_dataloader on a minimal 2-sample batch."""
    vocab = Vocabulary({Vocabulary.PAD_TOKEN: 0, Vocabulary.UNK_TOKEN: 1, "thầy": 2, "tốt": 3})
    records = [
        {"text": "thầy tốt", "sentiment": 2},
        {"text": "tốt", "sentiment": 1}
    ]
    loader = create_dataloader(records, vocab, batch_size=2, shuffle=False)
    batch = next(iter(loader))

    model = HirotaBiNN(vocab_size=len(vocab), embed_dim=16, hidden_dim=16, num_classes=3)
    logits = model(batch["input_ids"], batch["lengths"])
    assert logits.shape == (2, 3)
