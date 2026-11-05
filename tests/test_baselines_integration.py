import torch
import torch.nn as nn
import pytest
from src.data.dataset import collate_batch
from src.models import (
    HirotaBiNN,
    SimpleRNNClassifier,
    LSTMClassifier,
    TransformerClassifier,
)

def test_models_export():
    assert HirotaBiNN is not None
    assert SimpleRNNClassifier is not None
    assert LSTMClassifier is not None
    assert TransformerClassifier is not None

def test_all_models_on_synthetic_dataloader_batch():
    vocab_size = 100
    batch_raw = [
        {"input_ids": [10, 24, 33, 4], "label": 0},
        {"input_ids": [5, 12], "label": 1},
        {"input_ids": [8, 19, 21, 55, 62, 70], "label": 2},
    ]
    batch = collate_batch(batch_raw, pad_idx=0)
    input_ids = batch["input_ids"]
    lengths = batch["lengths"]

    models = [
        HirotaBiNN(vocab_size=vocab_size, embed_dim=32, hidden_dim=32, num_classes=3),
        SimpleRNNClassifier(vocab_size=vocab_size, embed_dim=32, hidden_dim=32, num_classes=3),
        LSTMClassifier(vocab_size=vocab_size, embed_dim=32, hidden_dim=32, num_classes=3),
        TransformerClassifier(vocab_size=vocab_size, embed_dim=32, num_heads=4, dim_feedforward=64, num_classes=3),
    ]

    for model in models:
        logits = model(input_ids, lengths)
        assert logits.shape == (3, 3)
        assert not torch.isnan(logits).any()

def test_transformer_has_final_layernorm():
    model = TransformerClassifier(vocab_size=50, embed_dim=32, num_heads=4, dim_feedforward=64, num_classes=3)
    assert model.transformer_encoder.norm is not None
    assert isinstance(model.transformer_encoder.norm, nn.LayerNorm)

def test_models_boundary_sequence_lengths():
    vocab_size = 50
    pad_idx = 0
    # Batch containing:
    # Row 0: single token followed by padding
    # Row 1: single token unpadded
    # Row 2: all padding tokens (length 0)
    input_ids = torch.tensor([
        [15, pad_idx, pad_idx, pad_idx],
        [22, pad_idx, pad_idx, pad_idx],
        [pad_idx, pad_idx, pad_idx, pad_idx],
    ], dtype=torch.long)
    lengths = torch.tensor([1, 1, 0], dtype=torch.long)

    models = [
        SimpleRNNClassifier(vocab_size=vocab_size, embed_dim=32, hidden_dim=32, num_classes=3, pad_idx=pad_idx),
        LSTMClassifier(vocab_size=vocab_size, embed_dim=32, hidden_dim=32, num_classes=3, pad_idx=pad_idx),
        TransformerClassifier(vocab_size=vocab_size, embed_dim=32, num_heads=4, dim_feedforward=64, num_classes=3, pad_idx=pad_idx),
    ]

    for model in models:
        logits = model(input_ids, lengths)
        assert logits.shape == (3, 3)
        assert not torch.isnan(logits).any(), f"NaN detected in {model.__class__.__name__}"
