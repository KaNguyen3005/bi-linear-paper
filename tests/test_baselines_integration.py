import torch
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
