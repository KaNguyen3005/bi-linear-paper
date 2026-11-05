# Baseline Neural Architectures (SimpleRNN, LSTM, Multi-Head Transformer) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement three standard neural sequence baseline models (`SimpleRNNClassifier`, `LSTMClassifier`, `TransformerClassifier`) adhering to the `HirotaBiNN` forward contract for comparative benchmarking on the UIT-VSFC student feedback dataset.

**Architecture:** Each model is built as an independent, modular PyTorch module in `src/models/` supporting token embedding, sequence encoding (bidirectional recurrence with `pack_padded_sequence` or Pre-LN Transformer encoder with `src_key_padding_mask`), length-aware masked mean pooling, and a linear classification head.

**Tech Stack:** Python 3.12, PyTorch 2.2+, pytest 8.0+.

**Spec:** [`docs/superpowers/specs/2026-11-05-baseline-models-design.md`](file:///e:/2027/NCKH/Bi-Linear%20Paper/docs/superpowers/specs/2026-11-05-baseline-models-design.md)

## Global Constraints

- Must accept `input_ids: torch.Tensor` $[B, L]$ (dtype `torch.long`) and optional `lengths: Optional[torch.Tensor]` $[B]$ (dtype `torch.long`).
- Must return `logits: torch.Tensor` of shape $[B, \text{num\_classes}]$ ($[B, 3]$ for UIT-VSFC).
- Default hyperparameter values must align with `HirotaBiNN`: `embed_dim=128`, `hidden_dim=128`, `num_classes=3`, `dropout=0.3`, `pad_idx=0`.
- All tensor operations must be device-agnostic (transfer internal tensors to `input_ids.device`).
- No trailing padding tokens should corrupt the pooled representations when `lengths` are supplied.

## Review Focus

1. **All-padding sequence or single-token sequence:** Ensure `denom.clamp(min=1)` prevents division-by-zero errors in masked mean pooling.
2. **Device mismatch:** Ensure `lengths` and internal positional tensors are placed on the exact device as `input_ids`.
3. **Lengths on CPU for packing:** PyTorch `pack_padded_sequence` requires `lengths` on CPU with `torch.int64`. Ensure conversion handles both CPU and CUDA executions safely.
4. **Padding mask type in Transformer:** PyTorch `nn.TransformerEncoderLayer` expects `src_key_padding_mask` of type `torch.bool` where `True` indicates values to be ignored.
5. **Gradient flow:** Verify all trainable layers receive non-zero gradients upon `loss.backward()`, ensuring no detached tensors in pooling or attention.

---

### Task 1: SimpleRNN Classifier Baseline (`SimpleRNNClassifier`)

**Files:**
- Create: `src/models/simple_rnn.py`
- Test: `tests/test_simple_rnn.py`

**Interfaces:**
- Consumes: None (independent PyTorch module)
- Produces: `SimpleRNNClassifier(vocab_size: int, embed_dim: int = 128, hidden_dim: int = 128, num_classes: int = 3, num_layers: int = 1, dropout: float = 0.3, pad_idx: int = 0)`

- [ ] **Step 1: Write the failing test**

Create `tests/test_simple_rnn.py`:
```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_simple_rnn.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.models.simple_rnn'`

- [ ] **Step 3: Write minimal implementation**

Create `src/models/simple_rnn.py`:
```python
import torch
import torch.nn as nn
from typing import Optional

class SimpleRNNClassifier(nn.Module):
    """
    Bidirectional Elman Simple RNN sequence classifier for sentiment analysis.
    Pipeline:
      Embedding -> BiRNN (pack_padded) -> Masked Mean-Pooling -> Dropout -> Linear Classifier
    """
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 128,
        hidden_dim: int = 128,
        num_classes: int = 3,
        num_layers: int = 1,
        dropout: float = 0.3,
        pad_idx: int = 0
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.embedding_dropout = nn.Dropout(dropout)

        self.rnn = nn.RNN(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            nonlinearity="tanh",
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0
        )

        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, input_ids: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        input_ids: [B, L]
        lengths: [B] optional actual sequence lengths
        returns: logits [B, num_classes]
        """
        embedded = self.embedding_dropout(self.embedding(input_ids))

        if lengths is not None:
            lengths_cpu = lengths.to(torch.device("cpu"), dtype=torch.int64)
            packed_embedded = nn.utils.rnn.pack_padded_sequence(
                embedded, lengths_cpu, batch_first=True, enforce_sorted=False
            )
            packed_out, _ = self.rnn(packed_embedded)
            rnn_out, _ = nn.utils.rnn.pad_packed_sequence(
                packed_out, batch_first=True, total_length=input_ids.size(1)
            )

            lengths_dev = lengths.to(input_ids.device)
            seq_len = input_ids.size(1)
            mask = torch.arange(seq_len, device=input_ids.device).unsqueeze(0) < lengths_dev.unsqueeze(1)
            mask_float = mask.unsqueeze(-1).float()  # [B, L, 1]
            denom = lengths_dev.unsqueeze(1).clamp(min=1).float()
            pooled = (rnn_out * mask_float).sum(dim=1) / denom
        else:
            rnn_out, _ = self.rnn(embedded)
            pooled = rnn_out.mean(dim=1)

        dropped = self.dropout(pooled)
        return self.classifier(dropped)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_simple_rnn.py -v`
Expected: PASS with 4 passed.

- [ ] **Step 5: Commit**

```bash
git add src/models/simple_rnn.py tests/test_simple_rnn.py
git commit -m "feat(models): implement SimpleRNNClassifier baseline with unit tests"
```

---

### Task 2: LSTM Classifier Baseline (`LSTMClassifier`)

**Files:**
- Create: `src/models/lstm.py`
- Test: `tests/test_lstm.py`

**Interfaces:**
- Consumes: None (independent PyTorch module)
- Produces: `LSTMClassifier(vocab_size: int, embed_dim: int = 128, hidden_dim: int = 128, num_classes: int = 3, num_layers: int = 1, dropout: float = 0.3, pad_idx: int = 0)`

- [ ] **Step 1: Write the failing test**

Create `tests/test_lstm.py`:
```python
import torch
import pytest
from src.models.lstm import LSTMClassifier

def test_lstm_forward_shape():
    vocab_size = 50
    model = LSTMClassifier(vocab_size=vocab_size, embed_dim=32, hidden_dim=32, num_classes=3)
    input_ids = torch.randint(1, vocab_size, (4, 16))
    lengths = torch.tensor([16, 12, 8, 4])
    
    logits = model(input_ids, lengths)
    assert logits.shape == (4, 3)

def test_lstm_forward_no_lengths():
    vocab_size = 50
    model = LSTMClassifier(vocab_size=vocab_size, embed_dim=32, hidden_dim=32, num_classes=3)
    input_ids = torch.randint(1, vocab_size, (2, 10))
    logits = model(input_ids)
    assert logits.shape == (2, 3)

def test_lstm_padding_invariance():
    vocab_size = 50
    pad_idx = 0
    model = LSTMClassifier(vocab_size=vocab_size, embed_dim=32, hidden_dim=32, num_classes=3, dropout=0.0, pad_idx=pad_idx)
    model.eval()
    
    seq_a = torch.tensor([[4, 7, 11, pad_idx, pad_idx]])
    len_a = torch.tensor([3])
    
    seq_b = torch.tensor([[4, 7, 11, pad_idx, pad_idx, pad_idx, pad_idx]])
    len_b = torch.tensor([3])
    
    with torch.no_grad():
        out_a = model(seq_a, len_a)
        out_b = model(seq_b, len_b)
    
    assert torch.allclose(out_a, out_b, atol=1e-5)

def test_lstm_backward_gradients():
    vocab_size = 50
    model = LSTMClassifier(vocab_size=vocab_size, embed_dim=32, hidden_dim=32, num_classes=3)
    input_ids = torch.randint(1, vocab_size, (2, 8))
    lengths = torch.tensor([8, 6])
    
    logits = model(input_ids, lengths)
    loss = logits.sum()
    loss.backward()
    
    for name, param in model.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"Gradient missing for {name}"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_lstm.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.models.lstm'`

- [ ] **Step 3: Write minimal implementation**

Create `src/models/lstm.py`:
```python
import torch
import torch.nn as nn
from typing import Optional

class LSTMClassifier(nn.Module):
    """
    Bidirectional LSTM sequence classifier for sentiment analysis.
    Pipeline:
      Embedding -> BiLSTM (pack_padded) -> Masked Mean-Pooling -> Dropout -> Linear Classifier
    """
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 128,
        hidden_dim: int = 128,
        num_classes: int = 3,
        num_layers: int = 1,
        dropout: float = 0.3,
        pad_idx: int = 0
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.embedding_dropout = nn.Dropout(dropout)

        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0
        )

        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, input_ids: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        input_ids: [B, L]
        lengths: [B] optional actual sequence lengths
        returns: logits [B, num_classes]
        """
        embedded = self.embedding_dropout(self.embedding(input_ids))

        if lengths is not None:
            lengths_cpu = lengths.to(torch.device("cpu"), dtype=torch.int64)
            packed_embedded = nn.utils.rnn.pack_padded_sequence(
                embedded, lengths_cpu, batch_first=True, enforce_sorted=False
            )
            packed_out, _ = self.lstm(packed_embedded)
            lstm_out, _ = nn.utils.rnn.pad_packed_sequence(
                packed_out, batch_first=True, total_length=input_ids.size(1)
            )

            lengths_dev = lengths.to(input_ids.device)
            seq_len = input_ids.size(1)
            mask = torch.arange(seq_len, device=input_ids.device).unsqueeze(0) < lengths_dev.unsqueeze(1)
            mask_float = mask.unsqueeze(-1).float()  # [B, L, 1]
            denom = lengths_dev.unsqueeze(1).clamp(min=1).float()
            pooled = (lstm_out * mask_float).sum(dim=1) / denom
        else:
            lstm_out, _ = self.lstm(embedded)
            pooled = lstm_out.mean(dim=1)

        dropped = self.dropout(pooled)
        return self.classifier(dropped)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_lstm.py -v`
Expected: PASS with 4 passed.

- [ ] **Step 5: Commit**

```bash
git add src/models/lstm.py tests/test_lstm.py
git commit -m "feat(models): implement LSTMClassifier baseline with unit tests"
```

---

### Task 3: Multi-Head Transformer Classifier Baseline (`TransformerClassifier`)

**Files:**
- Create: `src/models/transformer.py`
- Test: `tests/test_transformer.py`

**Interfaces:**
- Consumes: None (independent PyTorch module)
- Produces: `SinusoidalPositionalEncoding(d_model: int, max_len: int = 512, dropout: float = 0.1)`, `TransformerClassifier(vocab_size: int, embed_dim: int = 128, num_heads: int = 4, dim_feedforward: int = 512, num_layers: int = 2, num_classes: int = 3, dropout: float = 0.3, pad_idx: int = 0)`

- [ ] **Step 1: Write the failing test**

Create `tests/test_transformer.py`:
```python
import torch
import pytest
from src.models.transformer import TransformerClassifier, SinusoidalPositionalEncoding

def test_positional_encoding_shape():
    pe = SinusoidalPositionalEncoding(d_model=32, max_len=100, dropout=0.0)
    x = torch.zeros(2, 20, 32)
    out = pe(x)
    assert out.shape == (2, 20, 32)

def test_transformer_forward_shape():
    vocab_size = 50
    model = TransformerClassifier(vocab_size=vocab_size, embed_dim=32, num_heads=4, dim_feedforward=64, num_layers=2, num_classes=3)
    input_ids = torch.randint(1, vocab_size, (4, 16))
    lengths = torch.tensor([16, 12, 8, 4])
    
    logits = model(input_ids, lengths)
    assert logits.shape == (4, 3)

def test_transformer_forward_no_lengths():
    vocab_size = 50
    model = TransformerClassifier(vocab_size=vocab_size, embed_dim=32, num_heads=4, dim_feedforward=64, num_layers=1, num_classes=3)
    input_ids = torch.randint(1, vocab_size, (2, 10))
    logits = model(input_ids)
    assert logits.shape == (2, 3)

def test_transformer_padding_invariance():
    vocab_size = 50
    pad_idx = 0
    model = TransformerClassifier(
        vocab_size=vocab_size,
        embed_dim=32,
        num_heads=4,
        dim_feedforward=64,
        num_layers=1,
        num_classes=3,
        dropout=0.0,
        pad_idx=pad_idx
    )
    model.eval()
    
    seq_a = torch.tensor([[3, 9, 14, pad_idx, pad_idx]])
    len_a = torch.tensor([3])
    
    seq_b = torch.tensor([[3, 9, 14, pad_idx, pad_idx, pad_idx, pad_idx]])
    len_b = torch.tensor([3])
    
    with torch.no_grad():
        out_a = model(seq_a, len_a)
        out_b = model(seq_b, len_b)
    
    assert torch.allclose(out_a, out_b, atol=1e-5)

def test_transformer_backward_gradients():
    vocab_size = 50
    model = TransformerClassifier(vocab_size=vocab_size, embed_dim=32, num_heads=4, dim_feedforward=64, num_layers=1, num_classes=3)
    input_ids = torch.randint(1, vocab_size, (2, 8))
    lengths = torch.tensor([8, 6])
    
    logits = model(input_ids, lengths)
    loss = logits.sum()
    loss.backward()
    
    for name, param in model.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"Gradient missing for {name}"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_transformer.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.models.transformer'`

- [ ] **Step 3: Write minimal implementation**

Create `src/models/transformer.py`:
```python
import math
import torch
import torch.nn as nn
from typing import Optional

class SinusoidalPositionalEncoding(nn.Module):
    """
    Standard sinusoidal positional encoding:
      PE(pos, 2i) = sin(pos / 10000^(2i/d_model))
      PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
    """
    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # Shape [1, max_len, d_model]
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, L, D]
        returns: [B, L, D]
        """
        seq_len = x.size(1)
        x = x + self.pe[:, :seq_len, :]
        return self.dropout(x)

class TransformerClassifier(nn.Module):
    """
    Multi-Head Transformer sequence classifier for sentiment analysis.
    Pipeline:
      Embedding -> Scale by sqrt(D) -> Sinusoidal PE -> TransformerEncoder (Pre-LN)
      -> Masked Mean-Pooling -> Dropout -> Linear Classifier
    """
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 128,
        num_heads: int = 4,
        dim_feedforward: int = 512,
        num_layers: int = 2,
        num_classes: int = 3,
        dropout: float = 0.3,
        pad_idx: int = 0
    ):
        super().__init__()
        assert embed_dim % num_heads == 0, f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})"

        self.pad_idx = pad_idx
        self.embed_dim = embed_dim
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.pos_encoder = SinusoidalPositionalEncoding(d_model=embed_dim, dropout=dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(embed_dim, num_classes)

    def forward(self, input_ids: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        input_ids: [B, L]
        lengths: [B] optional actual sequence lengths
        returns: logits [B, num_classes]
        """
        # Create key padding mask: True where input_ids == pad_idx
        src_key_padding_mask = (input_ids == self.pad_idx)

        # Scale embeddings by sqrt(embed_dim) and add positional encodings
        embedded = self.embedding(input_ids) * math.sqrt(self.embed_dim)
        encoded = self.pos_encoder(embedded)

        # Transformer encoder pass
        out = self.transformer_encoder(encoded, src_key_padding_mask=src_key_padding_mask)

        # Length-aware masked mean pooling
        if lengths is not None:
            lengths_dev = lengths.to(input_ids.device)
            seq_len = input_ids.size(1)
            mask = torch.arange(seq_len, device=input_ids.device).unsqueeze(0) < lengths_dev.unsqueeze(1)
            mask_float = mask.unsqueeze(-1).float()  # [B, L, 1]
            denom = lengths_dev.unsqueeze(1).clamp(min=1).float()
            pooled = (out * mask_float).sum(dim=1) / denom
        else:
            # Fallback using pad_mask
            valid_mask = (~src_key_padding_mask).unsqueeze(-1).float()
            denom = valid_mask.sum(dim=1).clamp(min=1)
            pooled = (out * valid_mask).sum(dim=1) / denom

        dropped = self.dropout(pooled)
        return self.classifier(dropped)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_transformer.py -v`
Expected: PASS with 5 passed.

- [ ] **Step 5: Commit**

```bash
git add src/models/transformer.py tests/test_transformer.py
git commit -m "feat(models): implement TransformerClassifier baseline with unit tests"
```

---

### Task 4: Export Models and End-to-End DataLoader Integration

**Files:**
- Modify: `src/models/__init__.py`
- Create: `tests/test_baselines_integration.py`

**Interfaces:**
- Consumes: `HirotaBiNN`, `SimpleRNNClassifier`, `LSTMClassifier`, `TransformerClassifier`
- Produces: Exported package models and verified compatibility with `collate_batch` from `src.data.dataset`

- [ ] **Step 1: Write the failing test**

Create `tests/test_baselines_integration.py`:
```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_baselines_integration.py -v`
Expected: FAIL with `ImportError: cannot import name 'SimpleRNNClassifier' from 'src.models'`

- [ ] **Step 3: Update `src/models/__init__.py`**

Modify `src/models/__init__.py`:
```python
from src.models.hirota_layer import HirotaBilinearFusion
from src.models.hirota_binn import HirotaBiNN
from src.models.simple_rnn import SimpleRNNClassifier
from src.models.lstm import LSTMClassifier
from src.models.transformer import TransformerClassifier, SinusoidalPositionalEncoding

__all__ = [
    "HirotaBilinearFusion",
    "HirotaBiNN",
    "SimpleRNNClassifier",
    "LSTMClassifier",
    "TransformerClassifier",
    "SinusoidalPositionalEncoding",
]
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_baselines_integration.py -v`
Expected: PASS with 2 passed.

- [ ] **Step 5: Commit**

```bash
git add src/models/__init__.py tests/test_baselines_integration.py
git commit -m "feat(models): export baselines and add end-to-end integration tests"
```

---

### Task 5: Update Model Parameter Inspector (`src/models/inspect_model.py`)

**Files:**
- Modify: `src/models/inspect_model.py`

**Interfaces:**
- Consumes: All exported models from `src.models`
- Produces: CLI script displaying side-by-side comparative parameter table for the research paper.

- [ ] **Step 1: Check existing `inspect_model.py`**

Run: `python -m src.models.inspect_model`
Verify current baseline output.

- [ ] **Step 2: Update `src/models/inspect_model.py` to compare all architectures**

Replace contents of `src/models/inspect_model.py`:
```python
# src/models/inspect_model.py
import torch
from src.models import HirotaBiNN, SimpleRNNClassifier, LSTMClassifier, TransformerClassifier

def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def inspect_all_models():
    vocab_size = 5000
    embed_dim = 128
    hidden_dim = 128
    num_classes = 3

    models = {
        "SimpleRNN": SimpleRNNClassifier(vocab_size=vocab_size, embed_dim=embed_dim, hidden_dim=hidden_dim, num_classes=num_classes),
        "LSTM": LSTMClassifier(vocab_size=vocab_size, embed_dim=embed_dim, hidden_dim=hidden_dim, num_classes=num_classes),
        "Transformer (2L-4H)": TransformerClassifier(vocab_size=vocab_size, embed_dim=embed_dim, num_heads=4, dim_feedforward=512, num_layers=2, num_classes=num_classes),
        "Hirota-BiNN (Ours)": HirotaBiNN(vocab_size=vocab_size, embed_dim=embed_dim, hidden_dim=hidden_dim, num_classes=num_classes)
    }

    dummy_input = torch.randint(1, vocab_size, (2, 32))
    dummy_lengths = torch.tensor([32, 20])

    print("=" * 80)
    print(f"{'Model Architecture':<25} | {'Params':<12} | {'Input Shape':<15} | {'Logits Shape':<12}")
    print("-" * 80)

    for name, model in models.items():
        params = count_parameters(model)
        out = model(dummy_input, dummy_lengths)
        print(f"{name:<25} | {params:<12,d} | {str(list(dummy_input.shape)):<15} | {str(list(out.shape)):<12}")

    print("=" * 80)

if __name__ == "__main__":
    inspect_all_models()
```

- [ ] **Step 3: Run script to verify formatted table output**

Run: `python -m src.models.inspect_model`
Expected: Output table cleanly listing parameter counts and output shapes for all 4 models without exceptions.

- [ ] **Step 4: Run full test suite**

Run: `pytest tests/ -v`
Expected: All tests pass.

- [ ] **Step 5: Commit**

```bash
git add src/models/inspect_model.py
git commit -m "feat(models): update inspect_model to report comparative metrics for all baselines"
```
