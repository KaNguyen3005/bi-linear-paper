# Architecture Specification: Baseline Neural Architectures (SimpleRNN, LSTM, Multi-Head Transformer)

**Topic:** Comparative Baseline Architectures for Vietnamese Student Feedback Sentiment Analysis  
**Date:** 2026-11-05  
**Status:** Approved (Approach 1: Modular Independent Baseline Classes)  

---

## 1. Context & Motivation

To validate the empirical effectiveness of the proposed **Hirota Bilinear Neural Network (Hirota-BiNN)** in the research paper, standard neural sequence classification baselines must be established under identical experimental conditions and dataset splits (UIT-VSFC: negative=0, neutral=1, positive=2).

The baseline suite comprises three foundational paradigms:
1. **SimpleRNN (`SimpleRNNClassifier`):** Standard first-order recurrent neural network (Elman RNN).
2. **LSTM (`LSTMClassifier`):** Gated recurrent neural network with cell state and gating mechanisms.
3. **Multi-Head Transformer (`TransformerClassifier`):** Non-recurrent multi-head self-attention encoder with sinusoidal positional encodings.

All baselines strictly adhere to the unified model contract defined by `HirotaBiNN`:
- **Input:** `input_ids: torch.Tensor` of shape $[B, L]$ (integer token IDs) and optional `lengths: Optional[torch.Tensor]` of shape $[B]$ (sequence lengths).
- **Output:** Logits `torch.Tensor` of shape $[B, \text{num\_classes}]$ ($[B, 3]$).

---

## 2. Mathematical Formalism & Architectural Details

### 2.1 SimpleRNN (`SimpleRNNClassifier`)

Given input token sequence $\mathbf{x} = (x_1, x_2, \dots, x_L)$, each token is mapped to an embedding vector $\mathbf{e}_t \in \mathbb{R}^D$:
$$\mathbf{E} = \text{Dropout}(\text{Embedding}(\mathbf{x}))$$

A bidirectional Elman RNN processes the embedded sequence:
$$\overrightarrow{\mathbf{h}}_t = \tanh(\mathbf{W}_{ih} \mathbf{e}_t + \mathbf{b}_{ih} + \mathbf{W}_{hh} \overrightarrow{\mathbf{h}}_{t-1} + \mathbf{b}_{hh})$$
$$\overleftarrow{\mathbf{h}}_t = \tanh(\mathbf{W}'_{ih} \mathbf{e}_t + \mathbf{b}'_{ih} + \mathbf{W}'_{hh} \overleftarrow{\mathbf{h}}_{t+1} + \mathbf{b}'_{hh})$$
$$\mathbf{h}_t = [\overrightarrow{\mathbf{h}}_t \,\|\, \overleftarrow{\mathbf{h}}_t] \in \mathbb{R}^{2H}$$

To ignore trailing padding tokens, variable-length inputs are handled via `pack_padded_sequence` and masked mean-pooling across actual sequence lengths $\ell_i$:
$$\mathbf{h}_{\text{pool}} = \frac{1}{\ell_i} \sum_{t=1}^{\ell_i} \mathbf{h}_t \in \mathbb{R}^{2H}$$

Final logits are computed via dropout and linear projection:
$$\hat{\mathbf{y}} = \mathbf{W}_c (\text{Dropout}(\mathbf{h}_{\text{pool}})) + \mathbf{b}_c \in \mathbb{R}^C$$

---

### 2.2 LSTM (`LSTMClassifier`)

Under the identical embedding layer, a bidirectional LSTM mitigates gradient vanishing via input, forget, output gates, and internal memory cell state $\mathbf{c}_t$:
$$\mathbf{i}_t = \sigma(\mathbf{W}_{ii} \mathbf{e}_t + \mathbf{b}_{ii} + \mathbf{W}_{hi} \mathbf{h}_{t-1} + \mathbf{b}_{hi})$$
$$\mathbf{f}_t = \sigma(\mathbf{W}_{if} \mathbf{e}_t + \mathbf{b}_{if} + \mathbf{W}_{hf} \mathbf{h}_{t-1} + \mathbf{b}_{hf})$$
$$\mathbf{g}_t = \tanh(\mathbf{W}_{ig} \mathbf{e}_t + \mathbf{b}_{ig} + \mathbf{W}_{hg} \mathbf{h}_{t-1} + \mathbf{b}_{hg})$$
$$\mathbf{o}_t = \sigma(\mathbf{W}_{io} \mathbf{e}_t + \mathbf{b}_{io} + \mathbf{W}_{ho} \mathbf{h}_{t-1} + \mathbf{b}_{ho})$$
$$\mathbf{c}_t = \mathbf{f}_t \odot \mathbf{c}_{t-1} + \mathbf{i}_t \odot \mathbf{g}_t$$
$$\mathbf{h}_t = \mathbf{o}_t \odot \tanh(\mathbf{c}_t)$$

The bidirectional outputs are concatenated:
$$\mathbf{h}_t = [\overrightarrow{\mathbf{h}}_t \,\|\, \overleftarrow{\mathbf{h}}_t] \in \mathbb{R}^{2H}$$

Variable-length sequences are packed and projected using masked mean-pooling:
$$\mathbf{h}_{\text{pool}} = \frac{1}{\ell_i} \sum_{t=1}^{\ell_i} \mathbf{h}_t \in \mathbb{R}^{2H}$$
$$\hat{\mathbf{y}} = \mathbf{W}_c (\text{Dropout}(\mathbf{h}_{\text{pool}})) + \mathbf{b}_c \in \mathbb{R}^C$$

---

### 2.3 Multi-Head Transformer (`TransformerClassifier`)

1. **Positional Encoding:**
   Tokens are embedded into $\mathbb{R}^D$ and summed with standard sinusoidal positional encodings $\mathbf{P} \in \mathbb{R}^{L \times D}$:
   $$PE_{(pos, 2i)} = \sin\left(\frac{pos}{10000^{2i/D}}\right), \quad PE_{(pos, 2i+1)} = \cos\left(\frac{pos}{10000^{2i/D}}\right)$$
   $$\mathbf{Z}_0 = \text{Dropout}(\mathbf{E} \cdot \sqrt{D} + \mathbf{P}_{1:L})$$

2. **Multi-Head Self-Attention Encoder:**
   $N$ stacked Transformer encoder layers (`nn.TransformerEncoderLayer`) with Pre-LN (`norm_first=True`) architecture:
   $$\text{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \text{softmax}\left(\frac{\mathbf{Q}\mathbf{K}^T}{\sqrt{d_k}} + \mathbf{M}\right)\mathbf{V}$$
   where $\mathbf{M}_{ij} = -\infty$ for padded positions (using `src_key_padding_mask`).
   $$\mathbf{Z}_l = \text{TransformerEncoderLayer}(\mathbf{Z}_{l-1}, \text{src\_key\_padding\_mask}=\mathbf{M}_{\text{pad}})$$

3. **Masked Sequence Pooling & Classification Head:**
   Let $\mathbf{Z}_N \in \mathbb{R}^{B \times L \times D}$ be the final encoder layer output. Tokens with `input_ids == pad_idx` are zeroed out via mask:
   $$\mathbf{h}_{\text{pool}} = \frac{1}{\ell_i} \sum_{t=1}^{\ell_i} \mathbf{z}_{N, t} \in \mathbb{R}^D$$
   $$\hat{\mathbf{y}} = \mathbf{W}_c (\text{Dropout}(\mathbf{h}_{\text{pool}})) + \mathbf{b}_c \in \mathbb{R}^C$$

---

## 3. Directory Layout & Module Interfaces

```
src/models/
├── __init__.py            # Exports HirotaBiNN, SimpleRNNClassifier, LSTMClassifier, TransformerClassifier
├── hirota_binn.py         # Existing Hirota-BiNN model
├── hirota_layer.py        # Existing HirotaBilinearFusion
├── simple_rnn.py          # NEW: SimpleRNNClassifier
├── lstm.py                # NEW: LSTMClassifier
├── transformer.py         # NEW: TransformerClassifier & SinusoidalPositionalEncoding
└── inspect_model.py       # Updated: Parameter comparison table (Hirota vs Baselines)

tests/
├── test_simple_rnn.py     # NEW: Shapes, masking, packed_seq, gradients
├── test_lstm.py           # NEW: Shapes, masking, packed_seq, gradients
├── test_transformer.py    # NEW: Shapes, key_padding_mask, gradients
└── test_baselines_integration.py # NEW: Forward pass parity with synthetic DataLoader batches
```

---

## 4. Hyperparameter Defaults (Parity with HirotaBiNN)

| Parameter | Default Value | Notes |
|:---|:---|:---|
| `vocab_size` | Required (int) | Matches `len(vocab)` from `Vocabulary` |
| `embed_dim` | `128` | Token representation dimension |
| `hidden_dim` | `128` | Hidden units per direction ($2 \times 128 = 256$ pooled for BiRNN/BiLSTM) |
| `num_classes` | `3` | Negative (0), Neutral (1), Positive (2) |
| `num_layers` | `1` | Layer depth (for Transformer, default 2 layers) |
| `dropout` | `0.3` | Dropout probability across embeddings and heads |
| `pad_idx` | `0` | Padding token index |
| `nhead` (Transformer) | `4` | $128 / 4 = 32$ per head |
| `dim_feedforward` (Transformer) | `512` | $4 \times \text{embed\_dim}$ |

---

## 5. Verification & Testing Strategy

1. **Unit Tests:**
   - Verify output tensor shape $[B, 3]$ given batched $[B, L]$ token IDs.
   - Verify robustness when `lengths=None` (fallback to uniform unmasked pooling).
   - Verify gradient backpropagation (no detached tensors; non-zero grads for all trainable parameters).
   - Verify padding invariance: appending trailing `pad_idx` must not alter pooled representations for unpadded tokens.
2. **Integration Test:**
   - Execute a forward pass using realistic synthetic batches produced by `collate_batch()` from `src/data/dataset.py`.
   - Update `src/models/inspect_model.py` to print a comparative parameter count and memory footprint table for all four models:
     `[Hirota-BiNN, SimpleRNN, LSTM, Transformer]`.
