# Architecture Specification: Sequential Hirota Bilinear Neural Network (Hirota-BiNN)

**Topic:** Hirota Bilinear Neural Network Architecture for Deep Learning-Based Sentiment Analysis of Vietnamese Student Feedback  
**Date:** 2026-11-02  
**Status:** Approved (Option 2: Sequential Backbone + Hirota Bilinear Fusion Layer)

---

## 1. Mathematical Formalism: Hirota's Bilinear Operator

In mathematical physics and soliton theory, Hirota's bilinear differential operator $D_x$ acting on two differentiable functions $f(x)$ and $g(x)$ is defined as:

$$D_x^m (f \cdot g) = \left( \frac{\partial}{\partial x} - \frac{\partial}{\partial x'} \right)^m f(x) g(x') \Big|_{x'=x}$$

For $m = 1$, this yields the anti-symmetric differential interaction:
$$D_x (f \cdot g) = \left( \frac{\partial f}{\partial x} \right) g(x) - f(x) \left( \frac{\partial g}{\partial x} \right) = f_x g - f g_x$$

### Neural Discrete Formulation (Hirota Bilinear Fusion)
In deep learning representation for sentiment analysis, forward sequential flow $\mathbf{f} \in \mathbb{R}^{H}$ and backward sequential flow $\mathbf{g} \in \mathbb{R}^{H}$ carry asymmetric contextual information (e.g., prefix modifiers vs. suffix punctuation/intensifiers).

We translate Hirota's operator into a discrete, learnable neural layer:
1. **Directional Differential Term ($\mathbf{z}_{\text{diff}}$):**
   $$\mathbf{z}_{\text{diff}} = (\mathbf{W}_1 \mathbf{f}) \odot \mathbf{g} - \mathbf{f} \odot (\mathbf{W}_2 \mathbf{g})$$
   where $\mathbf{W}_1, \mathbf{W}_2 \in \mathbb{R}^{H \times H}$ are learnable weight matrices and $\odot$ represents the Hadamard (element-wise) product. This term captures directional sentiment polarity inversion (such as negation scope in Vietnamese: *"không... tốt"* vs *"tốt... không"*).
2. **Symmetric Multiplicative Interaction ($\mathbf{z}_{\text{mult}}$):**
   $$\mathbf{z}_{\text{mult}} = (\mathbf{W}_m \mathbf{f}) \odot (\mathbf{W}_m \mathbf{g})$$
3. **Linear Skip Representation:**
   $$\mathbf{z}_{\text{skip}} = \mathbf{W}_s [\mathbf{f} \,\|\, \mathbf{g}]$$
4. **Fused Feature Vector:**
   $$\mathbf{h}_{\text{fused}} = \text{LayerNorm}\left( \mathbf{W}_{\text{out}} [\mathbf{z}_{\text{diff}} \,\|\, \mathbf{z}_{\text{mult}} \,\|\, \mathbf{z}_{\text{skip}}] + \mathbf{b} \right)$$
   $$\mathbf{h}_{\text{out}} = \text{GELU}(\mathbf{h}_{\text{fused}})$$

---

## 2. Model Architecture Overview

```
Input Tokens: [B, L]
       │
       ▼
Embedding Layer: nn.Embedding(vocab_size, embed_dim, pad_idx=0)
       │
       ▼ [B, L, D]
Bidirectional Recurrent Encoder (BiLSTM / BiRNN):
       ├── Forward Hidden States:  h_fwd  [B, L, H]  ──► Pool ──► f [B, H]
       └── Backward Hidden States: h_bwd  [B, L, H]  ──► Pool ──► g [B, H]
                                                              │
                                                              ▼
┌────────────────────────────────────────────────────────────────────────┐
│ Hirota Bilinear Fusion Layer                                           │
│  • Differential Term: z_diff = (W1 f) ⊙ g - f ⊙ (W2 g)                 │
│  • Multiplicative Term: z_mult = (Wm f) ⊙ (Wm g)                       │
│  • Linear Skip: z_skip = Ws [f || g]                                   │
│  • Fusion Projection + LayerNorm + GELU                                │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │
                                    ▼ [B, H_fusion]
                            Dropout(p=0.3)
                                    │
                                    ▼
                          Linear(H_fusion, 3)
                                    │
                                    ▼
                    Logits [B, 3] (Neg=0, Neu=1, Pos=2)
```

---

## 3. Directory Layout & Interfaces

```
src/models/
├── __init__.py
├── hirota_layer.py        # Standalone HirotaBilinearFusion module
└── hirota_binn.py         # Complete HirotaBiNN classifier model

paper/figures/src/
└── hirota_binn_architecture.drawio   # Publication-ready Draw.io diagram

tests/
├── test_hirota_layer.py   # Unit tests for tensor shapes & gradients
└── test_hirota_binn.py    # Integration test with synthetic DataLoader batches
```

---

## 4. Design Details

### 4.1 `HirotaBilinearFusion` (`src/models/hirota_layer.py`)
- **Inputs:** `f: torch.Tensor` $[B, H]$, `g: torch.Tensor` $[B, H]$
- **Parameters:**
  - `hidden_dim: int`
  - `out_dim: int` (default matches `hidden_dim`)
  - `dropout: float = 0.1`
- **Output:** Tensor of shape $[B, \text{out\_dim}]$

### 4.2 `HirotaBiNN` (`src/models/hirota_binn.py`)
- **Inputs:**
  - `input_ids: torch.Tensor` $[B, L]$ (integer token IDs)
  - `lengths: Optional[torch.Tensor]` $[B]$ (actual sequence lengths for pack_padded_sequence)
- **Parameters:**
  - `vocab_size: int`
  - `embed_dim: int = 128`
  - `hidden_dim: int = 128`
  - `num_classes: int = 3`
  - `num_layers: int = 1`
  - `dropout: float = 0.3`
  - `pad_idx: int = 0`
- **Output:** `logits: torch.Tensor` $[B, 3]$
