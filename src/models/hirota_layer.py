# src/models/hirota_layer.py
import torch
import torch.nn as nn
from typing import Optional

class HirotaBilinearFusion(nn.Module):
    """
    Hirota Bilinear Interaction Layer inspired by Hirota's D-operator:
    D_x(f · g) = f_x * g - f * g_x.

    Computes:
      z_diff = (W1 f) ⊙ g - f ⊙ (W2 g)
      z_mult = (Wm f) ⊙ (Wm g)
      z_skip = Ws [f || g]
      fused = LayerNorm(W_out [z_diff || z_mult || z_skip] + b)
      out = GELU(fused)
    """
    def __init__(self, hidden_dim: int, out_dim: Optional[int] = None, dropout: float = 0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.out_dim = out_dim if out_dim is not None else hidden_dim

        # Differential terms
        self.w1 = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, hidden_dim, bias=False)

        # Multiplicative terms
        self.wm_f = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.wm_g = nn.Linear(hidden_dim, hidden_dim, bias=False)

        # Skip and output projections (diff: H + mult: H + skip: 2H = 4H)
        combined_dim = 4 * hidden_dim
        self.w_proj = nn.Linear(combined_dim, self.out_dim)
        self.layer_norm = nn.LayerNorm(self.out_dim)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, f: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        """
        f: Forward branch features [B, H]
        g: Backward branch features [B, H]
        returns: Fused representations [B, out_dim]
        """
        # 1. Hirota Differential Term: (W1 f) ⊙ g - f ⊙ (W2 g)
        z_diff = self.w1(f) * g - f * self.w2(g)

        # 2. Symmetric Multiplicative Term: (Wm_f f) ⊙ (Wm_g g)
        z_mult = self.wm_f(f) * self.wm_g(g)

        # 3. Concatenated Skip Representation
        z_skip = torch.cat([f, g], dim=-1)

        # 4. Fusion Projection & Normalization
        combined = torch.cat([z_diff, z_mult, z_skip], dim=-1)
        fused = self.w_proj(combined)
        fused = self.layer_norm(fused)
        fused = self.activation(fused)
        return self.dropout(fused)
