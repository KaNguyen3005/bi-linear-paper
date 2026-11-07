# src/models/hirota_layer.py
import torch
import torch.nn as nn
from typing import Optional, List

class HirotaBilinearFusion(nn.Module):
    """
    Hirota Bilinear Interaction Layer inspired by Hirota's D-operator:
    D_x(f · g) = f_x * g - f * g_x.

    Computes:
      z_diff = (W1 f) ⊙ g - f ⊙ (W2 g)   [Antisymmetric differential channel]
      z_mult = (Wm_f f) ⊙ (Wm_g g)       [Symmetric multiplicative channel]
      z_skip = [f || g]                  [Linear residual concatenation]
      fused = LayerNorm(W_proj [selected_channels] + b)
      out = GELU(fused)
    """
    def __init__(
        self,
        hidden_dim: int,
        out_dim: Optional[int] = None,
        dropout: float = 0.1,
        use_diff: bool = True,
        use_mult: bool = True,
        use_skip: bool = True,
        tied_weights: bool = False
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.out_dim = out_dim if out_dim is not None else hidden_dim
        self.use_diff = use_diff
        self.use_mult = use_mult
        self.use_skip = use_skip
        self.tied_weights = tied_weights

        # Differential terms
        if self.use_diff:
            self.w1 = nn.Linear(hidden_dim, hidden_dim, bias=False)
            if self.tied_weights:
                self.w2 = self.w1  # Strictly enforces algebraic antisymmetry
            else:
                self.w2 = nn.Linear(hidden_dim, hidden_dim, bias=False)
        else:
            self.w1 = None
            self.w2 = None

        # Multiplicative terms
        if self.use_mult:
            self.wm_f = nn.Linear(hidden_dim, hidden_dim, bias=False)
            self.wm_g = nn.Linear(hidden_dim, hidden_dim, bias=False)
        else:
            self.wm_f = None
            self.wm_g = None

        # Compute dynamic projection input dimension
        combined_dim = 0
        if self.use_diff:
            combined_dim += hidden_dim
        if self.use_mult:
            combined_dim += hidden_dim
        if self.use_skip:
            combined_dim += 2 * hidden_dim

        if combined_dim == 0:
            raise ValueError("At least one interaction term (diff, mult, or skip) must be enabled!")

        self.w_proj = nn.Linear(combined_dim, self.out_dim)
        self.layer_norm = nn.LayerNorm(self.out_dim)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, f: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        """
        f: Forward branch features [..., H]
        g: Backward branch features [..., H]
        returns: Fused representations [..., out_dim]
        """
        terms: List[torch.Tensor] = []

        # 1. Hirota Differential Term: (W1 f) ⊙ g - f ⊙ (W2 g)
        if self.use_diff:
            z_diff = self.w1(f) * g - f * self.w2(g)
            terms.append(z_diff)

        # 2. Symmetric Multiplicative Term: (Wm_f f) ⊙ (Wm_g g)
        if self.use_mult:
            z_mult = self.wm_f(f) * self.wm_g(g)
            terms.append(z_mult)

        # 3. Concatenated Skip Representation
        if self.use_skip:
            z_skip = torch.cat([f, g], dim=-1)
            terms.append(z_skip)

        # 4. Fusion Projection & Normalization
        combined = torch.cat(terms, dim=-1)
        fused = self.w_proj(combined)
        fused = self.layer_norm(fused)
        fused = self.activation(fused)
        return self.dropout(fused)
