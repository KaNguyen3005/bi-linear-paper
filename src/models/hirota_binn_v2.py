# src/models/hirota_binn_v2.py
import torch
import torch.nn as nn
from typing import Optional, Tuple, Union
from src.models.hirota_layer import HirotaBilinearFusion

class HirotaBiNNv2(nn.Module):
    """
    Enhanced Hirota Bilinear Neural Network (Hirota-BiNN v2) with Token-Level
    Bilinear Interaction and Self-Attentive Pooling.

    Pipeline:
      1. Embedding + Dropout -> [B, L, D]
      2. Bidirectional LSTM (packed sequences) -> Forward [B, L, H], Backward [B, L, H]
      3. Token-Level Hirota Bilinear Fusion at every timestep:
           Z_t = HirotaFusion(f_t, g_t) in R^{B x L x H}
      4. Length-aware Self-Attentive Pooling:
           alpha_t = softmax(w_a^T Z_t) over valid non-padded tokens
           c = sum_t (alpha_t * Z_t) in R^{B x H}
      5. Linear Classifier Head -> Logits in R^{B x num_classes}
    """
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 128,
        hidden_dim: int = 128,
        num_classes: int = 3,
        num_layers: int = 1,
        dropout: float = 0.3,
        pad_idx: int = 0,
        ablation: str = "full"
    ):
        super().__init__()
        self.pad_idx = pad_idx
        self.ablation = ablation
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.embedding_dropout = nn.Dropout(dropout)

        # Parse ablation configuration
        use_diff = True
        use_mult = True
        use_skip = True
        tied_weights = False

        if ablation == "no_diff":
            use_diff = False
        elif ablation == "no_mult":
            use_mult = False
        elif ablation == "no_skip":
            use_skip = False
        elif ablation == "tied":
            tied_weights = True
        elif ablation != "full":
            raise ValueError(f"Unknown ablation mode: {ablation}. Options: ['full', 'no_diff', 'no_mult', 'no_skip', 'tied']")

        # Bidirectional recurrent encoder
        self.rnn = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            bidirectional=True,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )

        # Token-Level Hirota Bilinear Fusion (applied across sequence timesteps)
        self.hirota_fusion = HirotaBilinearFusion(
            hidden_dim=hidden_dim,
            out_dim=hidden_dim,
            dropout=dropout,
            use_diff=use_diff,
            use_mult=use_mult,
            use_skip=use_skip,
            tied_weights=tied_weights
        )

        # Self-Attentive Pooling Projection (128 parameters)
        self.attention_proj = nn.Linear(hidden_dim, 1, bias=False)

        # Final sentiment classifier
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(
        self,
        input_ids: torch.Tensor,
        lengths: Optional[torch.Tensor] = None,
        return_attention: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        input_ids: [B, L]
        lengths: [B] optional actual sequence lengths
        return_attention: whether to return attention weights alpha_t [B, L]
        returns: logits [B, num_classes] or (logits, attn_weights)
        """
        embedded = self.embedding_dropout(self.embedding(input_ids))

        # Packed sequence handling to prevent backward LSTM from reading trailing padding
        if lengths is not None:
            lengths_cpu = lengths.to(torch.device("cpu"), dtype=torch.int64).clamp(min=1)
            packed_embedded = nn.utils.rnn.pack_padded_sequence(
                embedded, lengths_cpu, batch_first=True, enforce_sorted=False
            )
            packed_out, _ = self.rnn(packed_embedded)
            rnn_out, _ = nn.utils.rnn.pad_packed_sequence(
                packed_out, batch_first=True, total_length=input_ids.size(1)
            )
        else:
            rnn_out, _ = self.rnn(embedded)

        hidden_dim = self.rnn.hidden_size
        fwd_out = rnn_out[:, :, :hidden_dim]
        bwd_out = rnn_out[:, :, hidden_dim:]

        # 1. Token-Level Hirota Bilinear Interaction across all sequence timesteps
        # Shapes: fwd_out [B, L, H], bwd_out [B, L, H] -> fused [B, L, H]
        fused = self.hirota_fusion(fwd_out, bwd_out)

        # 2. Self-Attentive Pooling over Token-Level Interactions
        scores = self.attention_proj(fused)  # [B, L, 1]

        # Mask padding tokens so attention exclusively weights valid tokens
        if lengths is not None:
            lengths_dev = lengths.to(input_ids.device)
            seq_len = input_ids.size(1)
            mask = torch.arange(seq_len, device=input_ids.device).unsqueeze(0) < lengths_dev.unsqueeze(1)
            mask_3d = mask.unsqueeze(-1)  # [B, L, 1]
            scores = scores.masked_fill(~mask_3d, -1e9)
        else:
            mask_3d = (input_ids != self.pad_idx).unsqueeze(-1)
            scores = scores.masked_fill(~mask_3d, -1e9)

        # Normalized attention weights
        attn_weights = torch.softmax(scores, dim=1)  # [B, L, 1]

        # Attention-weighted context vector: sum_t (alpha_t * Z_t)
        context = (fused * attn_weights).sum(dim=1)  # [B, H]

        # 3. Final sentiment prediction logits
        logits = self.classifier(context)  # [B, num_classes]

        if return_attention:
            return logits, attn_weights.squeeze(-1)
        return logits
