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
        if seq_len > self.pe.size(1):
            raise ValueError(
                f"Sequence length ({seq_len}) exceeds maximum positional encoding length ({self.pe.size(1)})"
            )
        x = x + self.pe[:, :seq_len, :]
        return self.dropout(x)

class TransformerClassifier(nn.Module):
    """
    Multi-Head Transformer sequence classifier for sentiment analysis.
    Pipeline:
      Embedding -> Scale by sqrt(D) -> Sinusoidal PE -> TransformerEncoder (Pre-LN with final LayerNorm)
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
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(embed_dim)
        )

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

        # Guard: if an entire row is padding tokens, unmask first position to prevent attention softmax NaN
        all_pad = src_key_padding_mask.all(dim=-1, keepdim=True)
        if all_pad.any():
            src_key_padding_mask = src_key_padding_mask & ~all_pad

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
            valid_mask = (~(input_ids == self.pad_idx)).unsqueeze(-1).float()
            denom = valid_mask.sum(dim=1).clamp(min=1)
            pooled = (out * valid_mask).sum(dim=1) / denom

        dropped = self.dropout(pooled)
        return self.classifier(dropped)
