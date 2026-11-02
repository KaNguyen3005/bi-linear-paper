# src/models/hirota_binn.py
import torch
import torch.nn as nn
from typing import Optional
from src.models.hirota_layer import HirotaBilinearFusion

class HirotaBiNN(nn.Module):
    """
    Sequential Hirota Bilinear Neural Network (Hirota-BiNN) for text sentiment classification.
    Pipeline:
      Embedding -> BiLSTM -> Masked Pooling -> HirotaBilinearFusion(fwd_pool, bwd_pool) -> Classifier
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

        # Bidirectional recurrent encoder
        self.rnn = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            bidirectional=True,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )

        # Hirota Bilinear Fusion Layer connecting forward and backward context
        self.hirota_fusion = HirotaBilinearFusion(
            hidden_dim=hidden_dim,
            out_dim=hidden_dim,
            dropout=dropout
        )

        # Classifier head
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes)
        )

    def forward(self, input_ids: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        input_ids: [B, L]
        lengths: [B] optional actual sequence lengths
        returns: logits [B, num_classes]
        """
        # [B, L] -> [B, L, embed_dim]
        embedded = self.embedding_dropout(self.embedding(input_ids))

        # Recurrent pass: output shape [B, L, 2 * hidden_dim]
        rnn_out, _ = self.rnn(embedded)
        hidden_dim = self.rnn.hidden_size
        fwd_out = rnn_out[:, :, :hidden_dim]
        bwd_out = rnn_out[:, :, hidden_dim:]

        # Mean-pooling over sequence dimension (ignoring padding if lengths provided)
        if lengths is not None:
            seq_len = input_ids.size(1)
            device = input_ids.device
            mask = torch.arange(seq_len, device=device).unsqueeze(0) < lengths.unsqueeze(1)
            mask_float = mask.unsqueeze(-1).float()  # [B, L, 1]

            denom = lengths.unsqueeze(1).clamp(min=1).float()
            f_pool = (fwd_out * mask_float).sum(dim=1) / denom
            g_pool = (bwd_out * mask_float).sum(dim=1) / denom
        else:
            f_pool = fwd_out.mean(dim=1)
            g_pool = bwd_out.mean(dim=1)

        # Hirota Bilinear Fusion
        fused = self.hirota_fusion(f_pool, g_pool)

        # Sentiment logits [B, num_classes]
        logits = self.classifier(fused)
        return logits
