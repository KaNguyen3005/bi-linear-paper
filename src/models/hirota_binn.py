# src/models/hirota_binn.py
import torch
import torch.nn as nn
from typing import Optional
from src.models.hirota_layer import HirotaBilinearFusion

class HirotaBiNN(nn.Module):
    """
    Sequential Hirota Bilinear Neural Network (Hirota-BiNN) for text sentiment classification.
    Pipeline:
      Embedding -> BiLSTM (pack_padded) -> Masked Mean-Pooling -> HirotaBilinearFusion -> Linear Classifier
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
        # (Applies dropout internally at fusion output)
        self.hirota_fusion = HirotaBilinearFusion(
            hidden_dim=hidden_dim,
            out_dim=hidden_dim,
            dropout=dropout
        )

        # Classifier head (single projection to avoid redundant back-to-back dropouts)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, input_ids: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        input_ids: [B, L]
        lengths: [B] optional actual sequence lengths
        returns: logits [B, num_classes]
        """
        embedded = self.embedding_dropout(self.embedding(input_ids))

        # Packed sequence handling to prevent backward LSTM from traversing trailing padding
        if lengths is not None:
            lengths_cpu = lengths.to(torch.device("cpu"), dtype=torch.int64)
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

        # Sequence-level pooling
        if lengths is not None:
            lengths_dev = lengths.to(input_ids.device)
            seq_len = input_ids.size(1)
            mask = torch.arange(seq_len, device=input_ids.device).unsqueeze(0) < lengths_dev.unsqueeze(1)
            mask_float = mask.unsqueeze(-1).float()  # [B, L, 1]

            denom = lengths_dev.unsqueeze(1).clamp(min=1).float()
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
