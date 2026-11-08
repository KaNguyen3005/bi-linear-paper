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
        self.pad_idx = pad_idx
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
            lengths_cpu = lengths.to(torch.device("cpu"), dtype=torch.int64).clamp(min=1)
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


class BiLSTMAttentionClassifier(nn.Module):
    """
    Bidirectional LSTM with Length-Masked Self-Attention Pooling.
    Direct ablation baseline to disentangle the effect of Self-Attention from the Hirota Bilinear operator.
    Pipeline:
      Embedding -> BiLSTM (pack_padded) -> Masked Self-Attention -> Dropout -> Linear Classifier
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
        self.pad_idx = pad_idx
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

        # Self-Attention projection vector over concatenated [fwd || bwd] states: (2H -> 1)
        self.attention_proj = nn.Linear(hidden_dim * 2, 1, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, input_ids: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        embedded = self.embedding_dropout(self.embedding(input_ids))

        if lengths is not None:
            lengths_cpu = lengths.to(torch.device("cpu"), dtype=torch.int64).clamp(min=1)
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
            mask_3d = mask.unsqueeze(-1)  # [B, L, 1]
            scores = self.attention_proj(lstm_out)  # [B, L, 1]
            scores = scores.masked_fill(~mask_3d, -1e9)
        else:
            lstm_out, _ = self.lstm(embedded)
            mask_3d = (input_ids != self.pad_idx).unsqueeze(-1)
            scores = self.attention_proj(lstm_out)
            scores = scores.masked_fill(~mask_3d, -1e9)

        attn_weights = torch.softmax(scores, dim=1)  # [B, L, 1]
        pooled = (lstm_out * attn_weights).sum(dim=1)  # [B, 2H]
        dropped = self.dropout(pooled)
        return self.classifier(dropped)
