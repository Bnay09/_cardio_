"""Two-layer Bidirectional LSTM for two-lead ECG segments (324 steps x 2 leads).

Matches `experiments/44_train_bilstm_2lead.py`.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class BiLSTM(nn.Module):
    def __init__(
        self,
        num_classes: int = 3,
        input_size: int = 2,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.3,
        rr_dim: int = 0,
    ) -> None:
        super().__init__()
        self.rr_dim = rr_dim
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size * 2 + rr_dim, num_classes)

    def forward(
        self, x: torch.Tensor, rr: torch.Tensor | None = None
    ) -> torch.Tensor:
        # Input shape: (B, 2, 324) -> LSTM expects (B, 324, 2)
        seq = x.transpose(1, 2)
        _, (h_n, _) = self.lstm(seq)
        features = torch.cat((h_n[-2], h_n[-1]), dim=1)
        if self.rr_dim > 0 and rr is not None:
            features = torch.cat([features, rr], dim=1)
        return self.fc(self.dropout(features))
