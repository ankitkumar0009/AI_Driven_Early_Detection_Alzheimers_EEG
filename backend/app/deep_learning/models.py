"""PyTorch Deep Learning architectures for EEG epochs (1D CNN and CNN-LSTM)."""

from __future__ import annotations

import torch
import torch.nn as nn


class SmallEEGCNN(nn.Module):
    """Compact 3-block 1D CNN designed to limit overfitting on modest EEG datasets."""

    def __init__(self, n_ch: int = 19, n_classes: int = 2, dropout: float = 0.5) -> None:
        super().__init__()

        def block(in_c: int, out_c: int, kernel_size: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv1d(in_c, out_c, kernel_size, padding=kernel_size // 2),
                nn.BatchNorm1d(out_c),
                nn.ELU(),
                nn.MaxPool1d(2),
            )

        self.features = nn.Sequential(
            block(n_ch, 32, 11),
            block(32, 64, 7),
            block(64, 64, 5),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(64, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


class EEGCNNLSTM(nn.Module):
    """1D Convolutional temporal encoder followed by a Bidirectional LSTM classifier."""

    def __init__(self, n_ch: int = 19, n_classes: int = 2, dropout: float = 0.4) -> None:
        super().__init__()
        self.conv_encoder = nn.Sequential(
            nn.Conv1d(n_ch, 32, kernel_size=11, padding=5),
            nn.BatchNorm1d(32),
            nn.ELU(),
            nn.MaxPool1d(4),
            nn.Conv1d(32, 64, kernel_size=7, padding=3),
            nn.BatchNorm1d(64),
            nn.ELU(),
            nn.MaxPool1d(4),
        )
        self.lstm = nn.LSTM(
            input_size=64,
            hidden_size=48,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(96, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, n_ch, n_times) -> conv -> (batch, 64, T') -> permute -> (batch, T', 64)
        feats = self.conv_encoder(x).permute(0, 2, 1)
        lstm_out, _ = self.lstm(feats)
        pooled = lstm_out.mean(dim=1)
        return self.head(pooled)


def build_dl_model(
    arch: str, n_ch: int = 19, n_classes: int = 2, dropout: float = 0.5
) -> nn.Module:
    if arch == "CNN_LSTM":
        return EEGCNNLSTM(n_ch=n_ch, n_classes=n_classes, dropout=dropout)
    return SmallEEGCNN(n_ch=n_ch, n_classes=n_classes, dropout=dropout)
