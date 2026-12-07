"""Compact InceptionTime-style 1D CNN (2 residual blocks x 3 modules = 6 modules).

Matches `experiments/37_train_inceptiontime_2lead.py` (3-class) and
`experiments/42_binary_inceptiontime_2lead.py` (binary).
"""

from __future__ import annotations

import torch
import torch.nn as nn


class InceptionModule1D(nn.Module):
    def __init__(
        self, in_channels: int, filters: int = 16, bottleneck: int = 16
    ) -> None:
        super().__init__()
        self.bottleneck = (
            nn.Sequential(
                nn.Conv1d(in_channels, bottleneck, kernel_size=1, bias=False),
                nn.BatchNorm1d(bottleneck),
                nn.ReLU(inplace=True),
            )
            if in_channels > 1
            else nn.Identity()
        )
        branch_in = bottleneck if in_channels > 1 else in_channels

        self.conv39 = nn.Conv1d(
            branch_in, filters, kernel_size=39, padding=19, bias=False
        )
        self.conv19 = nn.Conv1d(
            branch_in, filters, kernel_size=19, padding=9, bias=False
        )
        self.conv9 = nn.Conv1d(
            branch_in, filters, kernel_size=9, padding=4, bias=False
        )
        self.pool_branch = nn.Sequential(
            nn.MaxPool1d(kernel_size=3, stride=1, padding=1),
            nn.Conv1d(in_channels, filters, kernel_size=1, bias=False),
        )
        self.bn = nn.BatchNorm1d(filters * 4)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        reduced = self.bottleneck(x)
        out = torch.cat(
            [
                self.conv39(reduced),
                self.conv19(reduced),
                self.conv9(reduced),
                self.pool_branch(x),
            ],
            dim=1,
        )
        return self.relu(self.bn(out))


class InceptionBlock1D(nn.Module):
    def __init__(
        self,
        in_channels: int,
        filters: int = 16,
        bottleneck: int = 16,
        modules: int = 3,
    ) -> None:
        super().__init__()
        layers = []
        channels = in_channels
        for _ in range(modules):
            layers.append(
                InceptionModule1D(channels, filters=filters, bottleneck=bottleneck)
            )
            channels = filters * 4
        self.modules_list = nn.Sequential(*layers)
        self.shortcut = nn.Sequential(
            nn.Conv1d(in_channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.modules_list(x) + self.shortcut(x))


class InceptionTime1D(nn.Module):
    """Two residual blocks of three 1D Inception modules each (6 modules total)."""

    def __init__(
        self,
        in_channels: int = 2,
        num_classes: int = 3,
        filters: int = 16,
        bottleneck: int = 16,
        dropout: float = 0.2,
        rr_dim: int = 0,
    ) -> None:
        super().__init__()
        self.rr_dim = rr_dim
        self.block1 = InceptionBlock1D(
            in_channels, filters=filters, bottleneck=bottleneck, modules=3
        )
        self.block2 = InceptionBlock1D(
            filters * 4, filters=filters, bottleneck=bottleneck, modules=3
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(filters * 4 + rr_dim, num_classes)

    def forward(
        self, x: torch.Tensor, rr: torch.Tensor | None = None
    ) -> torch.Tensor:
        x = self.block1(x)
        x = self.block2(x)
        feat = self.pool(x).squeeze(-1)
        if self.rr_dim > 0 and rr is not None:
            feat = torch.cat([feat, rr], dim=1)
        return self.fc(self.dropout(feat))
