"""Half-width 1D ResNet18 (base channels 32 -> 64 -> 128 -> 256).

Matches `experiments/34_train_resnet18_2lead.py` (3-class) and
`experiments/43_binary_resnet18_2lead.py` (binary).
"""

from __future__ import annotations

import torch
import torch.nn as nn


class BasicBlock1D(nn.Module):
    expansion = 1

    def __init__(
        self, in_channels: int, out_channels: int, stride: int = 1
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv1d(
            out_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            bias=False,
        )
        self.bn2 = nn.BatchNorm1d(out_channels)

        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm1d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + identity)


class ResNet18_1D(nn.Module):
    def __init__(
        self, in_channels: int = 2, num_classes: int = 3, rr_dim: int = 0
    ) -> None:
        super().__init__()
        self.rr_dim = rr_dim
        self.in_channels = 32
        self.stem = nn.Sequential(
            nn.Conv1d(
                in_channels, 32, kernel_size=7, stride=2, padding=3, bias=False
            ),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1),
        )
        self.layer1 = self._make_layer(32, blocks=2, stride=1)
        self.layer2 = self._make_layer(64, blocks=2, stride=2)
        self.layer3 = self._make_layer(128, blocks=2, stride=2)
        self.layer4 = self._make_layer(256, blocks=2, stride=2)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(256 + rr_dim, num_classes)

    def _make_layer(
        self, channels: int, blocks: int, stride: int
    ) -> nn.Sequential:
        layers = [BasicBlock1D(self.in_channels, channels, stride)]
        self.in_channels = channels
        for _ in range(1, blocks):
            layers.append(BasicBlock1D(channels, channels))
        return nn.Sequential(*layers)

    def forward(
        self, x: torch.Tensor, rr: torch.Tensor | None = None
    ) -> torch.Tensor:
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        feat = self.pool(x).squeeze(-1)
        if self.rr_dim > 0 and rr is not None:
            feat = torch.cat([feat, rr], dim=1)
        return self.fc(feat)
