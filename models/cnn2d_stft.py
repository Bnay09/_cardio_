"""Two-lead STFT preprocessor and compact 2D-CNN architecture.

Matches `experiments/40_train_2dcnn_stft.py` (3-class) and
`experiments/41_binary_2dcnn_stft.py` / `44_evaluate_binary_2dcnn.py` (binary).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class STFTPreprocessor:
    """Two-stage normalized log-magnitude STFT transform for (B, 2, 324) ECG.

    Exact pipeline:
    1. Per-lead raw waveform z-normalization using training statistics.
    2. Per-lead torch.stft (n_fft=64, hop_length=16, win_length=64, Hann window,
       center=False) -> magnitude spectrogram of shape (B, 33, 17) per lead.
    3. Element-wise log(1 + |X|) compression.
    4. Stack leads to (B, 2, 33, 17) and bilinearly resize to (B, 2, 32, 32)
       with align_corners=False.
    5. Per-lead spectrogram z-normalization using training spectrogram stats.
    """

    def __init__(
        self,
        n_fft: int = 64,
        hop_length: int = 16,
        image_size: int = 32,
        lead_mean: np.ndarray | None = None,
        lead_std: np.ndarray | None = None,
        spec_mean: np.ndarray | None = None,
        spec_std: np.ndarray | None = None,
    ) -> None:
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.image_size = image_size
        self.window = torch.hann_window(n_fft, dtype=torch.float32)

        self.lead_mean = (
            torch.zeros((1, 2, 1), dtype=torch.float32)
            if lead_mean is None
            else torch.as_tensor(lead_mean, dtype=torch.float32).view(1, 2, 1)
        )
        self.lead_std = (
            torch.ones((1, 2, 1), dtype=torch.float32)
            if lead_std is None
            else torch.as_tensor(
                np.maximum(lead_std, 1e-6), dtype=torch.float32
            ).view(1, 2, 1)
        )
        self.spec_mean = (
            torch.zeros((1, 2, 1, 1), dtype=torch.float32)
            if spec_mean is None
            else torch.as_tensor(spec_mean, dtype=torch.float32).view(1, 2, 1, 1)
        )
        self.spec_std = (
            torch.ones((1, 2, 1, 1), dtype=torch.float32)
            if spec_std is None
            else torch.as_tensor(
                np.maximum(spec_std, 1e-6), dtype=torch.float32
            ).view(1, 2, 1, 1)
        )

    def _raw_to_log_spec(self, x: torch.Tensor) -> torch.Tensor:
        xn = (x - self.lead_mean) / self.lead_std
        lead_specs = []
        for lead in range(xn.shape[1]):
            spec = torch.stft(
                xn[:, lead, :],
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                win_length=self.n_fft,
                window=self.window,
                center=False,
                return_complex=True,
            ).abs()
            lead_specs.append(torch.log1p(spec))
        specs = torch.stack(lead_specs, dim=1)
        return F.interpolate(
            specs,
            size=(self.image_size, self.image_size),
            mode="bilinear",
            align_corners=False,
        )

    def fit(self, X_train: np.ndarray, chunk_size: int = 256) -> "STFTPreprocessor":
        """Fit waveform and spectrogram normalization stats on training data only."""
        lead_mean = X_train.mean(axis=(0, 2), dtype=np.float64).astype(np.float32)
        lead_std = np.maximum(
            X_train.std(axis=(0, 2), dtype=np.float64), 1e-6
        ).astype(np.float32)
        self.lead_mean = torch.from_numpy(lead_mean).view(1, 2, 1)
        self.lead_std = torch.from_numpy(lead_std).view(1, 2, 1)

        f_sum = np.zeros(2, dtype=np.float64)
        f_sq = np.zeros(2, dtype=np.float64)
        f_count = 0
        with torch.inference_mode():
            for start in range(0, len(X_train), chunk_size):
                xb = torch.from_numpy(
                    np.asarray(X_train[start : start + chunk_size], dtype=np.float32)
                )
                specs = self._raw_to_log_spec(xb).numpy().astype(np.float64)
                f_sum += specs.sum(axis=(0, 2, 3))
                f_sq += (specs ** 2).sum(axis=(0, 2, 3))
                f_count += specs.shape[0] * self.image_size * self.image_size

        spec_mean = (f_sum / f_count).astype(np.float32)
        spec_var = np.maximum(f_sq / f_count - spec_mean.astype(np.float64) ** 2, 1e-8)
        spec_std = np.sqrt(spec_var).astype(np.float32)
        self.spec_mean = torch.from_numpy(spec_mean).view(1, 2, 1, 1)
        self.spec_std = torch.from_numpy(spec_std).view(1, 2, 1, 1)
        return self

    def transform_tensor(self, x: torch.Tensor) -> torch.Tensor:
        """Transform a raw (B, 2, 324) float32 tensor into (B, 2, 32, 32)."""
        specs = self._raw_to_log_spec(x)
        return (specs - self.spec_mean) / self.spec_std

    def transform_numpy(
        self, X: np.ndarray, chunk_size: int = 256, out_dtype=np.float32
    ) -> np.ndarray:
        """Transform a raw numpy array (N, 2, 324) in memory-safe chunks."""
        out = np.empty(
            (len(X), 2, self.image_size, self.image_size), dtype=out_dtype
        )
        with torch.inference_mode():
            for start in range(0, len(X), chunk_size):
                end = min(start + chunk_size, len(X))
                xb = torch.from_numpy(np.asarray(X[start:end], dtype=np.float32))
                out[start:end] = self.transform_tensor(xb).numpy().astype(out_dtype)
        return out


class CNN2D(nn.Module):
    """4-block 2D-CNN for two-lead 32x32 log-magnitude STFT spectrograms.

    Optional auxiliary RR-interval feature fusion via `rr_dim > 0`.
    """

    def __init__(
        self,
        in_channels: int = 2,
        num_classes: int = 3,
        dropout: float = 0.4,
        rr_dim: int = 0,
    ) -> None:
        super().__init__()
        self.rr_dim = rr_dim
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(64 + rr_dim, num_classes),
        )

    def forward(
        self, x: torch.Tensor, rr: torch.Tensor | None = None
    ) -> torch.Tensor:
        feat = self.features(x)
        if self.rr_dim > 0 and rr is not None:
            flat = torch.cat([feat.flatten(1), rr], dim=1)
            return self.classifier[2](self.classifier[1](flat))
        return self.classifier(feat)
