"""Shared, strictly fair ECG preprocessing, rhythm-feature extraction, augmentation,
imbalance losses, and unified RR-fusion projection for ALL models (classical & deep).

Every transformation in this module is model-agnostic and applied identically across
classical ML (RBF-SVM, Random Forest, sklearn MLP) and PyTorch neural models
(MLP_PyTorch, 2D_CNN_STFT, InceptionTime, ResNet18_1D, BiLSTM) so no architecture
receives a private preprocessing, feature, augmentation, or weighting advantage.

Design guarantees:
  - Zero cross-patient leakage: RR and relative-amplitude features are computed
    strictly within each patient `record_id`, ordered by chronological `sample_index`.
  - Strict causality separation: `rr_mode='causal'` uses ONLY past R-peaks and past
    beat amplitudes (0 ms extra buffering delay beyond the 600 ms post-R window);
    `rr_mode='full'` additionally exposes 4 compensatory-pause features using `post_rr`
    (requires buffering until the next R-peak, explicitly reported in latency budgets).
  - Zero test-set leakage: normalization statistics, RR scalers, augmentation, and
    class priors are fitted strictly on training beats.
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
from scipy.signal import butter, iirnotch, sosfiltfilt, tf2sos
import torch
import torch.nn as nn
import torch.nn.functional as F

SAMPLING_RATE = 360.0
RR_MIN_SEC = 0.20  # 300 bpm physical upper limit
RR_MAX_SEC = 2.50  # 24 bpm / pause clamp (protects against excluded F/Q or dropout gaps)

FilterMode = Literal["none", "bandpass", "ecg_clean"]
NormMode = Literal["lead_z", "beat_z", "beat_robust", "standard_scaler"]
RRMode = Literal["none", "causal", "full"]
AugMode = Literal["none", "light", "ecg_full"]
LossMode = Literal[
    "ce_none",
    "ce_sqrt",
    "ce_inverse",
    "focal_sqrt",
    "cb_focal",
    "logit_adjusted",
    "label_smooth_sqrt",
]

CAUSAL_RR_NAMES = [
    "pre_rr_s",
    "pre2_rr_s",
    "local_rr_past5_s",
    "local_rr_past20_s",
    "local_rr_past100_s",
    "pre_rr_ratio5",
    "pre_rr_ratio20",
    "pre_rr_ratio100",
    "pre_rr_diff20_s",
    "delta_rr_norm20",
    "rr_cv_past5",
    "log_rel_ptp_lead0",
    "log_rel_ptp_lead1",
    "causal_qrs_corr_lead0",
    "causal_qrs_corr_lead1",
    "causal_p_diff_lead0",
]
NONCAUSAL_EXTRA_NAMES = [
    "post_rr_s",
    "post_rr_ratio20",
    "pause_ratio_post_over_pre",
    "coupling_sum_ratio20",
]


def _make_filter_sos(mode: str, fs: float = SAMPLING_RATE) -> np.ndarray | None:
    if mode == "none":
        return None
    nyq = 0.5 * fs
    bp_sos = butter(4, [0.5 / nyq, 40.0 / nyq], btype="bandpass", output="sos")
    if mode == "bandpass":
        return bp_sos
    if mode == "ecg_clean":
        # 60 Hz US mains notch (MIT-BIH was recorded in Boston, MA at 60 Hz)
        b_n, a_n = iirnotch(w0=60.0 / nyq, Q=30.0)
        notch_sos = tf2sos(b_n, a_n)
        return np.vstack([bp_sos, notch_sos])
    raise ValueError(f"Unknown filter mode: {mode}")


class ECGSignalFilter:
    """Reusable zero-phase Butterworth bandpass (+ optional 60 Hz notch) filter."""

    def __init__(self, mode: str = "none", fs: float = SAMPLING_RATE) -> None:
        self.mode = mode
        self.fs = fs
        self.sos = _make_filter_sos(mode, fs)

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Filter `(N, C, L)` raw ECG segments without modifying input in-place."""
        arr = np.asarray(X, dtype=np.float32)
        if np.isnan(arr).any():
            arr = np.nan_to_num(arr, nan=0.0)
        if self.sos is None:
            return arr.copy()
        out = arr.astype(np.float64, copy=True)
        if self.mode == "ecg_clean":
            # Fast linear detrend per beat/lead to suppress intra-window slope before IIR
            L = out.shape[-1]
            t = np.linspace(-0.5, 0.5, L, dtype=np.float64)
            mean = out.mean(axis=-1, keepdims=True)
            slope = ((out - mean) * t[None, None, :]).sum(axis=-1, keepdims=True) / (t @ t)
            out = out - (mean + slope * t[None, None, :])
        # Safe padlen for L=324 samples
        padlen = min(3 * (2 * self.sos.shape[0] + 1), out.shape[-1] - 1)
        filtered = sosfiltfilt(self.sos, out, axis=-1, padlen=padlen)
        return filtered.astype(np.float32)


def filter_ecg_segments(
    X: np.ndarray, mode: str = "none", fs: float = SAMPLING_RATE
) -> np.ndarray:
    return ECGSignalFilter(mode=mode, fs=fs).transform(X)


def fit_waveform_norm(X_train: np.ndarray, mode: str) -> dict:
    """Fit normalization parameters strictly on the training split."""
    if mode == "lead_z":
        mean = X_train.mean(axis=(0, 2), dtype=np.float64).astype(np.float32)
        std = np.maximum(X_train.std(axis=(0, 2), dtype=np.float64), 1e-6).astype(np.float32)
        return {"mode": "lead_z", "mean": mean, "std": std}
    if mode in ("beat_z", "beat_robust"):
        # Stateless per-beat per-lead normalization (inherently inter-patient invariant)
        return {"mode": mode}
    if mode == "standard_scaler":
        flat = np.nan_to_num(X_train.reshape(len(X_train), -1), nan=0.0).astype(np.float64)
        mean = flat.mean(axis=0).astype(np.float32)
        std = np.maximum(flat.std(axis=0), 1e-6).astype(np.float32)
        return {"mode": "standard_scaler", "mean": mean, "std": std}
    raise ValueError(f"Unknown norm mode: {mode}")


def apply_waveform_norm(X: np.ndarray, state: dict) -> np.ndarray:
    """Apply waveform normalization to `(N, 2, 324)` returning float32 `(N, 2, 324)`."""
    arr = np.asarray(X, dtype=np.float32)
    if np.isnan(arr).any():
        arr = np.nan_to_num(arr, nan=0.0)
    mode = state["mode"]
    if mode == "lead_z":
        return ((arr - state["mean"][None, :, None]) / state["std"][None, :, None]).astype(np.float32)
    if mode == "beat_z":
        mu = arr.mean(axis=-1, keepdims=True)
        sd = np.maximum(arr.std(axis=-1, keepdims=True), 1e-5)
        return ((arr - mu) / sd).astype(np.float32)
    if mode == "beat_robust":
        med = np.median(arr, axis=-1, keepdims=True)
        mad = np.median(np.abs(arr - med), axis=-1, keepdims=True) * 1.4826
        scale = np.where(mad < 1e-4, np.maximum(arr.std(axis=-1, keepdims=True), 1e-5), mad)
        return np.clip((arr - med) / scale, -12.0, 12.0).astype(np.float32)
    if mode == "standard_scaler":
        flat = arr.reshape(len(arr), -1)
        scaled = (flat - state["mean"][None, :]) / state["std"][None, :]
        return scaled.reshape(arr.shape).astype(np.float32)
    raise ValueError(f"Unknown norm mode: {mode}")


def rr_feature_names(mode: str) -> list[str]:
    if mode == "none":
        return []
    if mode == "causal":
        return list(CAUSAL_RR_NAMES)
    if mode == "full":
        return list(CAUSAL_RR_NAMES) + list(NONCAUSAL_EXTRA_NAMES)
    raise ValueError(f"Unknown rr_mode: {mode}")


def _pearson_corr_1d(a: np.ndarray, b: np.ndarray) -> float:
    ac = a - a.mean()
    bc = b - b.mean()
    denom = math.sqrt(float(ac @ ac) * float(bc @ bc))
    if denom < 1e-8:
        return 0.0
    return float(np.clip((ac @ bc) / denom, -1.0, 1.0))


def extract_rr_and_rhythm_features(
    record_ids: np.ndarray,
    sample_indices: np.ndarray,
    X_filtered: np.ndarray,
    mode: str = "causal",
    fs: float = SAMPLING_RATE,
    rr_prev_all: np.ndarray | None = None,
    rr_next_all: np.ndarray | None = None,
) -> np.ndarray:
    """Compute per-record RR-interval, causal relative-amplitude, and unsupervised
    causal patient-template similarity descriptors.

    Uses all-beat QRS intervals (`rr_prev_all`, `rr_next_all`) when provided (reflecting
    a realistic QRS detector that detects F/Q beats too while ignoring non-beat markers),
    falling back to sorted `sample_index` differences strictly within each `record_id`.
    Returns float32 matrix of shape `(N, D)` where `D=0` (`none`), `16` (`causal`,
    strictly past-only with +0 ms extra buffering delay), or `20` (`full`, +4
    compensatory-pause descriptors requiring +1 beat lookahead).
    """
    n = len(record_ids)
    if mode == "none":
        return np.empty((n, 0), dtype=np.float32)
    if mode not in ("causal", "full"):
        raise ValueError(f"Unknown rr_mode: {mode}")

    dim = 16 if mode == "causal" else 20
    out = np.zeros((n, dim), dtype=np.float32)
    rec_arr = np.asarray(record_ids).astype(str)
    smp_arr = np.asarray(sample_indices, dtype=np.int64)
    # Peak-to-peak amplitude per beat/lead (computed on filtered waveform, before beat_z!)
    ptp = np.maximum(X_filtered.max(axis=-1) - X_filtered.min(axis=-1), 1e-4).astype(np.float64)

    # Pre-normalize copies per beat/lead solely for the unsupervised Huber-median self-template
    mu_b = X_filtered.mean(axis=-1, keepdims=True)
    sd_b = np.maximum(X_filtered.std(axis=-1, keepdims=True), 1e-4)
    X_bz = ((X_filtered - mu_b) / sd_b).astype(np.float64)

    for rid in np.unique(rec_arr):
        idx = np.where(rec_arr == rid)[0]
        order = idx[np.argsort(smp_arr[idx], kind="stable")]
        s = smp_arr[order]
        m = len(order)

        if rr_prev_all is not None:
            rp = np.asarray(rr_prev_all[order], dtype=np.float64)
            valid_rp = rp[np.isfinite(rp) & (rp >= RR_MIN_SEC) & (rp <= RR_MAX_SEC)]
            fb = float(np.median(valid_rp)) if len(valid_rp) else 0.80
            rr_prev = np.clip(np.where(np.isfinite(rp), rp, fb), RR_MIN_SEC, RR_MAX_SEC)
        elif m == 1:
            rr_prev = np.array([0.80], dtype=np.float64)
        else:
            diffs = np.clip(np.diff(s).astype(np.float64) / float(fs), RR_MIN_SEC, RR_MAX_SEC)
            rr_prev = np.empty(m, dtype=np.float64)
            rr_prev[0] = diffs[0]
            rr_prev[1:] = diffs

        if mode == "full":
            if rr_next_all is not None:
                rn = np.asarray(rr_next_all[order], dtype=np.float64)
                valid_rn = rn[np.isfinite(rn) & (rn >= RR_MIN_SEC) & (rn <= RR_MAX_SEC)]
                fb_n = float(np.median(valid_rn)) if len(valid_rn) else 0.80
                rr_next = np.clip(np.where(np.isfinite(rn), rn, fb_n), RR_MIN_SEC, RR_MAX_SEC)
            elif m == 1:
                rr_next = np.array([0.80], dtype=np.float64)
            else:
                diffs_n = np.clip(np.diff(s).astype(np.float64) / float(fs), RR_MIN_SEC, RR_MAX_SEC)
                rr_next = np.empty(m, dtype=np.float64)
                rr_next[:-1] = diffs_n
                rr_next[-1] = diffs_n[-1]
        else:
            rr_next = None

        rr_prev2 = np.empty(m, dtype=np.float64)
        rr_prev2[0] = rr_prev[0]
        if m > 1:
            rr_prev2[1:] = rr_prev[:-1]

        ptp_rec = ptp[order]  # (m, 2)
        xbz_rec = X_bz[order]  # (m, 2, 324)
        feats = np.empty((m, dim), dtype=np.float64)

        # Strictly causal unsupervised Huber-median patient template (O(1) per beat, rejects V outliers!)
        # Uses ONLY past beats (< i); zero labels, zero future leakage, +0 ms delay!
        tmpl = xbz_rec[0].copy()

        for i in range(m):
            if i == 0:
                hist5 = rr_prev[0:1]
                hist20 = rr_prev[0:1]
                hist100 = rr_prev[0:1]
                amp_hist = ptp_rec[0:1]
                qrs_c0, qrs_c1, p_diff0 = 1.0, 1.0, 0.0
            else:
                hist5 = rr_prev[max(0, i - 5) : i]
                hist20 = rr_prev[max(0, i - 20) : i]
                hist100 = rr_prev[max(0, i - 100) : i]
                amp_hist = ptp_rec[max(0, i - 30) : i]
                # Compare current beat against strictly past causal template
                cur = xbz_rec[i]
                qrs_c0 = _pearson_corr_1d(cur[0, 88:144], tmpl[0, 88:144])
                qrs_c1 = _pearson_corr_1d(cur[1, 88:144], tmpl[1, 88:144])
                p_diff0 = float(np.clip(np.sqrt(np.mean((cur[0, 18:86] - tmpl[0, 18:86]) ** 2)), 0.0, 5.0))
                # Update Huber-clipped streaming template AFTER scoring beat i
                step = 0.20 if i < 10 else 0.04
                tmpl += step * np.clip(cur - tmpl, -1.25, 1.25)

            loc5 = max(float(np.median(hist5)), 1e-3)
            loc20 = max(float(np.median(hist20)), 1e-3)
            loc100 = max(float(np.median(hist100)), 1e-3)
            h5_mean = max(float(np.mean(hist5)), 1e-3)
            h5_cv = float(np.std(hist5)) / h5_mean if len(hist5) >= 2 else 0.0

            base_amp0 = max(float(np.median(amp_hist[:, 0])), 1e-4)
            base_amp1 = max(float(np.median(amp_hist[:, 1])), 1e-4)

            p_rr = rr_prev[i]
            p2_rr = rr_prev2[i]

            feats[i, 0] = p_rr
            feats[i, 1] = p2_rr
            feats[i, 2] = loc5
            feats[i, 3] = loc20
            feats[i, 4] = loc100
            feats[i, 5] = np.clip(p_rr / loc5, 0.2, 3.5)
            feats[i, 6] = np.clip(p_rr / loc20, 0.2, 3.5)
            feats[i, 7] = np.clip(p_rr / loc100, 0.2, 3.5)
            feats[i, 8] = np.clip(p_rr - loc20, -1.5, 1.5)
            feats[i, 9] = np.clip((p_rr - p2_rr) / loc20, -2.5, 2.5)
            feats[i, 10] = np.clip(h5_cv, 0.0, 1.5)
            feats[i, 11] = np.clip(math.log(ptp_rec[i, 0] / base_amp0), -2.5, 2.5)
            feats[i, 12] = np.clip(math.log(ptp_rec[i, 1] / base_amp1), -2.5, 2.5)
            feats[i, 13] = qrs_c0
            feats[i, 14] = qrs_c1
            feats[i, 15] = p_diff0

            if mode == "full" and rr_next is not None:
                n_rr = rr_next[i]
                feats[i, 16] = n_rr
                feats[i, 17] = np.clip(n_rr / loc20, 0.2, 3.5)
                feats[i, 18] = np.clip(n_rr / max(p_rr, 1e-3), 0.2, 4.5)
                # Classic PAC vs PVC discriminator: PVC complete pause ~= 1.0; PAC reset < 1.0!
                feats[i, 19] = np.clip((p_rr + n_rr) / (2.0 * loc20), 0.3, 2.5)

        out[order] = feats.astype(np.float32)

    return out


def fit_rr_scaler(rr_train: np.ndarray) -> dict:
    if rr_train.shape[1] == 0:
        return {"dim": 0}
    med = np.median(rr_train, axis=0).astype(np.float32)
    # Robust scaling using IQR fallback to std so extreme pauses don't squish normal range
    q75, q25 = np.percentile(rr_train, [75, 25], axis=0)
    iqr = (q75 - q25) / 1.349
    std = rr_train.std(axis=0)
    scale = np.where(iqr > 1e-4, iqr, np.maximum(std, 1e-4)).astype(np.float32)
    return {"dim": int(rr_train.shape[1]), "center": med, "scale": scale}


def apply_rr_scaler(rr: np.ndarray, state: dict, clip_val: float = 8.0) -> np.ndarray:
    if state["dim"] == 0:
        return rr
    z = (rr - state["center"][None, :]) / state["scale"][None, :]
    return np.clip(z, -clip_val, clip_val).astype(np.float32)


def _augment_wave_subset(
    X: np.ndarray, rr: np.ndarray, mode: str, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Generate physics-valid augmented ECG copies of `(M, 2, 324)` and `(M, D)`."""
    m, c, L = X.shape
    out_x = X.copy()
    out_rr = rr.copy()
    if m == 0 or mode == "none":
        return out_x, out_rr

    if mode == "light":
        gain = rng.uniform(0.92, 1.08, size=(m, c, 1)).astype(np.float32)
        noise = rng.normal(0.0, 0.015, size=out_x.shape).astype(np.float32)
        out_x = out_x * gain + noise
        if out_rr.shape[1] > 0:
            out_rr = out_rr + rng.normal(0.0, 0.02, size=out_rr.shape).astype(np.float32)
        return out_x, out_rr

    if mode == "ecg_full":
        # 1. Small R-peak temporal alignment jitter (±4 samples = ±11.1 ms @ 360 Hz)
        shifts = rng.integers(-4, 5, size=m)
        for i, sh in enumerate(shifts):
            if sh > 0:
                out_x[i, :, sh:] = X[i, :, :-sh]
                out_x[i, :, :sh] = X[i, :, :1]
            elif sh < 0:
                out_x[i, :, :sh] = X[i, :, -sh:]
                out_x[i, :, sh:] = X[i, :, -1:]
        # 2. Per-lead realistic electrode gain variation (±12%)
        gain = rng.uniform(0.88, 1.12, size=(m, c, 1)).astype(np.float32)
        out_x *= gain
        # 3. Mild low-frequency baseline wander residual (0.15–0.45 Hz)
        t = np.linspace(0.0, L / SAMPLING_RATE, L, dtype=np.float32)
        freq = rng.uniform(0.15, 0.45, size=(m, c, 1)).astype(np.float32)
        phase = rng.uniform(0.0, 2.0 * math.pi, size=(m, c, 1)).astype(np.float32)
        sig_scale = np.maximum(out_x.std(axis=-1, keepdims=True), 1e-4)
        amp = rng.uniform(0.0, 0.05, size=(m, c, 1)).astype(np.float32) * sig_scale
        out_x += amp * np.sin(2.0 * math.pi * freq * t[None, None, :] + phase)
        # 4. Mild EMG/sensor Gaussian noise proportional to signal std
        noise = rng.normal(0.0, 0.018, size=out_x.shape).astype(np.float32) * sig_scale
        out_x += noise
        # 5. Subtle jitter on standardized RR features (preserves prematurity ordering)
        if out_rr.shape[1] > 0:
            out_rr = out_rr + rng.normal(0.0, 0.03, size=out_rr.shape).astype(np.float32)
        return out_x.astype(np.float32), out_rr.astype(np.float32)

    raise ValueError(f"Unknown aug_mode: {mode}")


def build_shared_augmented_train(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    rr_tr: np.ndarray,
    num_classes: int,
    aug_mode: str = "none",
    minority_aug_factor: int = 0,
    max_extra_total: int = 8000,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create one deterministic augmented training set shared by ALL models (ML & DL).

    When `minority_aug_factor > 0`, synthesizes extra physics-valid copies of minority
    classes (especially `S` in 3-class, capped at `max_extra_total` so RBF-SVM dual
    training remains practical on CPU). Original clean training beats are always kept.
    """
    if aug_mode == "none" and minority_aug_factor <= 0:
        return X_tr, y_tr, rr_tr

    rng = np.random.default_rng(seed + 42013)
    xs = [X_tr]
    ys = [y_tr]
    rrs = [rr_tr]

    counts = np.bincount(y_tr, minlength=num_classes)
    maj = int(counts.max())

    if minority_aug_factor > 0 and aug_mode != "none":
        # Prioritize rarest classes (e.g., S gets full factor, V gets modest expansion)
        extra_budget = max_extra_total
        cls_order = np.argsort(counts)  # smallest class first (S before V)
        for c in cls_order:
            cnt = int(counts[c])
            if cnt == 0 or cnt >= maj * 0.5 or extra_budget <= 0:
                continue
            target_extra = min(cnt * minority_aug_factor, int(maj * 0.25) - cnt, extra_budget)
            if target_extra <= 0:
                continue
            idx = np.where(y_tr == c)[0]
            chosen = rng.choice(idx, size=target_extra, replace=True)
            ax, ar = _augment_wave_subset(X_tr[chosen], rr_tr[chosen], aug_mode, rng)
            xs.append(ax)
            ys.append(np.full(target_extra, c, dtype=np.int64))
            rrs.append(ar)
            extra_budget -= target_extra

    X_out = np.concatenate(xs, axis=0).astype(np.float32)
    y_out = np.concatenate(ys, axis=0).astype(np.int64)
    rr_out = np.concatenate(rrs, axis=0).astype(np.float32)
    perm = rng.permutation(len(y_out))
    return X_out[perm], y_out[perm], rr_out[perm]


# ------------------------------------------------------------------
# Shared Imbalance-Aware PyTorch Loss Functions
# ------------------------------------------------------------------
class MultiClassFocalLoss(nn.Module):
    def __init__(self, alpha: torch.Tensor | None = None, gamma: float = 2.0) -> None:
        super().__init__()
        self.register_buffer("alpha", alpha if alpha is not None else None)
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_p = F.log_softmax(logits, dim=1)
        p = log_p.exp()
        log_pt = log_p.gather(1, targets.unsqueeze(1)).squeeze(1)
        pt = p.gather(1, targets.unsqueeze(1)).squeeze(1)
        loss = -((1.0 - pt).clamp(min=0.0) ** self.gamma) * log_pt
        if self.alpha is not None:
            loss = loss * self.alpha[targets]
        return loss.mean()


class LogitAdjustedCELoss(nn.Module):
    """Menon et al. (ICLR 2021) Logit-Adjusted Cross-Entropy: CE(z + tau*log(pi), y).

    Fisher-consistent for balanced error while preserving smooth probability
    calibration (far less gradient variance than w_S = 38.81 inverse CE!).
    """

    def __init__(self, class_priors: np.ndarray, tau: float = 0.6) -> None:
        super().__init__()
        priors = np.maximum(np.asarray(class_priors, dtype=np.float64), 1e-8)
        priors = priors / priors.sum()
        adj = torch.tensor(tau * np.log(priors), dtype=torch.float32)
        self.register_buffer("logit_adj", adj)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(logits + self.logit_adj.unsqueeze(0), targets)


def compute_weights_array(y_tr: np.ndarray, num_classes: int, mode: str) -> np.ndarray:
    """Compute per-class scalar weights for classical sample_weight or DL loss."""
    counts = np.bincount(y_tr, minlength=num_classes).astype(np.float64)
    n = float(len(y_tr))
    if mode in ("none", "ce_none"):
        return np.ones(num_classes, dtype=np.float64)
    inv = n / (num_classes * np.maximum(counts, 1.0))
    if mode in ("inverse", "ce_inverse"):
        return inv
    if mode in ("sqrt", "ce_sqrt", "focal_sqrt", "label_smooth_sqrt"):
        w = np.sqrt(inv)
        return w / w.mean()
    if mode == "cb_focal":
        beta = 0.9999
        eff = 1.0 - np.power(beta, np.maximum(counts, 1.0))
        w = (1.0 - beta) / np.maximum(eff, 1e-8)
        return w / w.mean()
    if mode == "logit_adjusted":
        # Classical analogue: dampened power-0.6 inverse weighting matching tau=0.6 prior shift
        w = np.power(inv, 0.6)
        return w / w.mean()
    raise ValueError(f"Unknown weight/loss mode: {mode}")


def build_fair_pytorch_loss(
    loss_mode: str, y_tr: np.ndarray, num_classes: int, tau: float = 0.6
) -> nn.Module:
    counts = np.bincount(y_tr, minlength=num_classes).astype(np.float64)
    if loss_mode == "ce_none":
        return nn.CrossEntropyLoss()
    if loss_mode == "ce_sqrt":
        w = torch.tensor(compute_weights_array(y_tr, num_classes, "ce_sqrt"), dtype=torch.float32)
        return nn.CrossEntropyLoss(weight=w)
    if loss_mode == "ce_inverse":
        w = torch.tensor(compute_weights_array(y_tr, num_classes, "ce_inverse"), dtype=torch.float32)
        return nn.CrossEntropyLoss(weight=w)
    if loss_mode == "label_smooth_sqrt":
        w = torch.tensor(compute_weights_array(y_tr, num_classes, "ce_sqrt"), dtype=torch.float32)
        return nn.CrossEntropyLoss(weight=w, label_smoothing=0.05)
    if loss_mode == "focal_sqrt":
        alpha = torch.tensor(compute_weights_array(y_tr, num_classes, "focal_sqrt"), dtype=torch.float32)
        return MultiClassFocalLoss(alpha=alpha, gamma=2.0)
    if loss_mode == "cb_focal":
        alpha = torch.tensor(compute_weights_array(y_tr, num_classes, "cb_focal"), dtype=torch.float32)
        return MultiClassFocalLoss(alpha=alpha, gamma=2.0)
    if loss_mode == "logit_adjusted":
        return LogitAdjustedCELoss(class_priors=counts, tau=tau)
    raise ValueError(f"Unknown loss_mode: {loss_mode}")


# ------------------------------------------------------------------
# Shared Fair RR-Fusion Projection Wrapper for ALL PyTorch Backbones
# ------------------------------------------------------------------
class RRFusionNet(nn.Module):
    """Wraps any repository backbone accepting `(x, rr)` with an IDENTICAL RR encoder.

    Prevents 10–14 scalar RR descriptors from being drowned out by 64–256 waveform
    feature channels, while keeping every underlying `models/*.py` architecture
    100% untouched and backward-compatible when `rr_dim == 0`.
    """

    def __init__(
        self,
        backbone: nn.Module,
        rr_dim: int,
        rr_embed_dim: int = 32,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.rr_dim = rr_dim
        self.rr_embed_dim = rr_embed_dim
        if rr_dim > 0 and rr_embed_dim > 0:
            self.rr_proj = nn.Sequential(
                nn.Linear(rr_dim, rr_embed_dim),
                nn.LayerNorm(rr_embed_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
        else:
            self.rr_proj = None

    def forward(self, x: torch.Tensor, rr: torch.Tensor | None = None) -> torch.Tensor:
        if self.rr_dim > 0 and rr is not None:
            rr_in = self.rr_proj(rr) if self.rr_proj is not None else rr
            return self.backbone(x, rr_in)
        return self.backbone(x)


def concat_classical_features(
    X_norm_3d: np.ndarray, rr_scaled: np.ndarray, rr_balance_alpha: float = 0.5
) -> np.ndarray:
    """Flatten `(N, 2, 324)` and concatenate balanced RR features for classical ML.

    In RBF-SVM's Euclidean kernel `exp(-gamma * ||x - y||^2)`, 10 raw RR scalars
    alongside 648 waveform samples represent only `10 / 658 = 1.5%` of total squared
    distance. Scaling RR by `sqrt((648 / rr_dim)) * rr_balance_alpha` (alpha=0.5 ->
    RR accounts for ~20% of expected kernel variance) fixes feature-count drowning
    fairly for RBF-SVM and MLP without altering decision-tree splits for Random Forest!
    """
    flat = X_norm_3d.reshape(len(X_norm_3d), -1).astype(np.float32)
    if rr_scaled.shape[1] == 0:
        return flat
    if rr_balance_alpha > 0.0:
        scale = math.sqrt(flat.shape[1] / float(rr_scaled.shape[1])) * rr_balance_alpha
        rr_w = (rr_scaled * np.float32(scale)).astype(np.float32)
    else:
        rr_w = rr_scaled.astype(np.float32)
    return np.concatenate([flat, rr_w], axis=1).astype(np.float32)


def make_stratified_record_folds(
    record_ids: np.ndarray, y: np.ndarray, n_folds: int = 5
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Greedy record-wise stratified K-fold strictly inside DS1 (zero patient overlap).

    Distributes minority `S`-class and `V`-class beats as evenly as possible across
    the `n_folds` disjoint record groups so every fold trains on ~80% of DS1 `S` beats
    and ALL 900 DS1 `S` beats contribute to both training and OOF calibration!
    """
    rec_arr = np.asarray(record_ids).astype(str)
    unique_recs = sorted(np.unique(rec_arr).tolist())
    k = min(n_folds, len(unique_recs))
    counts = {r: np.bincount(y[rec_arr == r], minlength=3).astype(np.float64) for r in unique_recs}
    # Sort records descending by minority S count, then V count, then total beats
    ordered_recs = sorted(unique_recs, key=lambda r: (counts[r][1], counts[r][2], counts[r][0]), reverse=True)

    fold_recs: list[list[str]] = [[] for _ in range(k)]
    fold_totals = [np.zeros(3, dtype=np.float64) for _ in range(k)]
    total = np.maximum(np.bincount(y, minlength=3).astype(np.float64), 1.0)
    target = total / k

    for r in ordered_recs:
        c = counts[r]
        best_f, best_score = 0, float("inf")
        for f in range(k):
            # Penalize over-filling S (weight 4.0), V (weight 2.0), N (weight 1.0), and record count
            cand = fold_totals[f] + c
            sc = (
                4.0 * ((cand[1] - target[1]) / max(target[1], 1.0)) ** 2
                + 2.0 * ((cand[2] - target[2]) / max(target[2], 1.0)) ** 2
                + 1.0 * ((cand[0] - target[0]) / max(target[0], 1.0)) ** 2
                + 0.25 * (len(fold_recs[f]) ** 2)
            )
            if sc < best_score:
                best_score, best_f = sc, f
        fold_recs[best_f].append(r)
        fold_totals[best_f] += c

    folds = []
    for f in range(k):
        va_mask = np.isin(rec_arr, fold_recs[f])
        tr_mask = ~va_mask
        assert tr_mask.any() and va_mask.any()
        folds.append((np.where(tr_mask)[0], np.where(va_mask)[0]))
    return folds
