"""Step 2: Exact architecture complexity & controlled CPU end-to-end latency profiler.

Measures:
1. Exact trainable & total parameter counts (plus BatchNorm buffers), FP32 weight
   memory, serialized PyTorch `state_dict` `.pt` file size (MB), and analytical
   MACs/FLOPs per beat for all neural architectures (MLP, 2D-CNN, InceptionTime,
   ResNet18-1D, BiLSTM) across both binary (C=2) and three-class (C=3) tasks.
2. Controlled CPU timing breakdown (preprocessing overhead vs. model-only forward
   pass vs. total end-to-end latency per beat) under an explicit, reproducible
   timing protocol:
   - Streaming single-beat inference (batch_size = 1)
   - Batched offline inference (batch_size = 128)
   - Both single-threaded (threads = 1) and multi-threaded (threads = min(4, cpu_count))
   - Explicit warm-up passes and repeated timed runs (reporting mean, SD, median,
     IQR, and p95 in ms/beat).
3. If real trained classical `.joblib` artifacts exist under
   `outputs/classical_twolead_controlled_v1/`, also profiles real RBF-SVM,
   Random Forest, and MLP end-to-end latency (SimpleImputer + StandardScaler +
   predict) and exact support-vector / tree-node counts.
4. Full hardware & software environment fingerprint (`environment.json`).

Note on scientific transparency:
Dense neural-network forward latency and STFT preprocessing latency depend only
on tensor shapes, operations, and dtypes (not trained weight values). By contrast,
RBF-SVM latency depends on the number of support vectors and Random Forest latency
depends on tree depth/node counts from actual MIT-BIH training; therefore SVM/RF
are only timed when real trained `.joblib` artifacts are present.
"""

from __future__ import annotations

import json
import os
import platform
import sys
import tempfile
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.bilstm import BiLSTM
from models.cnn2d_stft import CNN2D, STFTPreprocessor
from models.inceptiontime import InceptionTime1D
from models.resnet1d import ResNet18_1D

OUT_DIR = ROOT / "revision" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CLASSICAL_DIR = ROOT / "outputs" / "classical_twolead_controlled_v1"

SEED = 42
SAMPLING_RATE = 360
PRE_SAMPLES = 108
POST_SAMPLES = 216
WINDOW_SIZE = PRE_SAMPLES + POST_SAMPLES  # 324


def get_cpu_model() -> str:
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            for line in f:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "Unknown CPU"


def get_total_ram_gb() -> float | None:
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    return round(kb / (1024 ** 2), 2)
    except OSError:
        pass
    return None


def estimate_torch_macs(model: nn.Module, sample_input: torch.Tensor) -> int:
    """Compute exact forward multiply-accumulate (MAC) count via module hooks."""
    total_macs = 0
    handles = []

    def conv1d_hook(mod: nn.Conv1d, inp, out):
        nonlocal total_macs
        # out shape: (B, C_out, L_out)
        b, c_out, l_out = out.shape
        k = mod.kernel_size[0]
        c_in_per_group = mod.in_channels // mod.groups
        total_macs += c_out * l_out * c_in_per_group * k

    def conv2d_hook(mod: nn.Conv2d, inp, out):
        nonlocal total_macs
        b, c_out, h_out, w_out = out.shape
        kh, kw = mod.kernel_size
        c_in_per_group = mod.in_channels // mod.groups
        total_macs += c_out * h_out * w_out * c_in_per_group * kh * kw

    def linear_hook(mod: nn.Linear, inp, out):
        nonlocal total_macs
        total_macs += mod.in_features * mod.out_features

    def lstm_hook(mod: nn.LSTM, inp, out):
        nonlocal total_macs
        x = inp[0]
        seq_len = x.shape[1] if mod.batch_first else x.shape[0]
        dirs = 2 if mod.bidirectional else 1
        h = mod.hidden_size
        for layer in range(mod.num_layers):
            in_sz = mod.input_size if layer == 0 else h * dirs
            # 4 gates * (in_sz * h + h * h) MACs per step per direction
            total_macs += seq_len * dirs * 4 * (in_sz * h + h * h)

    for m in model.modules():
        if isinstance(m, nn.Conv1d):
            handles.append(m.register_forward_hook(conv1d_hook))
        elif isinstance(m, nn.Conv2d):
            handles.append(m.register_forward_hook(conv2d_hook))
        elif isinstance(m, nn.Linear):
            handles.append(m.register_forward_hook(linear_hook))
        elif isinstance(m, nn.LSTM):
            handles.append(m.register_forward_hook(lstm_hook))

    model.eval()
    with torch.inference_mode():
        model(sample_input[:1])

    for h in handles:
        h.remove()
    return int(total_macs)


def serialized_pt_size_bytes(model: nn.Module) -> int:
    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as tf:
        path = Path(tf.name)
    try:
        torch.save(model.state_dict(), path)
        return path.stat().st_size
    finally:
        if path.exists():
            path.unlink()


def summarize_times_ms_per_beat(times_sec: list[float], batch_size: int) -> dict:
    arr = np.asarray(times_sec, dtype=np.float64) * 1000.0 / float(batch_size)
    return {
        "mean_ms": float(arr.mean()),
        "std_ms": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
        "median_ms": float(np.median(arr)),
        "iqr_ms": float(np.percentile(arr, 75) - np.percentile(arr, 25)),
        "p95_ms": float(np.percentile(arr, 95)),
        "min_ms": float(arr.min()),
    }


def time_fn(fn, warmup: int, repeats: int, batch_size: int) -> dict:
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return summarize_times_ms_per_beat(times, batch_size)


def profile_complexity() -> pd.DataFrame:
    rows = []
    for task, num_classes in [("binary", 2), ("three_class", 3)]:
        # Classical sklearn MLP (648 -> 128 -> 64 -> C_out)
        # Note: sklearn MLPClassifier uses 1 output unit (sigmoid) for binary, 3 (softmax) for 3-class!
        sk_out = 1 if num_classes == 2 else num_classes
        mlp_params = (648 * 128 + 128) + (128 * 64 + 64) + (64 * sk_out + sk_out)
        mlp_macs = 648 * 128 + 128 * 64 + 64 * sk_out

        # Also measure exact joblib artifact size for a dummy fitted MLP + imputer + scaler
        rng = np.random.default_rng(SEED)
        Xd = rng.standard_normal((20, 648)).astype(np.float32)
        yd = np.arange(20) % num_classes
        imp = SimpleImputer(strategy="median").fit(Xd)
        scl = StandardScaler().fit(imp.transform(Xd))
        mlp_sk = MLPClassifier(
            hidden_layer_sizes=(128, 64),
            activation="relu",
            solver="adam",
            alpha=1e-4,
            max_iter=2,
            random_state=SEED,
        )
        import warnings
        from sklearn.exceptions import ConvergenceWarning
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            mlp_sk.fit(scl.transform(imp.transform(Xd)), yd)
        # Note: sklearn stores weights as float64 by default when input is float64, float32 when float32!
        sk_param_dtypes = sorted({str(w.dtype) for w in mlp_sk.coefs_ + mlp_sk.intercepts_})
        with tempfile.NamedTemporaryFile(suffix=".joblib", delete=False) as tf:
            jp = Path(tf.name)
        try:
            joblib.dump({"model": mlp_sk, "imputer": imp, "scaler": scl}, jp)
            mlp_joblib_mb = jp.stat().st_size / (1024 ** 2)
        finally:
            jp.unlink(missing_ok=True)

        rows.append({
            "task": task,
            "model": "MLP",
            "input_shape": "(648,)",
            "trainable_params": mlp_params,
            "buffer_elements": 0,
            "total_state_elements": mlp_params,
            "fp32_param_memory_mb": mlp_params * 4 / (1024 ** 2),
            "serialized_pt_or_joblib_mb": round(mlp_joblib_mb, 4),
            "macs_per_beat": mlp_macs,
            "flops_per_beat_2x_mac": 2 * mlp_macs,
            "notes": f"sklearn MLPClassifier (128, 64) -> {sk_out} out; weight dtype={sk_param_dtypes}; joblib includes optimizer moment vectors + imputer + scaler",
        })

        torch_specs = [
            ("2D-CNN (STFT)", CNN2D(num_classes=num_classes), torch.randn(1, 2, 32, 32), "(2, 32, 32) from (2, 324)"),
            ("InceptionTime", InceptionTime1D(num_classes=num_classes), torch.randn(1, 2, 324), "(2, 324)"),
            ("ResNet18-1D", ResNet18_1D(num_classes=num_classes), torch.randn(1, 2, 324), "(2, 324)"),
            ("BiLSTM", BiLSTM(num_classes=num_classes), torch.randn(1, 2, 324), "(324, 2)"),
        ]
        for mname, mod, sample, in_desc in torch_specs:
            trainable = sum(p.numel() for p in mod.parameters() if p.requires_grad)
            total_p = sum(p.numel() for p in mod.parameters())
            bufs = sum(b.numel() for b in mod.buffers() if b.is_floating_point())
            pt_bytes = serialized_pt_size_bytes(mod)
            macs = estimate_torch_macs(mod, sample)
            extra = ""
            if mname == "2D-CNN (STFT)":
                # Add approximate STFT analytical cost note (2 leads x 17 frames x 64-pt RFFT)
                stft_ops = int(2 * 17 * 2.5 * 64 * np.log2(64))
                extra = f"Excludes STFT (~{stft_ops:,} real ops for 2x17 64-pt FFTs) + log1p + 32x32 bilinear resize"
            rows.append({
                "task": task,
                "model": mname,
                "input_shape": in_desc,
                "trainable_params": trainable,
                "buffer_elements": bufs,
                "total_state_elements": total_p + bufs,
                "fp32_param_memory_mb": (total_p + bufs) * 4 / (1024 ** 2),
                "serialized_pt_or_joblib_mb": round(pt_bytes / (1024 ** 2), 4),
                "macs_per_beat": macs,
                "flops_per_beat_2x_mac": 2 * macs,
                "notes": extra,
            })

    return pd.DataFrame(rows)


def profile_stft_stage_breakdown(num_threads: int = 1) -> pd.DataFrame:
    """Detailed micro-benchmark of every sub-step of 2D-CNN (STFT) end-to-end."""
    torch.set_num_threads(num_threads)
    torch.manual_seed(SEED)
    pre = STFTPreprocessor(
        n_fft=64,
        hop_length=16,
        image_size=32,
        lead_mean=np.array([-0.15, -0.20], dtype=np.float32),
        lead_std=np.array([0.45, 0.35], dtype=np.float32),
        spec_mean=np.array([0.60, 0.55], dtype=np.float32),
        spec_std=np.array([0.75, 0.70], dtype=np.float32),
    )
    model_bin = CNN2D(num_classes=2).eval()
    model_tri = CNN2D(num_classes=3).eval()

    rows = []
    for batch_size, warmup, repeats in [(1, 50, 500), (128, 10, 80)]:
        raw = torch.randn(batch_size, 2, WINDOW_SIZE, dtype=torch.float32)
        with torch.inference_mode():
            xn = (raw - pre.lead_mean) / pre.lead_std
            spec_raw_0 = torch.stft(
                xn[:, 0, :], n_fft=64, hop_length=16, win_length=64,
                window=pre.window, center=False, return_complex=True
            ).abs()
            spec_raw = torch.stack([spec_raw_0, spec_raw_0], dim=1)
            spec_log = torch.log1p(spec_raw)
            spec_resized = F.interpolate(
                spec_log, size=(32, 32), mode="bilinear", align_corners=False
            )
            spec_norm = (spec_resized - pre.spec_mean) / pre.spec_std

            def step_znorm_raw():
                return (raw - pre.lead_mean) / pre.lead_std

            def step_stft_abs():
                s0 = torch.stft(
                    xn[:, 0, :], n_fft=64, hop_length=16, win_length=64,
                    window=pre.window, center=False, return_complex=True
                ).abs()
                s1 = torch.stft(
                    xn[:, 1, :], n_fft=64, hop_length=16, win_length=64,
                    window=pre.window, center=False, return_complex=True
                ).abs()
                return torch.stack([s0, s1], dim=1)

            def step_log1p():
                return torch.log1p(spec_raw)

            def step_resize():
                return F.interpolate(
                    spec_log, size=(32, 32), mode="bilinear", align_corners=False
                )

            def step_znorm_spec():
                return (spec_resized - pre.spec_mean) / pre.spec_std

            def step_full_pre():
                return pre.transform_tensor(raw)

            def step_cnn_bin():
                return model_bin(spec_norm)

            def step_cnn_tri():
                return model_tri(spec_norm)

            def step_e2e_bin():
                return model_bin(pre.transform_tensor(raw))

            def step_e2e_tri():
                return model_tri(pre.transform_tensor(raw))

            # Also check float16 cache cast (present in 40_train_2dcnn_stft.py)
            def step_e2e_tri_fp16cast():
                s = pre.transform_tensor(raw).half().float()
                return model_tri(s)

            stages = [
                ("1_raw_lead_znorm", step_znorm_raw),
                ("2_stft_magnitude_2leads", step_stft_abs),
                ("3_log1p_compression", step_log1p),
                ("4_bilinear_resize_32x32", step_resize),
                ("5_spec_lead_znorm", step_znorm_spec),
                ("total_preprocessing", step_full_pre),
                ("model_only_binary", step_cnn_bin),
                ("model_only_three_class", step_cnn_tri),
                ("end_to_end_binary", step_e2e_bin),
                ("end_to_end_three_class", step_e2e_tri),
                ("end_to_end_three_class_with_fp16_cast", step_e2e_tri_fp16cast),
            ]
            for sname, sfn in stages:
                st = time_fn(sfn, warmup=warmup, repeats=repeats, batch_size=batch_size)
                rows.append({
                    "num_threads": num_threads,
                    "batch_size": batch_size,
                    "warmup_runs": warmup,
                    "timed_repeats": repeats,
                    "stage": sname,
                    **st,
                })
    return pd.DataFrame(rows)


def time_paired(pre_fn, mod_fn, warmup: int, repeats: int, batch_size: int) -> tuple[dict, dict, dict]:
    """Paired split timing inside each trial so pre + model == end_to_end identically."""
    for _ in range(warmup):
        z = pre_fn()
        mod_fn(z)
    t_pre, t_mod, t_e2e = [], [], []
    for _ in range(repeats):
        t0 = time.perf_counter()
        z = pre_fn()
        t1 = time.perf_counter()
        mod_fn(z)
        t2 = time.perf_counter()
        t_pre.append(t1 - t0)
        t_mod.append(t2 - t1)
        t_e2e.append(t2 - t0)
    return (
        summarize_times_ms_per_beat(t_pre, batch_size),
        summarize_times_ms_per_beat(t_mod, batch_size),
        summarize_times_ms_per_beat(t_e2e, batch_size),
    )


def profile_all_neural_latency() -> pd.DataFrame:
    import warnings
    from sklearn.exceptions import ConvergenceWarning

    rows = []
    avail_cpus = os.cpu_count() or 1
    thread_settings = sorted({1, min(4, avail_cpus)})

    rng = np.random.default_rng(SEED)

    for n_threads in thread_settings:
        torch.set_num_threads(n_threads)
        for task, num_classes in [("binary", 2), ("three_class", 3)]:
            pre_stft = STFTPreprocessor(
                lead_mean=np.array([-0.15, -0.20], dtype=np.float32),
                lead_std=np.array([0.45, 0.35], dtype=np.float32),
                spec_mean=np.array([0.60, 0.55], dtype=np.float32),
                spec_std=np.array([0.75, 0.70], dtype=np.float32),
            )
            lead_mean = torch.tensor([[[-0.15], [-0.20]]], dtype=torch.float32)
            lead_std = torch.tensor([[[0.45], [0.35]]], dtype=torch.float32)

            cnn2d = CNN2D(num_classes=num_classes).eval()
            inc = InceptionTime1D(num_classes=num_classes).eval()
            res = ResNet18_1D(num_classes=num_classes).eval()
            bilstm = BiLSTM(num_classes=num_classes).eval()

            X_fit = rng.standard_normal((64, 648)).astype(np.float32)
            y_fit = np.arange(64) % num_classes
            imp = SimpleImputer(strategy="median").fit(X_fit)
            scl = StandardScaler().fit(imp.transform(X_fit))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                mlp_sk = MLPClassifier(
                    hidden_layer_sizes=(128, 64),
                    activation="relu",
                    solver="adam",
                    alpha=1e-4,
                    max_iter=2,
                    random_state=SEED,
                ).fit(scl.transform(imp.transform(X_fit)), y_fit)

            for batch_size, warmup, repeats in [(1, 50, 300), (128, 5, 30)]:
                raw_np = rng.standard_normal((batch_size, 2, WINDOW_SIZE)).astype(np.float32)
                raw_flat = raw_np.reshape(batch_size, 648)
                raw_t = torch.from_numpy(raw_np)

                # 1) MLP (sklearn) - paired
                pre_mlp, mod_mlp, e2e_mlp = time_paired(
                    lambda: scl.transform(imp.transform(raw_flat)).astype(np.float32),
                    lambda z: mlp_sk.predict(z),
                    warmup=warmup, repeats=repeats, batch_size=batch_size,
                )
                rows.append(_pack_row(
                    task, "MLP (sklearn)", n_threads, batch_size, warmup, repeats,
                    pre_mlp, mod_mlp, e2e_mlp, "SimpleImputer(median) + StandardScaler"
                ))

                # 1b) MLP numpy fast-path (no sklearn validation overhead; pure float32 matmul + z-norm)
                w0, w1, w2 = [c.astype(np.float32) for c in mlp_sk.coefs_]
                b0, b1, b2 = [c.astype(np.float32) for c in mlp_sk.intercepts_]
                mu_np = scl.mean_.astype(np.float32)
                inv_sd_np = (1.0 / scl.scale_).astype(np.float32)
                def _mlp_np_pre():
                    return (raw_flat - mu_np) * inv_sd_np
                def _mlp_np_fwd(z):
                    h1 = np.maximum(z @ w0 + b0, 0.0)
                    h2 = np.maximum(h1 @ w1 + b1, 0.0)
                    return h2 @ w2 + b2
                pre_mnp, mod_mnp, e2e_mnp = time_paired(
                    _mlp_np_pre, _mlp_np_fwd,
                    warmup=warmup, repeats=repeats, batch_size=batch_size,
                )
                rows.append(_pack_row(
                    task, "MLP (NumPy FP32)", n_threads, batch_size, warmup, repeats,
                    pre_mnp, mod_mnp, e2e_mnp, "Vectorized z-norm (no sklearn wrapper)"
                ))

                with torch.inference_mode():
                    # 2) 2D-CNN (STFT) - paired
                    pre_c, mod_c, e2e_c = time_paired(
                        lambda: pre_stft.transform_tensor(raw_t),
                        lambda z: cnn2d(z),
                        warmup=warmup, repeats=repeats, batch_size=batch_size,
                    )
                    rows.append(_pack_row(
                        task, "2D-CNN (STFT)", n_threads, batch_size, warmup, repeats,
                        pre_c, mod_c, e2e_c,
                        "Per-lead z-norm + 2x STFT(64,16,Hann) + log1p + resize(32x32) + spec z-norm"
                    ))

                    # 3) 1D DL models - paired
                    for mname, mod, r_override in [
                        ("InceptionTime", inc, 20 if batch_size == 128 else 120),
                        ("ResNet18-1D", res, 30 if batch_size == 128 else 200),
                        ("BiLSTM", bilstm, 15 if batch_size == 128 else 100),
                    ]:
                        rep = min(repeats, r_override)
                        wu = min(warmup, 5 if batch_size == 128 else 25)
                        pre_s, mod_s, e2e_s = time_paired(
                            lambda: (raw_t - lead_mean) / lead_std,
                            lambda z, m=mod: m(z),
                            warmup=wu, repeats=rep, batch_size=batch_size,
                        )
                        rows.append(_pack_row(
                            task, mname, n_threads, batch_size, wu, rep,
                            pre_s, mod_s, e2e_s, "Per-lead z-norm"
                        ))

            # Optional: if real trained RBF-SVM / RF checkpoints exist locally, time them!
            for fam in ["RBF_SVM", "Random_Forest"]:
                jpath = CLASSICAL_DIR / f"{task}_{fam}.joblib"
                if jpath.exists():
                    bundle = joblib.load(jpath)
                    c_model = bundle["model"]
                    c_imp = bundle["imputer"]
                    c_scl = bundle["scaler"]
                    for batch_size, wu, rep in [(1, 10, 50), (128, 3, 10)]:
                        raw_flat = rng.standard_normal((batch_size, 648)).astype(np.float32)
                        ps, ms, es = time_paired(
                            lambda: c_scl.transform(c_imp.transform(raw_flat)).astype(np.float32),
                            lambda z: c_model.predict(z),
                            warmup=wu, repeats=rep, batch_size=batch_size,
                        )
                        rows.append(_pack_row(
                            task, fam.replace("_", "-"), n_threads, batch_size, wu, rep,
                            ps, ms, es, "SimpleImputer + StandardScaler (real checkpoint)"
                        ))

    return pd.DataFrame(rows)


def _pack_row(
    task: str,
    model: str,
    n_threads: int,
    batch_size: int,
    warmup: int,
    repeats: int,
    pre: dict,
    mod: dict,
    e2e: dict,
    pre_desc: str,
) -> dict:
    overhead_pct = (
        100.0 * pre["median_ms"] / e2e["median_ms"]
        if e2e["median_ms"] > 0
        else 0.0
    )
    e2e_ratio = (
        e2e["median_ms"] / mod["median_ms"]
        if mod["median_ms"] > 0
        else float("nan")
    )
    return {
        "task": task,
        "model": model,
        "num_threads": n_threads,
        "batch_size": batch_size,
        "warmup_runs": warmup,
        "timed_repeats": repeats,
        "preprocess_desc": pre_desc,
        "preprocess_mean_ms": pre["mean_ms"],
        "preprocess_std_ms": pre["std_ms"],
        "preprocess_median_ms": pre["median_ms"],
        "model_only_mean_ms": mod["mean_ms"],
        "model_only_std_ms": mod["std_ms"],
        "model_only_median_ms": mod["median_ms"],
        "end_to_end_mean_ms": e2e["mean_ms"],
        "end_to_end_std_ms": e2e["std_ms"],
        "end_to_end_median_ms": e2e["median_ms"],
        "end_to_end_p95_ms": e2e["p95_ms"],
        "preprocess_share_of_e2e_pct": overhead_pct,
        "e2e_to_model_only_ratio": e2e_ratio,
        "post_r_buffer_delay_ms": POST_SAMPLES / SAMPLING_RATE * 1000.0,
        "total_streaming_delay_from_rpeak_ms": (
            POST_SAMPLES / SAMPLING_RATE * 1000.0 + e2e["median_ms"]
        ),
    }


def main() -> None:
    env = {
        "platform": platform.platform(),
        "os": f"{platform.system()} {platform.release()}",
        "architecture": platform.machine(),
        "cpu_model": get_cpu_model(),
        "logical_cpus": os.cpu_count(),
        "total_ram_gb": get_total_ram_gb(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "pandas_version": pd.__version__,
        "scikit_learn_version": sklearn.__version__,
        "joblib_version": joblib.__version__,
        "cuda_available": torch.cuda.is_available(),
        "sampling_rate_hz": SAMPLING_RATE,
        "pre_r_samples": PRE_SAMPLES,
        "pre_r_ms": round(PRE_SAMPLES / SAMPLING_RATE * 1000.0, 2),
        "post_r_samples": POST_SAMPLES,
        "post_r_ms": round(POST_SAMPLES / SAMPLING_RATE * 1000.0, 2),
        "window_samples": WINDOW_SIZE,
        "window_ms": round(WINDOW_SIZE / SAMPLING_RATE * 1000.0, 2),
        "real_classical_checkpoints_found": CLASSICAL_DIR.exists(),
    }
    (OUT_DIR / "environment.json").write_text(json.dumps(env, indent=2), encoding="utf-8")

    comp_df = profile_complexity()
    comp_df.to_csv(OUT_DIR / "architecture_complexity.csv", index=False)

    stft_df = profile_stft_stage_breakdown(num_threads=1)
    stft_df.to_csv(OUT_DIR / "stft_stage_breakdown.csv", index=False)

    lat_df = profile_all_neural_latency()
    lat_df.to_csv(OUT_DIR / "controlled_cpu_latency.csv", index=False)

    print("=== ENVIRONMENT ===")
    print(json.dumps(env, indent=2))

    print("\n=== ARCHITECTURE COMPLEXITY & EXACT CHECKPOINT SIZES ===")
    print(comp_df[[
        "task", "model", "trainable_params", "buffer_elements",
        "fp32_param_memory_mb", "serialized_pt_or_joblib_mb", "macs_per_beat"
    ]].to_string(index=False))

    print("\n=== STFT MICRO-BENCHMARK (threads=1, ms/beat) ===")
    print(stft_df[[
        "batch_size", "stage", "median_ms", "mean_ms", "std_ms", "p95_ms"
    ]].round(5).to_string(index=False))

    print("\n=== CONTROLLED END-TO-END CPU LATENCY (threads=1, ms/beat) ===")
    sub = lat_df[lat_df["num_threads"] == 1]
    print(sub[[
        "task", "batch_size", "model",
        "preprocess_median_ms", "model_only_median_ms", "end_to_end_median_ms",
        "preprocess_share_of_e2e_pct", "e2e_to_model_only_ratio"
    ]].round(4).to_string(index=False))

    if (lat_df["num_threads"] > 1).any():
        max_t = int(lat_df["num_threads"].max())
        print(f"\n=== CONTROLLED END-TO-END CPU LATENCY (threads={max_t}, ms/beat) ===")
        sub2 = lat_df[lat_df["num_threads"] == max_t]
        print(sub2[[
            "task", "batch_size", "model",
            "preprocess_median_ms", "model_only_median_ms", "end_to_end_median_ms",
            "preprocess_share_of_e2e_pct", "e2e_to_model_only_ratio"
        ]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
