#!/usr/bin/env python3
"""Host regression test: exact STFT preprocessing without PyTorch/ESP32.

Compiles ecg_kernels.h with gcc, feeds a deterministic two-lead 324-sample
beat, and compares the C output against a NumPy DFT implementation of
torch.stft(n_fft=64, hop=16, center=False, periodic Hann) + log1p +
bilinear(align_corners=False) 33x17 -> 32x32.

Usage (from esp32_com6_kit/):
    python host_test/verify_stft_numpy.py
"""
from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import numpy as np

KIT = Path(__file__).resolve().parents[1]
COMMON = KIT / "firmware" / "common"

C_SRC = r"""
#include <stdio.h>
#include <math.h>
#include "ecg_kernels.h"
int main(void) {
    StftLut64 lut; stft_init_lut64(&lut);
    static float raw[648], scratch[561], out[2048];
    for (int l = 0; l < 2; ++l) for (int n = 0; n < 324; ++n)
        raw[l*324+n] = 0.6f*sinf(2.0f*(float)M_PI*(3+l)*n/360.0f)
                     + 0.2f*cosf(2.0f*(float)M_PI*17.0f*n/360.0f)
                     + 0.01f*(n % 11);
    float lm[2]={0,0}, li[2]={1,1}, sm[2]={0,0}, si[2]={1,1};
    stft_preprocess_fp32(&lut, raw, lm, li, sm, si, scratch, out);
    fwrite(out, sizeof(float), 2048, stdout);
    return 0;
}
"""


def reference() -> np.ndarray:
    raw = np.empty((2, 324), np.float32)
    for lead in range(2):
        for n in range(324):
            raw[lead, n] = np.float32(
                0.6 * np.sin(2 * np.pi * (3 + lead) * n / 360)
                + 0.2 * np.cos(2 * np.pi * 17 * n / 360)
                + 0.01 * (n % 11)
            )
    hann = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(64) / 64)).astype(np.float32)
    leads = []
    for lead in range(2):
        frames = []
        for t in range(17):
            x = raw[lead, t * 16:t * 16 + 64] * hann
            frames.append(np.log1p(np.abs(np.fft.rfft(x, n=64)).astype(np.float32)))
        a = np.stack(frames, axis=1)  # 33 x 17
        out = np.empty((32, 32), np.float32)
        for y in range(32):
            fy = max(0.0, min(32.0, (y + 0.5) * (33.0 / 32.0) - 0.5))
            y0 = int(fy)
            y1 = min(y0 + 1, 32)
            wy = fy - y0
            for x in range(32):
                fx = max(0.0, min(16.0, (x + 0.5) * (17.0 / 32.0) - 0.5))
                x0 = int(fx)
                x1 = min(x0 + 1, 16)
                wx = fx - x0
                v0 = a[y0, x0] * (1 - wx) + a[y0, x1] * wx
                v1 = a[y1, x0] * (1 - wx) + a[y1, x1] * wx
                out[y, x] = v0 * (1 - wy) + v1 * wy
        leads.append(out)
    return np.stack(leads)


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="ecg_stft_test_") as td:
        td = Path(td)
        src = td / "stft_test.c"
        exe = td / "stft_test"
        src.write_text(C_SRC)
        subprocess.run(
            ["gcc", "-std=c11", "-O2", "-Wall", "-Wextra",
             f"-I{COMMON}", str(src), "-o", str(exe), "-lm"],
            check=True,
        )
        raw = subprocess.check_output([str(exe)])
        got = np.frombuffer(raw, dtype=np.float32).reshape(2, 32, 32)
    ref = reference()
    err = np.abs(got - ref)
    print(f"C vs NumPy STFT: max_abs_err={err.max():.3g}, mean_abs_err={err.mean():.3g}")
    if not np.all(np.isfinite(got)) or err.max() > 1e-4:
        print("STFT REGRESSION FAIL")
        return 1
    print("STFT REGRESSION PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
