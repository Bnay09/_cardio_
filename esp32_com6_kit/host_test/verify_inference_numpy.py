#!/usr/bin/env python3
"""Random-weight host regression: C kernels vs independent NumPy inference.

Tests both FP32 and INT8 paths of the 648-D MLP and four-block 2D-CNN, including
BN-free convolution/pooling/GAP and per-channel quantization. This catches
weight-layout, convolution-index, and dequantization errors that sparse smoke
tests cannot detect.

Usage (from esp32_com6_kit/):
    python host_test/verify_inference_numpy.py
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
#include <stdlib.h>
#include <string.h>
#include "ecg_kernels.h"

static float W1[128*648], b1[128], W2[64*128], b2[64], W3[3*64], b3[3];
static int8_t W1q[128*648], W2q[64*128], W3q[3*64];
static float W1s[128], W2s[64], W3s[3];
static float C1[16*2*9], cb1[16], C2[32*16*9], cb2[32];
static float C3[64*32*9], cb3[64], C4[64*64*9], cb4[64];
static float Cfc[3*64], cbfc[3];
static int8_t C1q[16*2*9], C2q[32*16*9], C3q[64*32*9], C4q[64*64*9], Cfcq[3*64];
static float C1s[16], C2s[32], C3s[64], C4s[64], Cfcs[3];
static float x[648], h1[128], h2[64], lm[3], lmq[3];
static int8_t xq[648], h1q[128], h2q[64];
static float spec[2048], ba[4096], bb[2048], lc[3], lcq[3];
static int8_t qin[2048], qa[4096], qb[2048];

static void rd(const char *dir, const char *name, void *p, size_t n, size_t sz) {
    char path[1024]; snprintf(path, sizeof(path), "%s/%s", dir, name);
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "missing %s\n", path); exit(2); }
    if (fread(p, sz, n, f) != n) { fprintf(stderr, "short %s\n", path); exit(2); }
    fclose(f);
}
#define RF(n,a) rd(dir,n,a,sizeof(a)/sizeof((a)[0]),sizeof((a)[0]))
#define RI(n,a) rd(dir,n,a,sizeof(a)/sizeof((a)[0]),sizeof((a)[0]))

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    const char *dir = argv[1];
    float a0,a1,a2,a3,a4;
    char path[1024]; snprintf(path, sizeof(path), "%s/scales.txt", dir);
    FILE *sf = fopen(path, "r");
    if (!sf || fscanf(sf, "%f %f %f %f %f", &a0,&a1,&a2,&a3,&a4) != 5) return 2;
    fclose(sf);
    RF("mlp_x.bin",x); RF("mlp_W1.bin",W1); RF("mlp_b1.bin",b1);
    RF("mlp_W2.bin",W2); RF("mlp_b2.bin",b2); RF("mlp_W3.bin",W3); RF("mlp_b3.bin",b3);
    RI("mlp_W1q.bin",W1q); RF("mlp_W1s.bin",W1s);
    RI("mlp_W2q.bin",W2q); RF("mlp_W2s.bin",W2s);
    RI("mlp_W3q.bin",W3q); RF("mlp_W3s.bin",W3s);
    RF("cnn_spec.bin",spec); RF("cnn_W1.bin",C1); RF("cnn_b1.bin",cb1);
    RF("cnn_W2.bin",C2); RF("cnn_b2.bin",cb2); RF("cnn_W3.bin",C3); RF("cnn_b3.bin",cb3);
    RF("cnn_W4.bin",C4); RF("cnn_b4.bin",cb4); RF("cnn_Wfc.bin",Cfc); RF("cnn_bfc.bin",cbfc);
    RI("cnn_W1q.bin",C1q); RF("cnn_W1s.bin",C1s);
    RI("cnn_W2q.bin",C2q); RF("cnn_W2s.bin",C2s);
    RI("cnn_W3q.bin",C3q); RF("cnn_W3s.bin",C3s);
    RI("cnn_W4q.bin",C4q); RF("cnn_W4s.bin",C4s);
    RI("cnn_Wfcq.bin",Cfcq); RF("cnn_Wfcs.bin",Cfcs);

    mlp_infer_fp32(x,W1,b1,W2,b2,W3,b3,3,h1,h2,lm);
    mlp_infer_int8(x,W1q,W1s,b1,a0,W2q,W2s,b2,a1,W3q,W3s,b3,a2,3,xq,h1q,h2q,lmq);
    cnn2d_infer_fp32(spec,C1,cb1,C2,cb2,C3,cb3,C4,cb4,Cfc,cbfc,3,ba,bb,lc);
    cnn2d_infer_int8(spec,C1q,C1s,cb1,a0,C2q,C2s,cb2,a1,C3q,C3s,cb3,a2,
                     C4q,C4s,cb4,a3,Cfcq,Cfcs,cbfc,a4,3,qin,qa,qb,lcq);
    float out[12]; memcpy(out,lm,sizeof(lm)); memcpy(out+3,lmq,sizeof(lmq));
    memcpy(out+6,lc,sizeof(lc)); memcpy(out+9,lcq,sizeof(lcq));
    snprintf(path, sizeof(path), "%s/out.bin", dir);
    FILE *of=fopen(path,"wb"); fwrite(out,sizeof(float),12,of); fclose(of);
    return 0;
}
"""


def quant(w):
    flat = w.reshape(w.shape[0], -1)
    s = np.maximum(np.max(np.abs(flat), axis=1), 1e-12) / 127.0
    q = np.clip(np.rint(flat / s[:, None]), -127, 127).astype(np.int8)
    return q.reshape(w.shape), s.astype(np.float32)


def qa(x, scale):
    return np.clip(np.rint(x / scale), -127, 127).astype(np.int8)


def conv_pool(x, w, b):
    pad = np.pad(x, ((0, 0), (1, 1), (1, 1)))
    win = np.lib.stride_tricks.sliding_window_view(pad, (3, 3), axis=(1, 2))
    y = np.empty((w.shape[0], x.shape[1], x.shape[2]), np.float32)
    for oc in range(w.shape[0]):
        y[oc] = np.einsum("chwkl,ckl->hw", win, w[oc], optimize=True) + b[oc]
    y = np.maximum(y, 0)
    return y.reshape(w.shape[0], x.shape[1] // 2, 2, x.shape[2] // 2, 2).max(axis=(2, 4))


def conv_nopool(x, w, b):
    pad = np.pad(x, ((0, 0), (1, 1), (1, 1)))
    win = np.lib.stride_tricks.sliding_window_view(pad, (3, 3), axis=(1, 2))
    y = np.empty((w.shape[0], x.shape[1], x.shape[2]), np.float32)
    for oc in range(w.shape[0]):
        y[oc] = np.einsum("chwkl,ckl->hw", win, w[oc], optimize=True) + b[oc]
    return np.maximum(y, 0)


def conv_pool_i8(x, xs, w, ws, b, out_s):
    pad = np.pad(x.astype(np.int32), ((0, 0), (1, 1), (1, 1)))
    win = np.lib.stride_tricks.sliding_window_view(pad, (3, 3), axis=(1, 2))
    y = np.empty((w.shape[0], x.shape[1], x.shape[2]), np.float32)
    for oc in range(w.shape[0]):
        acc = np.einsum("chwkl,ckl->hw", win, w[oc].astype(np.int32),
                        dtype=np.int32, optimize=True)
        y[oc] = acc.astype(np.float32) * (xs * ws[oc]) + b[oc]
    y = np.maximum(y, 0)
    y = y.reshape(w.shape[0], x.shape[1] // 2, 2, x.shape[2] // 2, 2).max(axis=(2, 4))
    return qa(y, out_s)


def conv_nopool_i8(x, xs, w, ws, b):
    pad = np.pad(x.astype(np.int32), ((0, 0), (1, 1), (1, 1)))
    win = np.lib.stride_tricks.sliding_window_view(pad, (3, 3), axis=(1, 2))
    y = np.empty((w.shape[0], x.shape[1], x.shape[2]), np.float32)
    for oc in range(w.shape[0]):
        acc = np.einsum("chwkl,ckl->hw", win, w[oc].astype(np.int32),
                        dtype=np.int32, optimize=True)
        y[oc] = acc.astype(np.float32) * (xs * ws[oc]) + b[oc]
    return np.maximum(y, 0)


def main() -> int:
    rng = np.random.default_rng(20261210)
    with tempfile.TemporaryDirectory(prefix="ecg_random_test_") as td:
        d = Path(td)
        src = d / "test.c"
        exe = d / "test"
        src.write_text(C_SRC)
        subprocess.run(["gcc", "-std=c11", "-O2", "-Wall", "-Wextra",
                        f"-I{COMMON}", str(src), "-o", str(exe), "-lm"], check=True)

        def save(name, a):
            np.asarray(a).tofile(d / name)

        # MLP random FP32 parameters.
        x = rng.normal(size=648).astype(np.float32)
        W1 = (rng.normal(size=(128, 648)) * 0.04).astype(np.float32)
        b1 = (rng.normal(size=128) * 0.01).astype(np.float32)
        W2 = (rng.normal(size=(64, 128)) * 0.08).astype(np.float32)
        b2 = (rng.normal(size=64) * 0.01).astype(np.float32)
        W3 = (rng.normal(size=(3, 64)) * 0.15).astype(np.float32)
        b3 = np.array([0.03, -0.02, 0.05], np.float32)
        h1f = np.maximum(W1 @ x + b1, 0)
        h2f = np.maximum(W2 @ h1f + b2, 0)
        lm = W3 @ h2f + b3
        W1q, W1s = quant(W1); W2q, W2s = quant(W2); W3q, W3s = quant(W3)
        a0 = max(float(np.max(np.abs(x))) / 127, 1e-12)
        a1 = max(float(np.max(h1f)) / 127, 1e-12)
        a2 = max(float(np.max(h2f)) / 127, 1e-12)

        # CNN random FP32 parameters and NumPy reference activations.
        spec = rng.normal(size=(2, 32, 32)).astype(np.float32)
        C1 = (rng.normal(size=(16, 2, 3, 3)) * 0.12).astype(np.float32)
        cb1 = (rng.normal(size=16) * 0.01).astype(np.float32)
        C2 = (rng.normal(size=(32, 16, 3, 3)) * 0.08).astype(np.float32)
        cb2 = (rng.normal(size=32) * 0.01).astype(np.float32)
        C3 = (rng.normal(size=(64, 32, 3, 3)) * 0.06).astype(np.float32)
        cb3 = (rng.normal(size=64) * 0.01).astype(np.float32)
        C4 = (rng.normal(size=(64, 64, 3, 3)) * 0.05).astype(np.float32)
        cb4 = (rng.normal(size=64) * 0.01).astype(np.float32)
        Cfc = (rng.normal(size=(3, 64)) * 0.12).astype(np.float32)
        cbfc = np.array([0.02, -0.03, 0.04], np.float32)
        p1 = conv_pool(spec, C1, cb1)
        p2 = conv_pool(p1, C2, cb2)
        p3 = conv_pool(p2, C3, cb3)
        r4 = conv_nopool(p3, C4, cb4)
        gap = r4.mean(axis=(1, 2))
        lc = Cfc @ gap + cbfc
        C1q, C1s = quant(C1); C2q, C2s = quant(C2)
        C3q, C3s = quant(C3); C4q, C4s = quant(C4); Cfcq, Cfcs = quant(Cfc)
        ia0 = max(float(np.max(np.abs(spec))) / 127, 1e-12)
        ia1 = max(float(np.max(p1)) / 127, 1e-12)
        ia2 = max(float(np.max(p2)) / 127, 1e-12)
        ia3 = max(float(np.max(p3)) / 127, 1e-12)
        ia4 = max(float(np.max(gap)) / 127, 1e-12)
        # The C driver takes one shared a0..a4 vector for both models.
        a0, a1, a2 = max(a0, ia0), max(a1, ia1), max(a2, ia2)
        a3, a4 = ia3, ia4
        xqi = qa(x, a0)
        h1qi = qa(np.maximum(
            (W1q.astype(np.int32) @ xqi.astype(np.int32)).astype(np.float32)
            * (a0 * W1s) + b1, 0), a1)
        h2qi = qa(np.maximum(
            (W2q.astype(np.int32) @ h1qi.astype(np.int32)).astype(np.float32)
            * (a1 * W2s) + b2, 0), a2)
        lmi = ((W3q.astype(np.int32) @ h2qi.astype(np.int32)).astype(np.float32)
               * (a2 * W3s) + b3)
        q1 = conv_pool_i8(qa(spec, a0), a0, C1q, C1s, cb1, a1)
        q2 = conv_pool_i8(q1, a1, C2q, C2s, cb2, a2)
        q3 = conv_pool_i8(q2, a2, C3q, C3s, cb3, a3)
        qr4 = conv_nopool_i8(q3, a3, C4q, C4s, cb4)
        qgap = qa(qr4.mean(axis=(1, 2)), a4)
        lci = ((Cfcq.astype(np.int32) @ qgap.astype(np.int32)).astype(np.float32)
               * (a4 * Cfcs) + cbfc)

        # Write all inputs and scales for the generic C driver.
        for name, arr in [
            ("mlp_x.bin", x), ("mlp_W1.bin", W1), ("mlp_b1.bin", b1),
            ("mlp_W2.bin", W2), ("mlp_b2.bin", b2), ("mlp_W3.bin", W3),
            ("mlp_b3.bin", b3), ("mlp_W1q.bin", W1q), ("mlp_W1s.bin", W1s),
            ("mlp_W2q.bin", W2q), ("mlp_W2s.bin", W2s),
            ("mlp_W3q.bin", W3q), ("mlp_W3s.bin", W3s),
            ("cnn_spec.bin", spec), ("cnn_W1.bin", C1), ("cnn_b1.bin", cb1),
            ("cnn_W2.bin", C2), ("cnn_b2.bin", cb2), ("cnn_W3.bin", C3),
            ("cnn_b3.bin", cb3), ("cnn_W4.bin", C4), ("cnn_b4.bin", cb4),
            ("cnn_Wfc.bin", Cfc), ("cnn_bfc.bin", cbfc),
            ("cnn_W1q.bin", C1q), ("cnn_W1s.bin", C1s),
            ("cnn_W2q.bin", C2q), ("cnn_W2s.bin", C2s),
            ("cnn_W3q.bin", C3q), ("cnn_W3s.bin", C3s),
            ("cnn_W4q.bin", C4q), ("cnn_W4s.bin", C4s),
            ("cnn_Wfcq.bin", Cfcq), ("cnn_Wfcs.bin", Cfcs),
        ]:
            save(name, arr)
        (d / "scales.txt").write_text(f"{a0} {a1} {a2} {a3} {a4}\n")
        subprocess.run([str(exe), str(d)], check=True)
        got = np.fromfile(d / "out.bin", dtype=np.float32)

    checks = [
        ("MLP FP32", got[0:3], lm, 2e-4),
        ("MLP INT8", got[3:6], lmi, 3e-4),
        ("CNN FP32", got[6:9], lc, 5e-4),
        ("CNN INT8", got[9:12], lci, 5e-4),
    ]
    failed = False
    for name, g, ref, tol in checks:
        err = float(np.max(np.abs(g - ref)))
        pred_g, pred_r = int(np.argmax(g)), int(np.argmax(ref))
        print(f"{name:10s} max_abs_err={err:.3g} pred={pred_g}/{pred_r}")
        if not np.all(np.isfinite(g)) or err > tol or pred_g != pred_r:
            failed = True
    if failed:
        print("RANDOM INFERENCE REGRESSION FAIL")
        return 1
    print("RANDOM INFERENCE REGRESSION PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
