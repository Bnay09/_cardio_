/*
 * Host-side numerical test for the INT8 paths in ecg_kernels.h.
 * Uses sparse exactly-representable weights so dequantized INT8 results must
 * match the FP32 kernels to floating-point tolerance. This catches activation
 * scale-factor errors (e.g. storing max instead of max/127) and indexing bugs.
 *
 * Build (from esp32_com6_kit/):
 *   gcc -std=c11 -O2 -Wall -Wextra -I../firmware/common \
 *       host_test/test_int8_kernels.c -o host_test/test_int8_kernels -lm
 */
#include <math.h>
#include <stdio.h>
#include <string.h>
#include "ecg_kernels.h"

static int fails = 0;

static void check_close(const char *name, float got, float expected, float tol) {
    float e = fabsf(got - expected);
    printf("%-28s got=% .8f expected=% .8f abs_err=%.3g\n", name, got, expected, e);
    if (!isfinite(got) || e > tol) fails++;
}

static void test_mlp_int8(void) {
    static float W1[128 * 648], b1[128], W2[64 * 128], b2[64], W3[3 * 64], b3[3];
    static int8_t W1q[128 * 648], W2q[64 * 128], W3q[3 * 64];
    static float W1s[128], W2s[64], W3s[3];
    float x[648] = {0}, h1[128], h2[64], logits_f[3], logits_q[3];
    int8_t xq[648], h1q[128], h2q[64];
    const float a0 = 1.0f / 127.0f, a1 = 0.5f / 127.0f, a2 = 0.125f / 127.0f;

    memset(W1, 0, sizeof(W1)); memset(b1, 0, sizeof(b1));
    memset(W2, 0, sizeof(W2)); memset(b2, 0, sizeof(b2));
    memset(W3, 0, sizeof(W3));
    b3[0] = 0.01f; b3[1] = 0.02f; b3[2] = 0.03f;
    W1[0] = 0.5f;
    W2[0] = 0.25f;
    W3[0] = 0.10f; W3[64] = 0.20f; W3[128] = -0.10f;
    x[0] = 1.0f;

    int pf = mlp_infer_fp32(x, W1, b1, W2, b2, W3, b3, 3, h1, h2, logits_f);

    /* Per-output-channel symmetric INT8 weight quantization (max/127). */
    for (int o = 0; o < 128; ++o) {
        float mx = 0.0f;
        for (int i = 0; i < 648; ++i) mx = fmaxf(mx, fabsf(W1[o * 648 + i]));
        W1s[o] = fmaxf(mx / 127.0f, 1e-12f);
        for (int i = 0; i < 648; ++i)
            W1q[o * 648 + i] = ecg_quant_sym_i8(W1[o * 648 + i], 1.0f / W1s[o]);
    }
    for (int o = 0; o < 64; ++o) {
        float mx = 0.0f;
        for (int i = 0; i < 128; ++i) mx = fmaxf(mx, fabsf(W2[o * 128 + i]));
        W2s[o] = fmaxf(mx / 127.0f, 1e-12f);
        for (int i = 0; i < 128; ++i)
            W2q[o * 128 + i] = ecg_quant_sym_i8(W2[o * 128 + i], 1.0f / W2s[o]);
    }
    for (int o = 0; o < 3; ++o) {
        float mx = 0.0f;
        for (int i = 0; i < 64; ++i) mx = fmaxf(mx, fabsf(W3[o * 64 + i]));
        W3s[o] = fmaxf(mx / 127.0f, 1e-12f);
        for (int i = 0; i < 64; ++i)
            W3q[o * 64 + i] = ecg_quant_sym_i8(W3[o * 64 + i], 1.0f / W3s[o]);
    }

    int pq = mlp_infer_int8(x, W1q, W1s, b1, a0, W2q, W2s, b2, a1,
                            W3q, W3s, b3, a2, 3, xq, h1q, h2q, logits_q);
    printf("MLP pred fp32=%d int8=%d\n", pf, pq);
    if (pf != 1 || pq != pf) fails++;
    check_close("MLP int8 logit N", logits_q[0], logits_f[0], 1e-6f);
    check_close("MLP int8 logit S", logits_q[1], logits_f[1], 1e-6f);
    check_close("MLP int8 logit V", logits_q[2], logits_f[2], 1e-6f);
}

static void test_cnn_int8(void) {
    static float W1[16 * 2 * 9], b1[16], W2[32 * 16 * 9], b2[32];
    static float W3[64 * 32 * 9], b3[64], W4[64 * 64 * 9], b4[64];
    static float Wfc[3 * 64], bfc[3];
    static int8_t W1q[16 * 2 * 9], W2q[32 * 16 * 9], W3q[64 * 32 * 9];
    static int8_t W4q[64 * 64 * 9], Wfcq[3 * 64];
    static float W1s[16], W2s[32], W3s[64], W4s[64], Wfcs[3];
    static float spec[2048], bufA[4096], bufB[2048], logits_f[3], logits_q[3];
    static int8_t qin[2048], qa[4096], qb[2048];
    const float a0 = 1.0f / 127.0f, a1 = 2.0f / 127.0f;
    const float a2 = 6.0f / 127.0f, a3 = 24.0f / 127.0f, a4 = 7.5f / 127.0f;

    memset(W1, 0, sizeof(W1)); memset(b1, 0, sizeof(b1));
    memset(W2, 0, sizeof(W2)); memset(b2, 0, sizeof(b2));
    memset(W3, 0, sizeof(W3)); memset(b3, 0, sizeof(b3));
    memset(W4, 0, sizeof(W4)); memset(b4, 0, sizeof(b4));
    memset(Wfc, 0, sizeof(Wfc)); memset(spec, 0, sizeof(spec));
    bfc[0] = 0.1f; bfc[1] = 0.2f; bfc[2] = 0.3f;
    W1[1 * 3 + 1] = 2.0f;                 /* oc0, ic0, center */
    W2[0 * 16 * 9 + 1 * 3 + 1] = 3.0f;   /* oc0, ic0, center */
    W3[0 * 32 * 9 + 1 * 3 + 1] = 4.0f;   /* oc0, ic0, center */
    W4[0 * 64 * 9 + 1 * 3 + 1] = 5.0f;   /* oc0, ic0, center */
    Wfc[0] = 0.5f; Wfc[64] = 0.25f; Wfc[128] = -0.5f;
    spec[0] = 1.0f;

    int pf = cnn2d_infer_fp32(spec, W1, b1, W2, b2, W3, b3, W4, b4,
                              Wfc, bfc, 3, bufA, bufB, logits_f);

#define QUANT_ROWS(W, Q, S, rows, cols, idx) do { \
    for (int o = 0; o < (rows); ++o) { \
        float mx = 0.0f; \
        for (int i = 0; i < (cols); ++i) mx = fmaxf(mx, fabsf((W)[o * (cols) + i])); \
        (S)[o] = fmaxf(mx / 127.0f, 1e-12f); \
        for (int i = 0; i < (cols); ++i) \
            (Q)[o * (cols) + i] = ecg_quant_sym_i8((W)[o * (cols) + i], 1.0f / (S)[o]); \
    } \
} while (0)
    QUANT_ROWS(W1, W1q, W1s, 16, 2 * 9, o);
    QUANT_ROWS(W2, W2q, W2s, 32, 16 * 9, o);
    QUANT_ROWS(W3, W3q, W3s, 64, 32 * 9, o);
    QUANT_ROWS(W4, W4q, W4s, 64, 64 * 9, o);
    QUANT_ROWS(Wfc, Wfcq, Wfcs, 3, 64, o);
#undef QUANT_ROWS

    int pq = cnn2d_infer_int8(spec,
                              W1q, W1s, b1, a0, W2q, W2s, b2, a1,
                              W3q, W3s, b3, a2, W4q, W4s, b4, a3,
                              Wfcq, Wfcs, bfc, a4, 3, qin, qa, qb, logits_q);
    printf("CNN pred fp32=%d int8=%d\n", pf, pq);
    if (pf != 0 || pq != pf) fails++;
    check_close("CNN int8 logit N", logits_q[0], logits_f[0], 2e-5f);
    check_close("CNN int8 logit S", logits_q[1], logits_f[1], 2e-5f);
    check_close("CNN int8 logit V", logits_q[2], logits_f[2], 2e-5f);
}

int main(void) {
    test_mlp_int8();
    test_cnn_int8();
    if (fails) {
        printf("INT8 KERNEL TEST FAIL (%d)\n", fails);
        return 1;
    }
    printf("INT8 KERNEL TEST PASS\n");
    return 0;
}
