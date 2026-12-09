/*
 * Host-side full-DS2 evaluation through the EXACT firmware C kernels.
 *
 * Uses the generated FP32/INT8 headers (same bytes flashed to the ESP32-S3)
 * and the same ecg_kernels.h used by the device firmware. This is a host
 * execution of device arithmetic, not a device timing measurement.
 *
 * Outputs in <out_dir>:
 *   per_beat_predictions.csv : idx,true,mlp_fp32,mlp_int8,cnn_fp32,cnn_int8
 *   logits_<mode>.bin        : N x C float32 row-major logits
 *
 * Build:
 *   gcc -O3 -std=c11 -I<include_dir> -I<kit>/firmware/common \
 *       eval_host.c -o eval_host.exe -lm
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include "ecg_kernels.h"
#include "mlp_weights_fp32.h"
#include "mlp_weights_int8.h"
#include "cnn2d_weights_fp32.h"
#include "cnn2d_weights_int8.h"

#define NC MLP_NUM_CLASSES

static StftLut64 g_lut;

static void *xmalloc(size_t n) {
    void *p = malloc(n);
    if (!p) { fprintf(stderr, "OOM %zu\n", n); exit(2); }
    return p;
}

static FILE *xfopen(const char *path, const char *mode) {
    FILE *f = fopen(path, mode);
    if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(2); }
    return f;
}

int main(int argc, char **argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: %s X_test.bin y_test_multiclass.bin out_dir\n", argv[0]);
        return 2;
    }
    const char *xpath = argv[1];
    const char *ypath = argv[2];
    const char *outdir = argv[3];

    FILE *fx = xfopen(xpath, "rb");
    fseek(fx, 0, SEEK_END);
    long xbytes = ftell(fx);
    fseek(fx, 0, SEEK_SET);
    if (xbytes % (long)(648 * sizeof(float)) != 0) {
        fprintf(stderr, "X size %ld not a multiple of 648 floats\n", xbytes);
        return 2;
    }
    long n = xbytes / (long)(648 * sizeof(float));
    float *X = (float *)xmalloc((size_t)xbytes);
    if (fread(X, sizeof(float), (size_t)n * 648, fx) != (size_t)n * 648) return 2;
    fclose(fx);

    FILE *fy = xfopen(ypath, "rb");
    fseek(fy, 0, SEEK_END);
    long ybytes = ftell(fy);
    fseek(fy, 0, SEEK_SET);
    if (ybytes != n * (long)sizeof(int32_t)) {
        fprintf(stderr, "y size mismatch: %ld vs %ld beats\n", ybytes, n);
        return 2;
    }
    int32_t *y = (int32_t *)xmalloc((size_t)ybytes);
    if (fread(y, sizeof(int32_t), (size_t)n, fy) != (size_t)n) return 2;
    fclose(fy);

    char path[1024];
    snprintf(path, sizeof(path), "%s/per_beat_predictions.csv", outdir);
    FILE *fcsv = xfopen(path, "w");
    fprintf(fcsv, "idx,true,mlp_fp32,mlp_int8,cnn_fp32,cnn_int8\n");

    const char *modes[4] = {"mlp_fp32", "mlp_int8", "cnn_fp32", "cnn_int8"};
    FILE *flog[4];
    for (int m = 0; m < 4; ++m) {
        snprintf(path, sizeof(path), "%s/logits_%s.bin", outdir, modes[m]);
        flog[m] = xfopen(path, "wb");
    }

    stft_init_lut64(&g_lut);

    float xn[648], h1[128], h2[64], lm[NC], lmq[NC];
    int8_t xq[648], h1q[128], h2q[64];
    float spec[2048], scr[33 * 17], ba[4096], bb[2048], lc[NC], lcq[NC];
    int8_t qin[2048], qa[4096], qb[2048];

    printf("Evaluating %ld beats through firmware kernels (NC=%d)\n", n, NC);
    for (long i = 0; i < n; ++i) {
        const float *raw = X + i * 648;
        mlp_preprocess_fp32(raw, MLP_IMP_MEDIAN, MLP_SCL_MEAN, MLP_SCL_INV_STD, xn);
        int pmf = mlp_infer_fp32(xn, MLP_W1_F32, MLP_B1_F32, MLP_W2_F32, MLP_B2_F32,
                                 MLP_W3_F32, MLP_B3_F32, NC, h1, h2, lm);
        int pmi = mlp_infer_int8(xn, MLP_W1_I8, MLP_W1_SCALE, MLP_B1_F32, MLP_ACT0_SCALE,
                                 MLP_W2_I8, MLP_W2_SCALE, MLP_B2_F32, MLP_ACT1_SCALE,
                                 MLP_W3_I8, MLP_W3_SCALE, MLP_B3_F32, MLP_ACT2_SCALE,
                                 NC, xq, h1q, h2q, lmq);

        stft_preprocess_fp32(&g_lut, raw, CNN_LEAD_MEAN, CNN_LEAD_INV_STD,
                             CNN_SPEC_MEAN, CNN_SPEC_INV_STD, scr, spec);
        int pcf = cnn2d_infer_fp32(spec, CNN_W1_F32, CNN_B1_F32, CNN_W2_F32, CNN_B2_F32,
                                   CNN_W3_F32, CNN_B3_F32, CNN_W4_F32, CNN_B4_F32,
                                   CNN_WFC_F32, CNN_BFC_F32, CNN_NUM_CLASSES,
                                   ba, bb, lc);
        int pci = cnn2d_infer_int8(spec, CNN_W1_I8, CNN_W1_SCALE, CNN_B1_F32, CNN_ACT0_SCALE,
                                   CNN_W2_I8, CNN_W2_SCALE, CNN_B2_F32, CNN_ACT1_SCALE,
                                   CNN_W3_I8, CNN_W3_SCALE, CNN_B3_F32, CNN_ACT2_SCALE,
                                   CNN_W4_I8, CNN_W4_SCALE, CNN_B4_F32, CNN_ACT3_SCALE,
                                   CNN_WFC_I8, CNN_WFC_SCALE, CNN_BFC_F32, CNN_ACT4_SCALE,
                                   CNN_NUM_CLASSES, qin, qa, qb, lcq);

        fprintf(fcsv, "%ld,%d,%d,%d,%d,%d\n", i, y[i], pmf, pmi, pcf, pci);
        fwrite(lm, sizeof(float), NC, flog[0]);
        fwrite(lmq, sizeof(float), NC, flog[1]);
        fwrite(lc, sizeof(float), NC, flog[2]);
        fwrite(lcq, sizeof(float), NC, flog[3]);

        if ((i + 1) % 5000 == 0) printf("  %ld / %ld\n", i + 1, n);
    }
    fclose(fcsv);
    for (int m = 0; m < 4; ++m) fclose(flog[m]);
    printf("DONE: %ld beats -> %s\n", n, outdir);
    return 0;
}
