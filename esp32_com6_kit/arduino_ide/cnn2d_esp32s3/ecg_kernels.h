/*
 * ecg_kernels.h — Pure ANSI C / C++11 zero-dependency ECG inference kernels
 * for ESP32-S3 (and host gcc unit testing).
 *
 * Implements:
 *   1. 648-D MLP (648 -> 128 -> 64 -> C):
 *        - mlp_preprocess_fp32  (NaN median imputation + training z-scaling)
 *        - mlp_infer_fp32       (FP32 ReLU MLP)
 *        - mlp_infer_int8       (per-channel symmetric INT8 weights, training-calibrated INT8 acts, int32 MACs)
 *   2. 2D-CNN on STFT (2x324 -> 2x32x32 -> Conv16/32/64/64 -> GAP -> C):
 *        - stft_preprocess_fp32 (exact match to models/cnn2d_stft.py STFTPreprocessor:
 *                                raw lead z-norm -> periodic Hann 64-pt radix-2 FFT, hop 16, center=False
 *                                -> log1pf(|X|) [33x17] -> bilinear align_corners=False [32x32] -> spec z-norm)
 *        - cnn2d_infer_fp32     (BN-folded Conv2d 3x3 pad 1 + ReLU + MaxPool2d(2) + GAP + Linear)
 *        - cnn2d_infer_int8     (per-channel symmetric INT8 weights, training-calibrated INT8 acts, int32 MACs)
 *
 * Zero dynamic heap allocation inside any kernel — all scratch arrays provided by caller.
 */
#ifndef ECG_KERNELS_H
#define ECG_KERNELS_H

#include <math.h>
#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static inline int8_t ecg_quant_sym_i8(float x, float inv_scale) {
    float q = roundf(x * inv_scale);
    if (q > 127.0f) return 127;
    if (q < -127.0f) return -127;
    return (int8_t)q;
}

static inline int ecg_argmax_f32(const float *v, int n) {
    int best = 0;
    float bv = v[0];
    for (int i = 1; i < n; ++i) {
        if (v[i] > bv) {
            bv = v[i];
            best = i;
        }
    }
    return best;
}

/* =========================================================================
 * 1. 648-D MLP KERNELS (648 -> 128 -> 64 -> C)
 * ========================================================================= */
static inline void mlp_preprocess_fp32(
    const float *raw_648,
    const float *imp_median,
    const float *scl_mean,
    const float *scl_inv_std,
    float *out_648
) {
    for (int i = 0; i < 648; ++i) {
        float v = raw_648[i];
        if (isnan(v)) v = imp_median[i];
        out_648[i] = (v - scl_mean[i]) * scl_inv_std[i];
    }
}

static inline int mlp_infer_fp32(
    const float *x_648,
    const float *w1, const float *b1, /* [128][648], [128] */
    const float *w2, const float *b2, /* [64][128],  [64]  */
    const float *w3, const float *b3, /* [C][64],    [C]   */
    int num_classes,
    float *h1_128,
    float *h2_64,
    float *logits_out
) {
    for (int o = 0; o < 128; ++o) {
        const float *row = w1 + (size_t)o * 648;
        float acc = b1[o];
        for (int i = 0; i < 648; ++i) acc += row[i] * x_648[i];
        h1_128[o] = acc > 0.0f ? acc : 0.0f;
    }
    for (int o = 0; o < 64; ++o) {
        const float *row = w2 + (size_t)o * 128;
        float acc = b2[o];
        for (int i = 0; i < 128; ++i) acc += row[i] * h1_128[i];
        h2_64[o] = acc > 0.0f ? acc : 0.0f;
    }
    for (int o = 0; o < num_classes; ++o) {
        const float *row = w3 + (size_t)o * 64;
        float acc = b3[o];
        for (int i = 0; i < 64; ++i) acc += row[i] * h2_64[i];
        logits_out[o] = acc;
    }
    return ecg_argmax_f32(logits_out, num_classes);
}

static inline int mlp_infer_int8(
    const float *x_648,
    const int8_t *w1_q, const float *w1_s, const float *b1, float a0_scale,
    const int8_t *w2_q, const float *w2_s, const float *b2, float a1_scale,
    const int8_t *w3_q, const float *w3_s, const float *b3, float a2_scale,
    int num_classes,
    int8_t *xq_648,
    int8_t *h1q_128,
    int8_t *h2q_64,
    float *logits_out
) {
    const float inv_a0 = 1.0f / a0_scale;
    for (int i = 0; i < 648; ++i) xq_648[i] = ecg_quant_sym_i8(x_648[i], inv_a0);

    const float inv_a1 = 1.0f / a1_scale;
    for (int o = 0; o < 128; ++o) {
        const int8_t *row = w1_q + (size_t)o * 648;
        int32_t acc = 0;
        for (int i = 0; i < 648; ++i) acc += (int32_t)row[i] * (int32_t)xq_648[i];
        float v = (float)acc * (a0_scale * w1_s[o]) + b1[o];
        h1q_128[o] = v > 0.0f ? ecg_quant_sym_i8(v, inv_a1) : 0;
    }

    const float inv_a2 = 1.0f / a2_scale;
    for (int o = 0; o < 64; ++o) {
        const int8_t *row = w2_q + (size_t)o * 128;
        int32_t acc = 0;
        for (int i = 0; i < 128; ++i) acc += (int32_t)row[i] * (int32_t)h1q_128[i];
        float v = (float)acc * (a1_scale * w2_s[o]) + b2[o];
        h2q_64[o] = v > 0.0f ? ecg_quant_sym_i8(v, inv_a2) : 0;
    }

    for (int o = 0; o < num_classes; ++o) {
        const int8_t *row = w3_q + (size_t)o * 64;
        int32_t acc = 0;
        for (int i = 0; i < 64; ++i) acc += (int32_t)row[i] * (int32_t)h2q_64[i];
        logits_out[o] = (float)acc * (a2_scale * w3_s[o]) + b3[o];
    }
    return ecg_argmax_f32(logits_out, num_classes);
}

/* =========================================================================
 * 2. STFT PREPROCESSING KERNEL (exact match to STFTPreprocessor)
 *    n_fft=64, hop=16, periodic Hann, center=False -> 33x17 -> log1pf
 *    -> bilinear resize to 32x32 (align_corners=False) -> spec z-norm
 * ========================================================================= */
typedef struct {
    float hann[64];
    float tw_re[32];
    float tw_im[32];
    uint8_t bitrev[64];
} StftLut64;

static inline void stft_init_lut64(StftLut64 *lut) {
    for (int n = 0; n < 64; ++n) {
        /* PyTorch torch.hann_window(64, periodic=True) */
        lut->hann[n] = 0.5f * (1.0f - cosf((float)(2.0 * M_PI * n / 64.0)));
        uint8_t r = 0;
        int v = n;
        for (int b = 0; b < 6; ++b) {
            r = (uint8_t)((r << 1) | (v & 1));
            v >>= 1;
        }
        lut->bitrev[n] = r;
    }
    for (int k = 0; k < 32; ++k) {
        double ang = -2.0 * M_PI * k / 64.0;
        lut->tw_re[k] = (float)cos(ang);
        lut->tw_im[k] = (float)sin(ang);
    }
}

static inline void fft64_inplace(const StftLut64 *lut, float *re, float *im) {
    for (int i = 0; i < 64; ++i) {
        int j = lut->bitrev[i];
        if (i < j) {
            float tr = re[i]; re[i] = re[j]; re[j] = tr;
            float ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    for (int len = 2; len <= 64; len <<= 1) {
        int half = len >> 1;
        int step = 64 / len;
        for (int i = 0; i < 64; i += len) {
            for (int k = 0; k < half; ++k) {
                int tw = k * step;
                float wr = lut->tw_re[tw];
                float wi = lut->tw_im[tw];
                int u = i + k;
                int v = u + half;
                float tr = wr * re[v] - wi * im[v];
                float ti = wr * im[v] + wi * re[v];
                re[v] = re[u] - tr;
                im[v] = im[u] - ti;
                re[u] += tr;
                im[u] += ti;
            }
        }
    }
}

/*
 * raw_2x324: [2][324] contiguous float32 (lead 0 MLII, lead 1 V1)
 * out_2x32x32: [2][32][32] contiguous float32
 * scratch_33x17: 561 floats caller scratch
 */
static inline void stft_preprocess_fp32(
    const StftLut64 *lut,
    const float *raw_2x324,
    const float lead_mean[2],
    const float lead_inv_std[2],
    const float spec_mean[2],
    const float spec_inv_std[2],
    float *scratch_33x17,
    float *out_2x32x32
) {
    float re[64], im[64];
    for (int lead = 0; lead < 2; ++lead) {
        const float *sig = raw_2x324 + lead * 324;
        const float lm = lead_mean[lead];
        const float lis = lead_inv_std[lead];
        /* 17 frames: t = 0..16, start = t * 16 */
        for (int t = 0; t < 17; ++t) {
            int off = t * 16;
            for (int n = 0; n < 64; ++n) {
                float xn = (sig[off + n] - lm) * lis;
                re[n] = xn * lut->hann[n];
                im[n] = 0.0f;
            }
            fft64_inplace(lut, re, im);
            for (int f = 0; f < 33; ++f) {
                float mag = sqrtf(re[f] * re[f] + im[f] * im[f]);
                scratch_33x17[f * 17 + t] = log1pf(mag);
            }
        }
        /* Bilinear resize 33x17 -> 32x32 matching PyTorch align_corners=False */
        float *dst = out_2x32x32 + lead * 1024;
        const float sm = spec_mean[lead];
        const float sis = spec_inv_std[lead];
        const float sy_scale = 33.0f / 32.0f;
        const float sx_scale = 17.0f / 32.0f;
        for (int y = 0; y < 32; ++y) {
            float fy = (y + 0.5f) * sy_scale - 0.5f;
            if (fy < 0.0f) fy = 0.0f;
            if (fy > 32.0f) fy = 32.0f;
            int y0 = (int)fy;
            int y1 = (y0 < 32) ? (y0 + 1) : 32;
            float wy = fy - (float)y0;
            const float *r0 = scratch_33x17 + y0 * 17;
            const float *r1 = scratch_33x17 + y1 * 17;
            for (int x = 0; x < 32; ++x) {
                float fx = (x + 0.5f) * sx_scale - 0.5f;
                if (fx < 0.0f) fx = 0.0f;
                if (fx > 16.0f) fx = 16.0f;
                int x0 = (int)fx;
                int x1 = (x0 < 16) ? (x0 + 1) : 16;
                float wx = fx - (float)x0;
                float v0 = r0[x0] * (1.0f - wx) + r0[x1] * wx;
                float v1 = r1[x0] * (1.0f - wx) + r1[x1] * wx;
                float val = v0 * (1.0f - wy) + v1 * wy;
                dst[y * 32 + x] = (val - sm) * sis;
            }
        }
    }
}

/* =========================================================================
 * 3. 2D-CNN KERNELS (BN-folded Conv3x3 pad1 + ReLU + MaxPool2d(2) + GAP + FC)
 *    Shapes:
 *      in:  2 x 32 x 32 -> conv1 -> 16 x 32 x 32 -> pool -> 16 x 16 x 16 (4096)
 *      b2: 16 x 16 x 16 -> conv2 -> 32 x 16 x 16 -> pool -> 32 x  8 x  8 (2048)
 *      b3: 32 x  8 x  8 -> conv3 -> 64 x  8 x  8 -> pool -> 64 x  4 x  4 (1024)
 *      b4: 64 x  4 x  4 -> conv4 -> 64 x  4 x  4 -> GAP  -> 64
 *      fc: 64 -> C
 *    Memory-efficient fused conv+relu+maxpool2x2 needs only 4096-element buffers!
 * ========================================================================= */
static inline void conv3x3_relu_pool2_f32(
    const float *in, int cin, int h, int w,
    const float *wt, const float *bias, int cout,
    float *out /* [cout][h/2][w/2] */
) {
    const int ho = h >> 1;
    const int wo = w >> 1;
    const int hw = h * w;
    for (int oc = 0; oc < cout; ++oc) {
        const float *w_oc = wt + (size_t)oc * cin * 9;
        const float b = bias[oc];
        float *o_oc = out + (size_t)oc * ho * wo;
        for (int oy = 0; oy < ho; ++oy) {
            for (int ox = 0; ox < wo; ++ox) {
                float vmax = 0.0f; /* ReLU clamps >= 0 */
                for (int dy = 0; dy < 2; ++dy) {
                    int iy = (oy << 1) + dy;
                    for (int dx = 0; dx < 2; ++dx) {
                        int ix = (ox << 1) + dx;
                        float acc = b;
                        for (int ic = 0; ic < cin; ++ic) {
                            const float *in_ic = in + (size_t)ic * hw;
                            const float *k = w_oc + ic * 9;
                            for (int ky = -1; ky <= 1; ++ky) {
                                int sy = iy + ky;
                                if ((unsigned)sy >= (unsigned)h) continue;
                                const float *row = in_ic + sy * w;
                                const float *kr = k + (ky + 1) * 3 + 1;
                                for (int kx = -1; kx <= 1; ++kx) {
                                    int sx = ix + kx;
                                    if ((unsigned)sx < (unsigned)w) {
                                        acc += row[sx] * kr[kx];
                                    }
                                }
                            }
                        }
                        if (acc > vmax) vmax = acc;
                    }
                }
                o_oc[oy * wo + ox] = vmax;
            }
        }
    }
}

static inline int cnn2d_infer_fp32(
    const float *spec_2x32x32,
    const float *w1, const float *b1, /* 16 x  2 x 3 x 3 */
    const float *w2, const float *b2, /* 32 x 16 x 3 x 3 */
    const float *w3, const float *b3, /* 64 x 32 x 3 x 3 */
    const float *w4, const float *b4, /* 64 x 64 x 3 x 3 */
    const float *wfc, const float *bfc, /* C x 64 */
    int num_classes,
    float *buf_a_4096,
    float *buf_b_2048,
    float *logits_out
) {
    conv3x3_relu_pool2_f32(spec_2x32x32, 2, 32, 32, w1, b1, 16, buf_a_4096);
    conv3x3_relu_pool2_f32(buf_a_4096, 16, 16, 16, w2, b2, 32, buf_b_2048);
    conv3x3_relu_pool2_f32(buf_b_2048, 32, 8, 8, w3, b3, 64, buf_a_4096);

    /* Block 4: Conv3x3(64->64, 4x4) + ReLU + AdaptiveAvgPool2d(1x1) */
    float gap[64];
    for (int oc = 0; oc < 64; ++oc) {
        const float *w_oc = w4 + (size_t)oc * 64 * 9;
        const float b = b4[oc];
        float sum = 0.0f;
        for (int iy = 0; iy < 4; ++iy) {
            for (int ix = 0; ix < 4; ++ix) {
                float acc = b;
                for (int ic = 0; ic < 64; ++ic) {
                    const float *in_ic = buf_a_4096 + ic * 16;
                    const float *k = w_oc + ic * 9;
                    for (int ky = -1; ky <= 1; ++ky) {
                        int sy = iy + ky;
                        if ((unsigned)sy >= 4u) continue;
                        const float *row = in_ic + sy * 4;
                        const float *kr = k + (ky + 1) * 3 + 1;
                        for (int kx = -1; kx <= 1; ++kx) {
                            int sx = ix + kx;
                            if ((unsigned)sx < 4u) acc += row[sx] * kr[kx];
                        }
                    }
                }
                if (acc > 0.0f) sum += acc;
            }
        }
        gap[oc] = sum * (1.0f / 16.0f);
    }

    for (int o = 0; o < num_classes; ++o) {
        const float *row = wfc + o * 64;
        float acc = bfc[o];
        for (int i = 0; i < 64; ++i) acc += row[i] * gap[i];
        logits_out[o] = acc;
    }
    return ecg_argmax_f32(logits_out, num_classes);
}

static inline void conv3x3_relu_pool2_i8(
    const int8_t *in, int cin, int h, int w, float in_scale,
    const int8_t *wt, const float *w_scale, const float *bias, int cout,
    float out_scale, int8_t *out
) {
    const int ho = h >> 1;
    const int wo = w >> 1;
    const int hw = h * w;
    const float inv_out = 1.0f / out_scale;
    for (int oc = 0; oc < cout; ++oc) {
        const int8_t *w_oc = wt + (size_t)oc * cin * 9;
        const float comb = in_scale * w_scale[oc];
        const float b = bias[oc];
        int8_t *o_oc = out + (size_t)oc * ho * wo;
        for (int oy = 0; oy < ho; ++oy) {
            for (int ox = 0; ox < wo; ++ox) {
                float vmax = 0.0f;
                for (int dy = 0; dy < 2; ++dy) {
                    int iy = (oy << 1) + dy;
                    for (int dx = 0; dx < 2; ++dx) {
                        int ix = (ox << 1) + dx;
                        int32_t acc = 0;
                        for (int ic = 0; ic < cin; ++ic) {
                            const int8_t *in_ic = in + (size_t)ic * hw;
                            const int8_t *k = w_oc + ic * 9;
                            for (int ky = -1; ky <= 1; ++ky) {
                                int sy = iy + ky;
                                if ((unsigned)sy >= (unsigned)h) continue;
                                const int8_t *row = in_ic + sy * w;
                                const int8_t *kr = k + (ky + 1) * 3 + 1;
                                for (int kx = -1; kx <= 1; ++kx) {
                                    int sx = ix + kx;
                                    if ((unsigned)sx < (unsigned)w) {
                                        acc += (int32_t)row[sx] * (int32_t)kr[kx];
                                    }
                                }
                            }
                        }
                        float fv = (float)acc * comb + b;
                        if (fv > vmax) vmax = fv;
                    }
                }
                o_oc[oy * wo + ox] = vmax > 0.0f ? ecg_quant_sym_i8(vmax, inv_out) : 0;
            }
        }
    }
}

static inline int cnn2d_infer_int8(
    const float *spec_2x32x32,
    const int8_t *w1_q, const float *w1_s, const float *b1, float a0_scale,
    const int8_t *w2_q, const float *w2_s, const float *b2, float a1_scale,
    const int8_t *w3_q, const float *w3_s, const float *b3, float a2_scale,
    const int8_t *w4_q, const float *w4_s, const float *b4, float a3_scale,
    const int8_t *wfc_q, const float *wfc_s, const float *bfc, float a4_scale,
    int num_classes,
    int8_t *q_in_2048,
    int8_t *q_a_4096,
    int8_t *q_b_2048,
    float *logits_out
) {
    const float inv_a0 = 1.0f / a0_scale;
    for (int i = 0; i < 2048; ++i) q_in_2048[i] = ecg_quant_sym_i8(spec_2x32x32[i], inv_a0);

    conv3x3_relu_pool2_i8(q_in_2048, 2, 32, 32, a0_scale, w1_q, w1_s, b1, 16, a1_scale, q_a_4096);
    conv3x3_relu_pool2_i8(q_a_4096, 16, 16, 16, a1_scale, w2_q, w2_s, b2, 32, a2_scale, q_b_2048);
    conv3x3_relu_pool2_i8(q_b_2048, 32, 8, 8, a2_scale, w3_q, w3_s, b3, 64, a3_scale, q_a_4096);

    int8_t gap_q[64];
    const float inv_a4 = 1.0f / a4_scale;
    for (int oc = 0; oc < 64; ++oc) {
        const int8_t *w_oc = w4_q + (size_t)oc * 64 * 9;
        const float comb = a3_scale * w4_s[oc];
        const float b = b4[oc];
        float sum = 0.0f;
        for (int iy = 0; iy < 4; ++iy) {
            for (int ix = 0; ix < 4; ++ix) {
                int32_t acc = 0;
                for (int ic = 0; ic < 64; ++ic) {
                    const int8_t *in_ic = q_a_4096 + ic * 16;
                    const int8_t *k = w_oc + ic * 9;
                    for (int ky = -1; ky <= 1; ++ky) {
                        int sy = iy + ky;
                        if ((unsigned)sy >= 4u) continue;
                        const int8_t *row = in_ic + sy * 4;
                        const int8_t *kr = k + (ky + 1) * 3 + 1;
                        for (int kx = -1; kx <= 1; ++kx) {
                            int sx = ix + kx;
                            if ((unsigned)sx < 4u) acc += (int32_t)row[sx] * (int32_t)kr[kx];
                        }
                    }
                }
                float fv = (float)acc * comb + b;
                if (fv > 0.0f) sum += fv;
            }
        }
        gap_q[oc] = ecg_quant_sym_i8(sum * (1.0f / 16.0f), inv_a4);
    }

    for (int o = 0; o < num_classes; ++o) {
        const int8_t *row = wfc_q + o * 64;
        int32_t acc = 0;
        for (int i = 0; i < 64; ++i) acc += (int32_t)row[i] * (int32_t)gap_q[i];
        logits_out[o] = (float)acc * (a4_scale * wfc_s[o]) + bfc[o];
    }
    return ecg_argmax_f32(logits_out, num_classes);
}

#ifdef __cplusplus
}
#endif
#endif /* ECG_KERNELS_H */
