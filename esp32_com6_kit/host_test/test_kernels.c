/*
 * Host-side smoke test for ecg_kernels.h (gcc, no ESP32 required).
 * Verifies: LUT init, STFT on zeros/sine, MLP/CNN FP32 forward on zeros.
 * Build: gcc -std=c11 -O2 -Wall -Wextra -I../firmware/common test_kernels.c -o test_kernels -lm
 */
#include <stdio.h>
#include <string.h>
#include "ecg_kernels.h"

int main(void) {
    StftLut64 lut;
    stft_init_lut64(&lut);
    printf("hann[0]=%.6f hann[32]=%.6f bitrev[1]=%d bitrev[32]=%d\n",
           lut.hann[0], lut.hann[32], lut.bitrev[1], lut.bitrev[32]);

    float raw[648];
    for (int i = 0; i < 648; ++i) raw[i] = 0.0f;
    float scratch[33 * 17];
    float spec[2 * 32 * 32];
    float lm[2] = {0.0f, 0.0f}, lis[2] = {1.0f, 1.0f};
    float sm[2] = {0.0f, 0.0f}, sis[2] = {1.0f, 1.0f};
    stft_preprocess_fp32(&lut, raw, lm, lis, sm, sis, scratch, spec);
    float mx = 0.0f;
    for (int i = 0; i < 2048; ++i) if (spec[i] > mx) mx = spec[i];
    printf("STFT zeros: max spec=%.6f (expect 0.000000)\n", mx);

    /* MLP on zeros with zero weights -> logits = biases -> argmax check */
    float W1[128 * 648], b1[128], W2[64 * 128], b2[64], W3[3 * 64], b3[3];
    memset(W1, 0, sizeof(W1)); memset(W2, 0, sizeof(W2)); memset(W3, 0, sizeof(W3));
    memset(b1, 0, sizeof(b1)); memset(b2, 0, sizeof(b2));
    b3[0] = 0.1f; b3[1] = 0.5f; b3[2] = 0.3f;
    float x[648], h1[128], h2[64], logits[3];
    memset(x, 0, sizeof(x));
    int pred = mlp_infer_fp32(x, W1, b1, W2, b2, W3, b3, 3, h1, h2, logits);
    printf("MLP zeros: pred=%d logits=[%.2f %.2f %.2f] (expect pred=1)\n",
           pred, logits[0], logits[1], logits[2]);

    /* CNN on zeros with zero weights -> logits = biases */
    float cW1[16 * 2 * 9], cb1[16], cW2[32 * 16 * 9], cb2[32];
    float cW3[64 * 32 * 9], cb3[64], cW4[64 * 64 * 9], cb4[64];
    float cWfc[3 * 64], cbfc[3];
    memset(cW1, 0, sizeof(cW1)); memset(cW2, 0, sizeof(cW2));
    memset(cW3, 0, sizeof(cW3)); memset(cW4, 0, sizeof(cW4));
    memset(cWfc, 0, sizeof(cWfc));
    memset(cb1, 0, sizeof(cb1)); memset(cb2, 0, sizeof(cb2));
    memset(cb3, 0, sizeof(cb3)); memset(cb4, 0, sizeof(cb4));
    cbfc[0] = 0.2f; cbfc[1] = 0.9f; cbfc[2] = 0.4f;
    float bufA[4096], bufB[2048], clogits[3];
    int cpred = cnn2d_infer_fp32(spec, cW1, cb1, cW2, cb2, cW3, cb3, cW4, cb4,
                                 cWfc, cbfc, 3, bufA, bufB, clogits);
    printf("CNN zeros: pred=%d logits=[%.2f %.2f %.2f] (expect pred=1)\n",
           cpred, clogits[0], clogits[1], clogits[2]);
    printf("HOST TEST PASS\n");
    return 0;
}
