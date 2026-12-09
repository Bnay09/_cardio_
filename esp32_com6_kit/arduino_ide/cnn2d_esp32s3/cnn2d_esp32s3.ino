/*
 * Arduino IDE deployment sketch — 2D-CNN (STFT) on ESP32-S3
 *
 * Runs the exported FP32 and INT8 models on the fixed, stratified DS2
 * subset and prints raw timing/memory evidence over Serial (115200).
 * No on-device result is asserted by this source file.
 *
 * Required generated headers in THIS sketch folder:
 *   cnn2d_weights_fp32.h, cnn2d_weights_int8.h, ds2_embedded_beats.h
 * Run ../prepare_sketches.py after export_weights.py; see ../README.md.
 *
 * Input format: 2 leads x 324 samples (MLII, V1), 360 Hz, raw calibrated
 * voltage; 108 pre-R + 216 post-R samples (600 ms post-R buffer).
 */
#include <Arduino.h>
#include <esp_system.h>
#include <esp_timer.h>
#include <esp_chip_info.h>
#include "ecg_kernels.h"
#include "cnn2d_weights_fp32.h"
#include "cnn2d_weights_int8.h"
#include "ds2_embedded_beats.h"

#ifndef WARMUP_PASSES
#define WARMUP_PASSES 20
#endif
#ifndef TIMED_REPEATS_PER_BEAT
#define TIMED_REPEATS_PER_BEAT 3
#endif

static StftLut64 g_lut;
static float  g_spec_scratch[33 * 17];
static float  g_spec_2x32x32[2 * 32 * 32];
static float  g_buf_a[4096];
static float  g_buf_b[2048];
static int8_t g_qin[2048];
static int8_t g_qa[4096];
static int8_t g_qb[2048];
static float  g_logits[CNN_NUM_CLASSES];

static void print_chip_meta() {
    esp_chip_info_t ci;
    esp_chip_info(&ci);
    Serial.printf("META,model=CNN2D_STFT_%d,chip_model=%s,cores=%d,rev=%d,cpu_mhz=%lu,sdk=%s,flash_bytes=%lu,psram_bytes=%lu,warmup=%d,repeats_per_beat=%d,n_beats=%d,seed=%d\n",
                  CNN_NUM_CLASSES,
                  ESP.getChipModel(),
                  ci.cores,
                  ci.revision,
                  (unsigned long)getCpuFrequencyMhz(),
                  esp_get_idf_version(),
                  (unsigned long)ESP.getFlashChipSize(),
                  (unsigned long)ESP.getPsramSize(),
                  WARMUP_PASSES,
                  TIMED_REPEATS_PER_BEAT,
                  DS2_NUM_BEATS,
                  DS2_SELECT_SEED);
    Serial.printf("BUILD,arduino_ide=1,compiler_opt=%s\n",
#ifdef __OPTIMIZE_SIZE__
                  "core_default_Os"
#elif defined(__OPTIMIZE__)
                  "core_default_O_unknown"
#else
                  "core_default_O0_or_unknown"
#endif
    );
#if CNN_NUM_CLASSES == 3
    Serial.println("CLASSES,0=N,1=S,2=V");
#elif CNN_NUM_CLASSES == 2
    Serial.println("CLASSES,0=N,1=SplusV");
#else
#error "Unsupported class count"
#endif
}

static void run_mode_fp32() {
    volatile int sink = 0;
    for (int w = 0; w < WARMUP_PASSES; ++w) {
        const float *raw = DS2_BEATS_RAW[w % DS2_NUM_BEATS];
        stft_preprocess_fp32(&g_lut, raw, CNN_LEAD_MEAN, CNN_LEAD_INV_STD,
                             CNN_SPEC_MEAN, CNN_SPEC_INV_STD, g_spec_scratch, g_spec_2x32x32);
        sink += cnn2d_infer_fp32(g_spec_2x32x32,
                                 CNN_W1_F32, CNN_B1_F32, CNN_W2_F32, CNN_B2_F32,
                                 CNN_W3_F32, CNN_B3_F32, CNN_W4_F32, CNN_B4_F32,
                                 CNN_WFC_F32, CNN_BFC_F32, CNN_NUM_CLASSES,
                                 g_buf_a, g_buf_b, g_logits);
    }
    (void)sink;

    int agree_pc = 0, correct = 0;
    for (int i = 0; i < DS2_NUM_BEATS; ++i) {
        const float *raw = DS2_BEATS_RAW[i];
        int yt = DS2_TRUE_LABELS[i];
        int last_pred = -1;
        for (int r = 0; r < TIMED_REPEATS_PER_BEAT; ++r) {
            int64_t t0 = esp_timer_get_time();
            stft_preprocess_fp32(&g_lut, raw, CNN_LEAD_MEAN, CNN_LEAD_INV_STD,
                                 CNN_SPEC_MEAN, CNN_SPEC_INV_STD, g_spec_scratch, g_spec_2x32x32);
            int64_t t1 = esp_timer_get_time();
            int pred = cnn2d_infer_fp32(g_spec_2x32x32,
                                        CNN_W1_F32, CNN_B1_F32, CNN_W2_F32, CNN_B2_F32,
                                        CNN_W3_F32, CNN_B3_F32, CNN_W4_F32, CNN_B4_F32,
                                        CNN_WFC_F32, CNN_BFC_F32, CNN_NUM_CLASSES,
                                        g_buf_a, g_buf_b, g_logits);
            int64_t t2 = esp_timer_get_time();
            last_pred = pred;
            Serial.printf("fp32,%d,%d,%d,%ld,%ld\n", i, yt, pred, (long)(t1 - t0), (long)(t2 - t1));
        }
        if (last_pred == DS2_CNN_PC_FP32_PRED[i]) agree_pc++;
        if (last_pred == yt) correct++;
    }

    size_t flash_model = sizeof(CNN_W1_F32) + sizeof(CNN_B1_F32) +
                         sizeof(CNN_W2_F32) + sizeof(CNN_B2_F32) +
                         sizeof(CNN_W3_F32) + sizeof(CNN_B3_F32) +
                         sizeof(CNN_W4_F32) + sizeof(CNN_B4_F32) +
                         sizeof(CNN_WFC_F32) + sizeof(CNN_BFC_F32) +
                         sizeof(CNN_LEAD_MEAN) + sizeof(CNN_LEAD_INV_STD) +
                         sizeof(CNN_SPEC_MEAN) + sizeof(CNN_SPEC_INV_STD);
    size_t work_ram = sizeof(g_lut) + sizeof(g_spec_scratch) + sizeof(g_spec_2x32x32) +
                      sizeof(g_buf_a) + sizeof(g_buf_b) + sizeof(g_logits);
    Serial.printf("SUMMARY,model=CNN2D_STFT,mode=fp32,free_heap=%lu,min_free_heap=%lu,model_flash_bytes=%u,arena_bytes=%u,cpu_mhz=%lu,agree_pc=%d/%d,subset_correct=%d/%d\n",
                  (unsigned long)ESP.getFreeHeap(),
                  (unsigned long)ESP.getMinFreeHeap(),
                  (unsigned)flash_model,
                  (unsigned)work_ram,
                  (unsigned long)getCpuFrequencyMhz(),
                  agree_pc, DS2_NUM_BEATS,
                  correct, DS2_NUM_BEATS);
}

static void run_mode_int8() {
    volatile int sink = 0;
    for (int w = 0; w < WARMUP_PASSES; ++w) {
        const float *raw = DS2_BEATS_RAW[w % DS2_NUM_BEATS];
        stft_preprocess_fp32(&g_lut, raw, CNN_LEAD_MEAN, CNN_LEAD_INV_STD,
                             CNN_SPEC_MEAN, CNN_SPEC_INV_STD, g_spec_scratch, g_spec_2x32x32);
        sink += cnn2d_infer_int8(g_spec_2x32x32,
                                 CNN_W1_I8, CNN_W1_SCALE, CNN_B1_F32, CNN_ACT0_SCALE,
                                 CNN_W2_I8, CNN_W2_SCALE, CNN_B2_F32, CNN_ACT1_SCALE,
                                 CNN_W3_I8, CNN_W3_SCALE, CNN_B3_F32, CNN_ACT2_SCALE,
                                 CNN_W4_I8, CNN_W4_SCALE, CNN_B4_F32, CNN_ACT3_SCALE,
                                 CNN_WFC_I8, CNN_WFC_SCALE, CNN_BFC_F32, CNN_ACT4_SCALE,
                                 CNN_NUM_CLASSES, g_qin, g_qa, g_qb, g_logits);
    }
    (void)sink;

    int agree_pc = 0, correct = 0;
    for (int i = 0; i < DS2_NUM_BEATS; ++i) {
        const float *raw = DS2_BEATS_RAW[i];
        int yt = DS2_TRUE_LABELS[i];
        int last_pred = -1;
        for (int r = 0; r < TIMED_REPEATS_PER_BEAT; ++r) {
            int64_t t0 = esp_timer_get_time();
            stft_preprocess_fp32(&g_lut, raw, CNN_LEAD_MEAN, CNN_LEAD_INV_STD,
                                 CNN_SPEC_MEAN, CNN_SPEC_INV_STD, g_spec_scratch, g_spec_2x32x32);
            int64_t t1 = esp_timer_get_time();
            int pred = cnn2d_infer_int8(g_spec_2x32x32,
                                        CNN_W1_I8, CNN_W1_SCALE, CNN_B1_F32, CNN_ACT0_SCALE,
                                        CNN_W2_I8, CNN_W2_SCALE, CNN_B2_F32, CNN_ACT1_SCALE,
                                        CNN_W3_I8, CNN_W3_SCALE, CNN_B3_F32, CNN_ACT2_SCALE,
                                        CNN_W4_I8, CNN_W4_SCALE, CNN_B4_F32, CNN_ACT3_SCALE,
                                        CNN_WFC_I8, CNN_WFC_SCALE, CNN_BFC_F32, CNN_ACT4_SCALE,
                                        CNN_NUM_CLASSES, g_qin, g_qa, g_qb, g_logits);
            int64_t t2 = esp_timer_get_time();
            last_pred = pred;
            Serial.printf("int8,%d,%d,%d,%ld,%ld\n", i, yt, pred, (long)(t1 - t0), (long)(t2 - t1));
        }
        if (last_pred == DS2_CNN_PC_FP32_PRED[i]) agree_pc++;
        if (last_pred == yt) correct++;
    }

    size_t flash_model = sizeof(CNN_W1_I8) + sizeof(CNN_W1_SCALE) + sizeof(CNN_B1_F32) +
                         sizeof(CNN_W2_I8) + sizeof(CNN_W2_SCALE) + sizeof(CNN_B2_F32) +
                         sizeof(CNN_W3_I8) + sizeof(CNN_W3_SCALE) + sizeof(CNN_B3_F32) +
                         sizeof(CNN_W4_I8) + sizeof(CNN_W4_SCALE) + sizeof(CNN_B4_F32) +
                         sizeof(CNN_WFC_I8) + sizeof(CNN_WFC_SCALE) + sizeof(CNN_BFC_F32) +
                         sizeof(CNN_LEAD_MEAN) + sizeof(CNN_LEAD_INV_STD) +
                         sizeof(CNN_SPEC_MEAN) + sizeof(CNN_SPEC_INV_STD);
    size_t work_ram = sizeof(g_lut) + sizeof(g_spec_scratch) + sizeof(g_spec_2x32x32) +
                      sizeof(g_qin) + sizeof(g_qa) + sizeof(g_qb) + sizeof(g_logits);
    Serial.printf("SUMMARY,model=CNN2D_STFT,mode=int8,free_heap=%lu,min_free_heap=%lu,model_flash_bytes=%u,arena_bytes=%u,cpu_mhz=%lu,agree_pc=%d/%d,subset_correct=%d/%d\n",
                  (unsigned long)ESP.getFreeHeap(),
                  (unsigned long)ESP.getMinFreeHeap(),
                  (unsigned)flash_model,
                  (unsigned)work_ram,
                  (unsigned long)getCpuFrequencyMhz(),
                  agree_pc, DS2_NUM_BEATS,
                  correct, DS2_NUM_BEATS);
}

void setup() {
    setCpuFrequencyMhz(240);
    stft_init_lut64(&g_lut);
    Serial.begin(115200);
    delay(2000);
    Serial.println("BENCHMARK_START");
    print_chip_meta();
    Serial.println("mode,beat_id,true,pred,t_pre_us,t_inf_us");
    run_mode_fp32();
    run_mode_int8();
    Serial.println("BENCHMARK_DONE");
}

void loop() {
    delay(10000);
}
