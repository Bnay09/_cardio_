/*
 * Arduino IDE deployment sketch — 648-D MLP on ESP32-S3
 *
 * Runs the exported FP32 and INT8 models on the fixed, stratified DS2
 * subset and prints raw timing/memory evidence over Serial (115200).
 * No on-device result is asserted by this source file.
 *
 * Required generated headers in THIS sketch folder:
 *   mlp_weights_fp32.h, mlp_weights_int8.h, ds2_embedded_beats.h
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
#include "mlp_weights_fp32.h"
#include "mlp_weights_int8.h"
#include "ds2_embedded_beats.h"

#ifndef WARMUP_PASSES
#define WARMUP_PASSES 50
#endif
#ifndef TIMED_REPEATS_PER_BEAT
#define TIMED_REPEATS_PER_BEAT 5
#endif

/* Static scratch buffers (working RAM / arena equivalent) */
static float  g_x_norm[648];
static float  g_h1_f32[128];
static float  g_h2_f32[64];
static int8_t g_xq_i8[648];
static int8_t g_h1q_i8[128];
static int8_t g_h2q_i8[64];
static float  g_logits[MLP_NUM_CLASSES];

static void print_chip_meta() {
    esp_chip_info_t ci;
    esp_chip_info(&ci);
    Serial.printf("META,model=MLP_648_128_64_%d,chip_model=%s,cores=%d,rev=%d,cpu_mhz=%lu,sdk=%s,flash_bytes=%lu,psram_bytes=%lu,warmup=%d,repeats_per_beat=%d,n_beats=%d,seed=%d\n",
                  MLP_NUM_CLASSES,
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
#if MLP_NUM_CLASSES == 3
    Serial.println("CLASSES,0=N,1=S,2=V");
#elif MLP_NUM_CLASSES == 2
    Serial.println("CLASSES,0=N,1=SplusV");
#else
#error "Unsupported class count"
#endif
}

static void run_mode_fp32() {
    /* Warm-up */
    volatile int sink = 0;
    for (int w = 0; w < WARMUP_PASSES; ++w) {
        const float *raw = DS2_BEATS_RAW[w % DS2_NUM_BEATS];
        mlp_preprocess_fp32(raw, MLP_IMP_MEDIAN, MLP_SCL_MEAN, MLP_SCL_INV_STD, g_x_norm);
        sink += mlp_infer_fp32(g_x_norm, MLP_W1_F32, MLP_B1_F32, MLP_W2_F32, MLP_B2_F32,
                               MLP_W3_F32, MLP_B3_F32, MLP_NUM_CLASSES, g_h1_f32, g_h2_f32, g_logits);
    }
    (void)sink;

    int agree_pc = 0;
    int correct = 0;
    for (int i = 0; i < DS2_NUM_BEATS; ++i) {
        const float *raw = DS2_BEATS_RAW[i];
        int yt = DS2_TRUE_LABELS[i];
        int last_pred = -1;
        for (int r = 0; r < TIMED_REPEATS_PER_BEAT; ++r) {
            int64_t t0 = esp_timer_get_time();
            mlp_preprocess_fp32(raw, MLP_IMP_MEDIAN, MLP_SCL_MEAN, MLP_SCL_INV_STD, g_x_norm);
            int64_t t1 = esp_timer_get_time();
            int pred = mlp_infer_fp32(g_x_norm, MLP_W1_F32, MLP_B1_F32, MLP_W2_F32, MLP_B2_F32,
                                      MLP_W3_F32, MLP_B3_F32, MLP_NUM_CLASSES, g_h1_f32, g_h2_f32, g_logits);
            int64_t t2 = esp_timer_get_time();
            last_pred = pred;
            Serial.printf("fp32,%d,%d,%d,%ld,%ld\n", i, yt, pred, (long)(t1 - t0), (long)(t2 - t1));
        }
        if (last_pred == DS2_MLP_PC_FP32_PRED[i]) agree_pc++;
        if (last_pred == yt) correct++;
    }

    size_t flash_model = sizeof(MLP_W1_F32) + sizeof(MLP_B1_F32) +
                         sizeof(MLP_W2_F32) + sizeof(MLP_B2_F32) +
                         sizeof(MLP_W3_F32) + sizeof(MLP_B3_F32) +
                         sizeof(MLP_IMP_MEDIAN) + sizeof(MLP_SCL_MEAN) + sizeof(MLP_SCL_INV_STD);
    size_t work_ram = sizeof(g_x_norm) + sizeof(g_h1_f32) + sizeof(g_h2_f32) + sizeof(g_logits);
    Serial.printf("SUMMARY,model=MLP,mode=fp32,free_heap=%lu,min_free_heap=%lu,model_flash_bytes=%u,arena_bytes=%u,cpu_mhz=%lu,agree_pc=%d/%d,subset_correct=%d/%d\n",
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
        mlp_preprocess_fp32(raw, MLP_IMP_MEDIAN, MLP_SCL_MEAN, MLP_SCL_INV_STD, g_x_norm);
        sink += mlp_infer_int8(g_x_norm,
                               MLP_W1_I8, MLP_W1_SCALE, MLP_B1_F32, MLP_ACT0_SCALE,
                               MLP_W2_I8, MLP_W2_SCALE, MLP_B2_F32, MLP_ACT1_SCALE,
                               MLP_W3_I8, MLP_W3_SCALE, MLP_B3_F32, MLP_ACT2_SCALE,
                               MLP_NUM_CLASSES, g_xq_i8, g_h1q_i8, g_h2q_i8, g_logits);
    }
    (void)sink;

    int agree_pc = 0;
    int correct = 0;
    for (int i = 0; i < DS2_NUM_BEATS; ++i) {
        const float *raw = DS2_BEATS_RAW[i];
        int yt = DS2_TRUE_LABELS[i];
        int last_pred = -1;
        for (int r = 0; r < TIMED_REPEATS_PER_BEAT; ++r) {
            int64_t t0 = esp_timer_get_time();
            mlp_preprocess_fp32(raw, MLP_IMP_MEDIAN, MLP_SCL_MEAN, MLP_SCL_INV_STD, g_x_norm);
            int64_t t1 = esp_timer_get_time();
            int pred = mlp_infer_int8(g_x_norm,
                                      MLP_W1_I8, MLP_W1_SCALE, MLP_B1_F32, MLP_ACT0_SCALE,
                                      MLP_W2_I8, MLP_W2_SCALE, MLP_B2_F32, MLP_ACT1_SCALE,
                                      MLP_W3_I8, MLP_W3_SCALE, MLP_B3_F32, MLP_ACT2_SCALE,
                                      MLP_NUM_CLASSES, g_xq_i8, g_h1q_i8, g_h2q_i8, g_logits);
            int64_t t2 = esp_timer_get_time();
            last_pred = pred;
            Serial.printf("int8,%d,%d,%d,%ld,%ld\n", i, yt, pred, (long)(t1 - t0), (long)(t2 - t1));
        }
        if (last_pred == DS2_MLP_PC_FP32_PRED[i]) agree_pc++;
        if (last_pred == yt) correct++;
    }

    size_t flash_model = sizeof(MLP_W1_I8) + sizeof(MLP_W1_SCALE) + sizeof(MLP_B1_F32) +
                         sizeof(MLP_W2_I8) + sizeof(MLP_W2_SCALE) + sizeof(MLP_B2_F32) +
                         sizeof(MLP_W3_I8) + sizeof(MLP_W3_SCALE) + sizeof(MLP_B3_F32) +
                         sizeof(MLP_IMP_MEDIAN) + sizeof(MLP_SCL_MEAN) + sizeof(MLP_SCL_INV_STD);
    size_t work_ram = sizeof(g_x_norm) + sizeof(g_xq_i8) + sizeof(g_h1q_i8) + sizeof(g_h2q_i8) + sizeof(g_logits);
    Serial.printf("SUMMARY,model=MLP,mode=int8,free_heap=%lu,min_free_heap=%lu,model_flash_bytes=%u,arena_bytes=%u,cpu_mhz=%lu,agree_pc=%d/%d,subset_correct=%d/%d\n",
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
