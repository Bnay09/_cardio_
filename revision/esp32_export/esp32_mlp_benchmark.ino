/* ESP32 Single-Beat INT8 ECG MLP Benchmark (Arduino IDE / PlatformIO)
 * Drop ecg_mlp_early_int8.h and ds2_test_vectors.h in the same folder.
 * Records 50 warm-up + 300 timed single-beat invocations using esp_timer_get_time().
 */
#include <Arduino.h>
#include "esp_timer.h"
#include "ecg_mlp_best_e2_int8.h"
#include "ds2_test_vectors_best.h"

void setup() {
  Serial.begin(115200);
  delay(1500);
  Serial.println("=== ESP32 INT8 Early-Concat ECG MLP Benchmark ===");
  Serial.printf("Chip: %s | CPU: %u MHz | Free heap: %u B\n",
                ESP.getChipModel(), ESP.getCpuFreqMHz(), ESP.getFreeHeap());

  float logits[3];
  int match = 0;
  for (int i = 0; i < N_TEST_BEATS; ++i) {
    int p = ecg_mlp_int8_predict(TEST_BEATS[i], logits);
    if (p == TEST_REF_PRED[i]) match++;
    Serial.printf("Beat %d: true=%d ref_int8=%d esp32=%d logits=[%.2f, %.2f, %.2f]\n",
                  i, TEST_LABELS[i], TEST_REF_PRED[i], p, logits[0], logits[1], logits[2]);
  }
  Serial.printf("Bit-exact reference match: %d / %d\n", match, N_TEST_BEATS);

  // 50 warm-up + 300 timed repeats (B = 1)
  for (int w = 0; w < 50; ++w) ecg_mlp_int8_predict(TEST_BEATS[w % N_TEST_BEATS], logits);
  double sum_us = 0.0, times[300];
  for (int r = 0; r < 300; ++r) {
    int64_t t0 = esp_timer_get_time();
    ecg_mlp_int8_predict(TEST_BEATS[r % N_TEST_BEATS], logits);
    int64_t t1 = esp_timer_get_time();
    times[r] = (double)(t1 - t0);
    sum_us += times[r];
  }
  // Simple sort for median and P95
  for (int i = 0; i < 299; ++i)
    for (int j = i + 1; j < 300; ++j)
      if (times[j] < times[i]) { double tmp = times[i]; times[i] = times[j]; times[j] = tmp; }
  Serial.printf("B=1 Classifier latency (300 repeats): mean=%.3f ms | median=%.3f ms | P95=%.3f ms\n",
                (sum_us / 300.0) / 1000.0, times[150] / 1000.0, times[285] / 1000.0);
  Serial.printf("Free heap after run: %u B\n", ESP.getFreeHeap());
}

void loop() { delay(10000); }
