# ESP32 INT8 Deployment Package (Causal Two-Lead ECG MLP)

This folder contains standalone, zero-dependency ANSI C artifacts for benchmarking the most computationally efficient causal three-class ECG heartbeat classifier (`664 → 128 → 64 → 3` ReLU MLP; `93,571` parameters; `93,376` MACs/beat) on an **ESP32** (Arduino IDE or PlatformIO / ESP-IDF).

> **Important integrity note:** On-device ESP32 execution latency, SRAM consumption, and power draw have **not yet been measured** on physical microcontroller hardware. All numbers in the NCCI 2026 manuscript are desktop CPU measurements (`Intel Xeon @ 2.60 GHz`, single-threaded) paired with exact simulated per-channel symmetric INT8 quantization on held-out MIT-BIH DS2 (`n = 41,889` beats).

## Files

| File | Description | DS2 3-Class Performance (`seed=42`, INT8) | Flash Weights | Peak Act. RAM |
| :--- | :--- | :--- | ---: | ---: |
| `ecg_mlp_best_e2_int8.h` | **Recommended balanced checkpoint** (`beat_z` waveform + robust-scaled 16 causal RR/template features, `MLP`, unweighted CE, `s42`) | Acc `93.91%`, MF1 `77.74%`, `S` rec `46.6%`, `V` F1 `84.4%`, false `S` `65.0 /h` (3-seed mean MF1: `71.51% ± 5.76%`, mean Δ vs. FP32: `+0.02 pp`) | `91.4 KB` | `< 2 KB` (`int8`) / `3.3 KB` (`fp32`) |
| `ds2_test_vectors_best.h` | 10 authentic DS2 test beats (`3 N, 3 S, 4 V`) + reference INT8 predictions matching `ecg_mlp_best_e2_int8.h` | Bit-exact verification (`10/10`) | — | — |
| `ecg_mlp_early_int8.h` | High-`S`-recall PyTorch early-concat checkpoint (logit-adjusted CE, `τ=0.6`, `s42`) | Acc `85.48%`, MF1 `66.06%`, `S` rec `62.3%` (3-seed mean `63.9% ± 7.7%`, `no232 = 39.1%`, Δ vs. FP32: `−0.07 pp`) | `91.4 KB` | `< 2 KB` |
| `ds2_test_vectors.h` | 10 reference beats matching `ecg_mlp_early_int8.h` | Bit-exact verification (`10/10`) | — | — |
| `ecg_mlp_early_ce_int8.h` | Unweighted CE PyTorch early-concat variant (`StandardScaler` baseline comparison) | 3-seed mean MF1 `57.87%` (Δ vs. FP32: `+0.06 pp`) | `91.4 KB` | `< 2 KB` |
| `esp32_mlp_benchmark.ino` | Arduino IDE / PlatformIO sketch: verifies `10/10` reference predictions, runs `50` warm-up + `300` timed `B = 1` repeats via `esp_timer_get_time()`, prints mean / median / P95 latency & free heap | — | — | — |

## Quick Start (Arduino IDE)

1. Create a folder named `esp32_mlp_benchmark` and copy `esp32_mlp_benchmark.ino`, `ecg_mlp_best_e2_int8.h`, and `ds2_test_vectors_best.h` into it.
2. In `esp32_mlp_benchmark.ino`, point the two `#include` lines to `ecg_mlp_best_e2_int8.h` and `ds2_test_vectors_best.h` (or keep the defaults to test the high-`S`-recall `τ=0.6` model).
3. Select your board (e.g., **ESP32 Dev Module**, 240 MHz, `-O2` or `-O3`), flash, and open Serial Monitor at **115200 baud**.
4. Confirm `Bit-exact reference match: 10 / 10` and record the reported **mean, median, and P95** single-beat latency plus compiler flag / IDF version.
5. **For full end-to-end streaming inference on ESP32:** replace the offline zero-phase `sosfiltfilt` bandpass/notch filter with a causal biquad SOS cascade (2nd-order sections) and pair with a real-time Pan-Tompkins R-peak detector; measure both stages separately (`t_preproc + t_model = t_e2e`) alongside classifier-only time.
