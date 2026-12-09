# Arduino IDE deployment — separate 2D-CNN and MLP sketches

These sketches deploy the two models from the **first submitted paper / revised
manuscript**, not the later causal-RR models:

| Folder | Model | Input | FP32 / INT8 inference | Preprocessing timed separately |
|---|---|---|---|---|
| `cnn2d_esp32s3/cnn2d_esp32s3.ino` | 2D-CNN (STFT), 60,674 / 60,739 parameters | 2 × 324 raw MLII/V1 samples | Yes / Yes | On-device STFT + normalization |
| `mlp_esp32s3/mlp_esp32s3.ino` | 648 → 128 → 64 → C ReLU MLP | 2 × 324 flattened to 648 values | Yes / Yes | Median imputation + z-scaling |

Each sketch runs a fixed stratified DS2 subset (20 beats/class, seed 20261210 by
default), prints per-repeat timings and a summary over **115200 baud**, and uses
no dynamic allocation inside the timed loops. **These are deployment/benchmark
sketches, not a live ECG monitor:** the R peaks are supplied, the post-R window
is 600 ms, and no QRS detector, electrode acquisition, or clinical alarming is
implemented.

## 1. Export authentic headers

Run from `esp32_com6_kit` on the computer that has the authentic MIT-BIH splits
and trained checkpoints:

```powershell
python export_weights.py `
  --data-dir ..\outputs\datasets\resnet18_mlii_v1 `
  --cnn-checkpoint <path\to\cnn2d_seed42.pt> `
  --cnn-preprocess <path\to\stft32_mlii_v1\preprocessing.json> `
  --mlp-checkpoint <path\to\three_class_MLP.joblib> `
  --task three_class --seed 42 --n-per-class 20 --select-seed 20261210

python arduino_ide\prepare_sketches.py
```

For the binary task, use the corresponding binary checkpoints and
`--task binary`. If `--train-missing` is used, the result is a newly trained
Part-D float32 model, **not** the primary FP16-cached paper checkpoint.

Do **not** use the older `revision/esp32_export/ecg_mlp_*.h` files: those are a
different 664-D causal/RR model and are incompatible with this 648-D sketch.

The preparation script copies only the exporter's authentic headers:

- CNN: `cnn2d_weights_fp32.h`, `cnn2d_weights_int8.h`, `ds2_embedded_beats.h`
- MLP: `mlp_weights_fp32.h`, `mlp_weights_int8.h`, `ds2_embedded_beats.h`

It also refreshes each sketch's `ecg_kernels.h` and writes an export-header
SHA-256 manifest. No weights or DS2 measurements are invented by the script.

## 2. Arduino IDE settings

1. Install **Arduino IDE 2.x** and the **esp32 by Espressif Systems** board
   package (3.x is suitable for ESP32-S3).
2. Open the `.ino` from its own folder; keep all `.h` files beside it.
3. Select the actual ESP32-S3 board (for example **ESP32S3 Dev Module** or the
   vendor's board definition), the correct upload/serial port, **240 MHz**, and
   the module's real flash size. PSRAM is optional; these kernels do not require
   it. Use a partition scheme with enough app space (the default 4 MB schemes
   normally suffice for one sketch at a time).
4. If the Serial Monitor is blank on a native-USB board, toggle **USB CDC On
   Boot** or use the board's UART port. Press EN/reset after opening the monitor.
5. Upload, then open Serial Monitor at **115200 baud**. Capture at least three
   independent reset runs per model from the Windows PC where the board is on
   COM6:

```powershell
python ..\capture_com6.py --port COM6 --out ..\logs\cnn2d_run1.csv
# Reset the board between runs; repeat for run2/run3, then do the same for mlp.
```

The sketch prints `BENCHMARK_START`, per-mode timing rows, `SUMMARY` rows,
`BENCHMARK_DONE`, plus a `BUILD` row. For the binary sklearn MLP, the exporter
expands its single sigmoid output `z` to `[-z/2, +z/2]`, preserving its
positive-class decision while using the firmware's normal two-class argmax.
Arduino IDE normally uses the core's
default optimization (`-Os` in many releases), which is **not** the paper's
PlatformIO `-O3` setting. Report the actual build settings when comparing
latency; do not relabel Arduino timings as `-O3` runs.

For a resource-by-resource architecture, memory, FP32/INT8, dual-model, and
validation-status analysis, see **[FEASIBILITY.md](FEASIBILITY.md)**.

## Can an ESP32-S3 handle these models?

**Yes, both are feasible for single-beat inference from a memory standpoint, and
both can be implemented on a typical ESP32-S3-WROOM-1/DevKitC-1-class board. The
2D-CNN is the demanding model; actual latency still requires COM6 measurement.**

- **ESP32-S3 resources:** dual-core Xtensa LX7 up to 240 MHz, 512 KB on-chip
  SRAM, single-precision FPU, and commonly 4–16 MB external flash depending on
  the module. PSRAM is not required by these sketches.
- **MLP:** 91,523 FP32 parameters (about 358 KiB of weights before preprocessing
  constants) and about 91.3k MACs/beat. INT8 weights are about 90 KiB plus
  scales/biases/preprocessing. Static activation scratch is only a few KiB;
  this is the easy model to fit.
- **2D-CNN:** 60,674 binary / 60,739 three-class parameters, about 237 KiB of
  FP32 weights and 3.24M MACs/beat, plus two 64-point FFTs per STFT frame and
  spectrogram resizing. The FP32 scratch arrays in this sketch total roughly
  35 KiB, and both FP32/INT8 scratch globals together are roughly 43 KiB,
  before the Arduino task stack and runtime. INT8 lowers weight/scratch storage
  but is not automatically faster with these portable C kernels; the ESP32-S3
  AI SIMD instructions are not being used here.
- **Flash:** one sketch contains FP32 + INT8 weights and a 60-beat float32 DS2
  subset. The DS2 subset alone is about 156 kB. Keep each model in its own
  sketch as provided and use a board/partition with adequate app space; check
  the actual Arduino compile/link report.
- **Timing:** fitting in flash/RAM does not prove "real-time." The 2D-CNN's STFT
  and convolution cost must be measured on the physical board. The mandatory
  600 ms post-R buffering is additional to preprocessing + inference.
- **Clinical scope:** isolated beats with supplied R peaks only; no automated
  QRS detection, external validation, power measurement, or clinical-alarm
  validation is provided.

All on-device latency, RAM, agreement, recall, and power cells therefore remain
**[PENDING: COM6 capture]** until raw logs are collected and analyzed.
