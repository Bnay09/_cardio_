# CARDIO — ESP32-S3-N16R8 INT8 Deployment

This folder deploys the CARDIO **2D-CNN (STFT)** and **648-D MLP** as INT8
models on an **ESP32-S3-N16R8** (16 MB flash, 8 MB octal PSRAM, 240 MHz).

All new work lives under `esp32_deploy/`; the original repository is untouched.

---

## 1. Results (JSON + figures)

Canonical machine-readable results: **`results/results.json`**
Figures: **`results/figures/*.png`** (and vector `.pdf`)

### 1.1 Full DS2 test set through the exact firmware kernels

41,889 MIT-BIH DS2 beats, two leads (MLII/V1), 324 samples @ 360 Hz.
These numbers are produced by compiling the **same C kernels and weight
headers that are flashed**, then running them on the host over the full test
set. They validate model + INT8 arithmetic; they are **not** ESP32 timing.

| Task | Model | Precision | Accuracy | Macro-F1 | ROC-AUC |
|---|---|---:|---:|---:|---:|
| 3-class (N/S/V) | 648-D MLP | FP32 | 78.92% | 51.42% | 0.775 |
| 3-class | 648-D MLP | **INT8** | **78.88%** | **51.44%** | 0.774 |
| 3-class | 2D-CNN STFT | FP32 | 90.97% | 59.70% | 0.897 |
| 3-class | **2D-CNN STFT** | **INT8** | **90.89%** | **59.58%** | 0.896 |
| Binary (N vs S+V) | 648-D MLP | FP32 | 86.17% | 70.07% | 0.839 |
| Binary | 648-D MLP | **INT8** | **86.17%** | **70.10%** | 0.838 |
| Binary | 2D-CNN STFT | FP32 | 92.31% | 77.32% | 0.863 |
| Binary | **2D-CNN STFT** | **INT8** | **92.26%** | **77.44%** | 0.863 |

INT8 vs FP32 prediction agreement: **98.7–99.5%**; accuracy loss ≤ 0.08 pt.

### 1.2 Per-class sensitivity (INT8, full DS2)

| Task | Model | N | S | V |
|---|---|---:|---:|---:|
| 3-class | MLP | 83.4% | 16.0% | 61.9% |
| 3-class | 2D-CNN | 97.4% | 9.4% | 61.7% |
| Binary | MLP | 90.6% | — | 53.7% (ABNORMAL) |
| Binary | 2D-CNN | 98.4% | — | 46.8% (ABNORMAL) |

The rare **S** class remains the hardest, as in the source paper. The 3-class
CNN’s macro-F1 (59.6%) is above the paper’s seed-42 2D-CNN reference (56.2%).

### 1.3 Embedded 60/40-beat subset

The firmware embeds a **class-balanced** DS2 subset (20 beats/class), so its
accuracy is close to balanced accuracy and is much lower than prevalence-
weighted DS2 accuracy. It is a device sanity check, not a performance claim.

| Task | Model | Subset accuracy |
|---|---|---:|
| 3-class | MLP INT8 | 55.0% (60 beats) |
| 3-class | 2D-CNN INT8 | 51.7% (60 beats) |
| Binary | MLP INT8 | 72.5% (40 beats) |
| Binary | 2D-CNN INT8 | 67.5% (40 beats) |

### 1.4 Footprint

| Model | INT8 payload | MACs / beat |
|---|---:|---:|
| 648-D MLP (648→128→64→C) | ~98 KiB | 91,328 |
| 2D-CNN (2×32×32 → 16/32/64/64 → GAP) | ~60 KiB | 3,244,224 |

Both fit internal SRAM; PSRAM is not required.

---

## 2. Firmware images (built)

All four ready-to-flash images have been built and saved in `binaries/`:

| Binary | Size | RAM used | Flash used |
|---|---:|---:|---:|
| `cnn2d_three_class.bin` | 737,744 B | 62,336 B (19.0%) | 737,377 B (23.4%) |
| `mlp_three_class.bin` | 888,160 B | 22,748 B (6.9%) | 887,789 B (28.2%) |
| `cnn2d_binary.bin` | 685,424 B | 62,328 B (19.0%) | 685,057 B (21.8%) |
| `mlp_binary.bin` | 835,856 B | 22,748 B (6.9%) | 835,493 B (26.6%) |

Build metadata (JSON): `results/firmware_build_report.json`.
All four compiled cleanly with PlatformIO (`espressif32@7.0.1`, Arduino
framework, Xtensa toolchain 8.4.0). The flash percentages are measured
against the 3 MB `huge_app` OTA slot, not the full 16 MB.

Target settings in each `platformio.ini`:
`esp32-s3-devkitc-1`, 240 MHz, 16 MB flash, `qio_opi` PSRAM,
`huge_app.csv` partition, `-O3`. Note: the Arduino board variant still prints
its stock name ("DevKitC-1-N8") in the build banner, but the overrides set
16 MB flash + octal PSRAM for the N16R8.

---

## 3. Flash and capture

### 3.1 Find the port
```powershell
[System.IO.Ports.SerialPort]::GetPortNames()
```
Update `upload_port` / `monitor_port` in the relevant `platformio.ini` (the
kit default is COM6).

### 3.2 Flash
```powershell
cd D:\Files\ResearchPapers\ECG\CARDIO\esp32_deploy
.venv\Scripts\python.exe build_firmware.py --task binary --model cnn2d --upload-port COM5
```
or, without rebuilding:
```powershell
cd firmware\cnn2d_esp32s3
& ..\..\..\.venv\Scripts\pio.exe run -t upload --upload-port COM5
```

### 3.3 Capture ≥3 reset runs
```powershell
cd D:\Files\ResearchPapers\ECG\CARDIO
.venv\Scripts\python.exe esp32_com6_kit\capture_com6.py --port COM5 `
  --out esp32_deploy\device_logs\cnn2d_binary_run1.csv
# repeat run2/run3, then repeat for MLP and/or 3-class
```

### 3.4 Analyze real device logs
```powershell
.venv\Scripts\python.exe esp32_com6_kit\analysis\analyze_logs.py `
  --logs esp32_deploy\device_logs --out esp32_deploy\results\device_summary

.venv\Scripts\python.exe esp32_deploy\analyze_results.py `
  --device-json esp32_deploy\results\device_summary_aggregate.json
```

Firmware serial output:
```
BENCHMARK_START
META,model=...,chip_model=...,cpu_mhz=240,...
mode,beat_id,true,pred,t_pre_us,t_inf_us
...
SUMMARY,model=...,mode=fp32|int8,...,agree_pc=...,subset_correct=...
BENCHMARK_DONE
```

---

## 4. Reproduce from scratch

```powershell
cd D:\Files\ResearchPapers\ECG\CARDIO
# dataset already at data/raw/mit-bih-arrhythmia-database-1.0.0
.venv\Scripts\python.exe experiments\33_build_two_lead_dataset.py

# train (CNN uses CUDA when available)
.venv\Scripts\python.exe esp32_deploy\train_models.py --task three_class --device cuda
.venv\Scripts\python.exe esp32_deploy\train_models.py --task binary --device cuda

# export + host-kernel full-DS2 evaluation + figures
.venv\Scripts\python.exe esp32_deploy\run_all.py --task both

# firmware
.venv\Scripts\python.exe esp32_deploy\build_firmware.py --task both
```

Training protocol changes vs. the repository default:
- class-weight exponent **0.75** (between sqrt and inverse frequency);
- MLP up to 200 iterations with early stopping;
- CNN up to 30 epochs, patience 6, best validation macro-F1;
- per-class **logit offsets tuned on validation only** and baked into the
  final bias before export (argmax on-device remains unchanged);
- CNN training on the RTX 4050 via CUDA (`torch 2.14.1+cu130`).

The baseline (unweighted, 15-epoch) results are archived in
`results/results_baseline_unweighted.json` for comparison.

---

## 5. Honest limitations

- No ESP32 serial port was detected in this session, so **physical flashing,
  latency, heap high-water, and power are still pending**. `device_capture`
  in `results.json` is `PENDING` until real logs are merged.
- The models classify pre-segmented beats with ground-truth R-peaks; they do
  not acquire ECG, detect QRS complexes, or implement alarms.
- The embedded subset is deliberately balanced and small; full DS2 is the
  meaningful accuracy number.
- INT8 uses portable C kernels (no ESP-DL/vector AI instructions), so INT8 is
  primarily a storage win; physical speed must be measured.
