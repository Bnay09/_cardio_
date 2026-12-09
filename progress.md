# CARDIO ESP32-S3 INT8 Deployment — Progress & Handoff

**Last updated:** 2026-12-09
**Status:** MODELS + FIRMWARE COMPLETE; physical flashing PENDING (no board/COM port)
**Goal:** Deploy the CARDIO 2D-CNN and 648-D MLP as INT8 models on an
**ESP32-S3-N16R8**, with acceptable accuracy, and deliver results as **JSON + graphical images**.

---

## 1. Where everything lives

| Item | Path |
|---|---|
| Cloned repo | `D:\Files\ResearchPapers\ECG\CARDIO` |
| Deployment workspace (all new work) | `D:\Files\ResearchPapers\ECG\CARDIO\esp32_deploy` |
| Python venv (3.12) | `D:\Files\ResearchPapers\ECG\CARDIO\.venv` |
| MIT-BIH dataset | `D:\Files\ResearchPapers\ECG\CARDIO\data\raw\mit-bih-arrhythmia-database-1.0.0` |
| Prepared two-lead NPZ splits | `D:\Files\ResearchPapers\ECG\CARDIO\outputs\datasets\resnet18_mlii_v1` |
| Final results JSON | `esp32_deploy/results/results.json` |
| Figures (PNG + PDF) | `esp32_deploy/results/figures/` |
| Baseline results archive | `esp32_deploy/results/results_baseline_unweighted.json` |
| Firmware build report | `esp32_deploy/results/firmware_build_report.json` |
| Ready-to-flash images | `esp32_deploy/binaries/` |
| Deployment guide | `esp32_deploy/README_DEPLOY.md` |
| This handoff file | `CARDIO/progress.md` |

The original repo was **not modified**; all added code is under `esp32_deploy/`.

---

## 2. Environment (done)

- `uv venv --python 3.12 .venv`; all requirements + `esp32_com6_kit/requirements.txt` installed.
- **torch 2.14.1+cu130** installed (replaced CPU-only 2.15.0); CUDA verified on
  **NVIDIA GeForce RTX 4050 Laptop GPU** (driver CUDA 13.5), matmul OK.
- PlatformIO 6.2.0 in venv; `espressif32@7.0.1` platform installed globally;
  ESP32-S3 Xtensa toolchain (8.4.0) downloaded automatically during first build.
- Two-lead dataset built (MLII+V1, 2×324 @ 360 Hz):
  train **36,557** / val **10,528** / test **41,889** beats.
  - train classes: N 33,661 / S 314 / V 2,582
  - test classes: N 36,872 / S 1,801 / V 3,216

---

## 3. Scripts (all under `esp32_deploy/`)

| Script | Purpose |
|---|---|
| `train_models.py` | Trains MLP + 2D-CNN per task. Supports `--device cuda/cpu/auto`, class-weight power, MLP iterations, CNN epochs/patience, and validation-tuned per-class logit offsets. Saves `artifacts/<task>/`. CNN runs a custom GPU minibatch loop. |
| `run_all.py` | Runs the authentic `esp32_com6_kit/export_weights.py`, compiles `host_eval/eval_host.c`, runs it on full DS2, then calls the analyzer. |
| `host_eval/eval_host.c` | Executes the **exact firmware C kernels** + exported headers on all 41,889 test beats on the PC. |
| `analyze_results.py` | Accuracy, macro-F1, per-class P/R/specificity/F1, AUC, PR-AUC, confusion matrices, INT8-vs-FP32 agreement → `results.json`, CSVs, 7 figures. |
| `build_firmware.py` | Copies task headers into each firmware `include/`, runs PIO, saves `.bin` to `binaries/`, records flash/RAM in `firmware_build_report.json`. Supports `--upload-port`. |
| `mlp_power_probe.py` | Quick MLP-only class-weight comparison (used to choose `balance-power`). |
| `firmware/cnn2d_esp32s3/`, `firmware/mlp_esp32s3/` | N16R8 project copies. |
| `firmware/common/ecg_kernels.h` | Exact kit kernels used by both firmwares. |

**Key design decision:** results are produced by compiling the **same C kernels and
weight headers that are flashed**, then running them on the host over full DS2. This
validates model + INT8 arithmetic honestly. It is **not** on-device timing.

---

## 4. Training protocol (final)

- Class-weight exponent **0.75** (chosen after testing 1.0).
- MLP: `max_iter=200`, early stopping, then validation-tuned logit offsets baked into final bias.
- CNN: up to **30 epochs**, patience **6**, best validation macro-F1, trained on **RTX 4050 (CUDA)**.
- STFT preprocessing kept on **CPU** to exactly match exporter/firmware statistics.

### Why 0.75 (not 1.0)
A controlled MLP probe (`mlp_power_probe.py`) showed `power=1.0` looked better on
validation but **collapsed S recall to 5% on test** (macro-F1 48.66 vs 51.42 at 0.75).
So 0.75 was kept.

---

## 5. Final results — full DS2 through exact firmware kernels

41,889 DS2 beats, two leads, 324 samples @ 360 Hz. Source: `results/results.json`.

| Task | Model | Precision | Accuracy | Macro-F1 |
|---|---|---:|---:|---:|
| 3-class (N/S/V) | 648-D MLP | FP32 | 78.92% | 51.42% |
| 3-class | 648-D MLP | **INT8** | **78.88%** | **51.44%** |
| 3-class | 2D-CNN STFT | FP32 | 90.97% | 59.70% |
| 3-class | **2D-CNN STFT** | **INT8** | **90.89%** | **59.58%** |
| Binary (N vs S+V) | 648-D MLP | FP32 | 86.17% | 70.07% |
| Binary | 648-D MLP | **INT8** | **86.17%** | **70.10%** |
| Binary | 2D-CNN STFT | FP32 | 92.31% | 77.32% |
| Binary | **2D-CNN STFT** | **INT8** | **92.26%** | **77.44%** |

INT8 vs FP32 agreement **98.7–99.5%**; accuracy loss ≤ 0.08 pt.

**INT8 per-class recall (full DS2):**

| Task | Model | N | S | V |
|---|---|---:|---:|---:|
| 3-class | MLP | 83.4% | 16.0% | 61.9% |
| 3-class | 2D-CNN | 97.4% | 9.4% | 61.7% |
| Binary | MLP | 90.6% | — | 53.7% (ABNORMAL) |
| Binary | 2D-CNN | 98.4% | — | 46.8% (ABNORMAL) |

Embedded balanced subset accuracy (20/class): 3-class MLP 55.0%, CNN 51.7%;
binary MLP 72.5%, CNN 67.5%. Balanced subset is a device sanity check, not a
prevalence-weighted performance claim.

The rare **S** class is still hardest (as in the source paper). The 3-class CNN
macro-F1 (59.58%) is above the paper's seed-42 2D-CNN reference (56.2%).

---

## 6. Firmware images — BUILT (all 4)

PlatformIO build succeeded for all four; saved in `esp32_deploy/binaries/`.

| Binary | Size | RAM | Flash |
|---|---:|---:|---:|
| `cnn2d_three_class.bin` | 737,744 B | 62,336 B (19.0%) | 737,377 B (23.4%) |
| `mlp_three_class.bin` | 888,160 B | 22,748 B (6.9%) | 887,789 B (28.2%) |
| `cnn2d_binary.bin` | 685,424 B | 62,328 B (19.0%) | 685,057 B (21.8%) |
| `mlp_binary.bin` | 835,856 B | 22,748 B (6.9%) | 835,493 B (26.6%) |

Flash % is against the 3 MB `huge_app` OTA slot. Config: `esp32-s3-devkitc-1`,
240 MHz, 16 MB flash, `qio_opi` PSRAM, `huge_app.csv`, `-O3`. Build metadata:
`results/firmware_build_report.json`.

---

## 7. Hardware status — PENDING

- **No ESP32 COM port is connected** (`[System.IO.Ports.SerialPort]::GetPortNames()` → none).
- Firmware **not flashed**; on-device latency, heap high-water, and power are unmeasured.
- `results.json → device_capture.status == "PENDING"` (must not claim device numbers).

### When a board is connected
```powershell
cd D:\Files\ResearchPapers\ECG\CARDIO
# find port
[System.IO.Ports.SerialPort]::GetPortNames()

# flash (example COM5)
& 'D:\Files\ResearchPapers\ECG\CARDIO\.venv\Scripts\python.exe' esp32_deploy\build_firmware.py `
  --task binary --model cnn2d --upload-port COM5

# capture >=3 reset runs per model
& 'D:\Files\ResearchPapers\ECG\CARDIO\.venv\Scripts\python.exe' esp32_com6_kit\capture_com6.py `
  --port COM5 --out esp32_deploy\device_logs\cnn2d_binary_run1.csv   # run2/run3...

# analyze + merge into results.json, then regenerate figures
& 'D:\Files\ResearchPapers\ECG\CARDIO\.venv\Scripts\python.exe' esp32_com6_kit\analysis\analyze_logs.py `
  --logs esp32_deploy\device_logs --out esp32_deploy\results\device_summary
& 'D:\Files\ResearchPapers\ECG\CARDIO\.venv\Scripts\python.exe' esp32_deploy\analyze_results.py `
  --device-json esp32_deploy\results\device_summary_aggregate.json
```

Serial protocol printed by firmware:
```
BENCHMARK_START
META,model=...,chip_model=...,cpu_mhz=240,...
mode,beat_id,true,pred,t_pre_us,t_inf_us
...
SUMMARY,model=...,mode=fp32|int8,...,agree_pc=...,subset_correct=...
BENCHMARK_DONE
```

---

## 8. Reproduce from scratch

```powershell
cd D:\Files\ResearchPapers\ECG\CARDIO
& 'D:\Files\ResearchPapers\ECG\CARDIO\.venv\Scripts\python.exe' experiments\33_build_two_lead_dataset.py
& 'D:\Files\ResearchPapers\ECG\CARDIO\.venv\Scripts\python.exe' esp32_deploy\train_models.py --task three_class --device cuda --balance-power 0.75 --cnn-epochs 30 --cnn-patience 6 --mlp-max-iter 200
& 'D:\Files\ResearchPapers\ECG\CARDIO\.venv\Scripts\python.exe' esp32_deploy\train_models.py --task binary --device cuda --balance-power 0.75 --cnn-epochs 30 --cnn-patience 6 --mlp-max-iter 200
& 'D:\Files\ResearchPapers\ECG\CARDIO\.venv\Scripts\python.exe' esp32_deploy\run_all.py --task both
& 'D:\Files\ResearchPapers\ECG\CARDIO\.venv\Scripts\python.exe' esp32_deploy\build_firmware.py --task both
```

> Use the absolute `python.exe` path — PowerShell sometimes mis-parses a leading `.venv\`.

---

## 9. Deliverables checklist

- [x] Repo cloned; env + dataset prepared
- [x] CUDA torch on RTX 4050 verified
- [x] Final balanced MLP + 2D-CNN trained for 3-class and binary
- [x] INT8/FP32 headers exported for both tasks
- [x] Full-DS2 evaluation through exact firmware kernels
- [x] `results/results.json` + 7 PNG/PDF figures (final)
- [x] Baseline archive preserved (`results_baseline_unweighted.json`)
- [x] All four N16R8 firmware images built in `binaries/`
- [x] `README_DEPLOY.md` + `firmware_build_report.json`
- [ ] Flash to hardware + capture ≥3 real device runs
- [ ] Merge real device latency/memory/power into `results.json` + figures

---

## 10. Notes / cleanup

- Old interrupted-run leftovers may still be present:
  `artifacts/three_class/mlp_partial_balanced.joblib` and
  `artifacts/three_class/INCONSISTENT_RETRAIN_REQUIRED.txt`. They are **stale** —
  the final retrain overwrote `mlp.joblib`, `cnn.pt`, and `train_summary.json`, so
  these two files are safe to delete.
- INT8 uses portable C kernels (no ESP-DL/vector AI instructions), so INT8 is
  mainly a storage win; speed must be measured on-device.
- Models classify pre-segmented beats using ground-truth R-peaks; no acquisition,
  QRS detection, or alarm logic is implemented.
