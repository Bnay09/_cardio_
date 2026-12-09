# ESP32-S3 COM6 Deployment Kit (Best Model First: 2D-CNN STFT, then MLP)

This folder deploys the paper's models on a physical **ESP32-S3** on **COM6**,
measures real on-device latency/memory from raw serial logs, and feeds the
numbers into the revised IEEE manuscript (`final_submission/`).

**Hard Rules (from the task prompt):**
1. **Zero fabrication** — every on-device number in the paper must come from a
   raw serial log captured from COM6 in this session (`./logs/*.csv`).
2. **Honest blocker stopping** — on failure, stop, show the exact error, try at
   most 3 documented fixes; never silently substitute model/board/settings.
3. **Moderated claims** — no "edge-ready"/"real-time"/"clinical" beyond what was
   measured; isolated beat classification with ground-truth R-peaks.
4. **Double-blind** — no author names, no repo links ("code released upon
   acceptance"), blank author block, stripped metadata.
5. **Non-destructive** — original files are never modified; all work is in this
   new folder.

> **Environment note:** The cloud sandbox used to prepare this kit is Linux
> without USB/COM6 access, so flashing/capture must run on the Windows PC where
> the ESP32-S3 is attached. Nothing here fabricates on-device numbers.

## Model order (Step 1 justification, 5 lines)
1. **2D-CNN (STFT) first** — highest macro-F1 in both tasks (78.34% binary,
   56.17% 3-class seed-42) and smallest saved artifact (0.241 MB), so it is the
   "best model" to validate on-device.
2. Its 60,739 params / 3.24M MACs fit ESP32-S3 flash easily; the on-device STFT
   (2×17 64-pt FFTs + resize) is the main extra cost and is timed separately.
3. **MLP second** — fewest MACs (91.3k) and simplest preprocessing, providing a
   low-compute reference point for the Pareto discussion.
4. Both firmwares time preprocessing (`t_pre_us`) and inference (`t_inf_us`)
   separately via `esp_timer_get_time()` after warm-up passes.
5. Selection is by measured fit + preprocessing cost + deployability, **not**
   by seed-42 accuracy alone (seed-42 2D-CNN is ~2 SD above its 3-seed mean).

## Steps (Windows PC)
```powershell
# 0. Install tools (only with approval)
pip install -r requirements.txt

# 1. Export weights + embedded DS2 subset (best model first)
#    If NPZ splits do not exist, build them first on a networked PC:
#      python ..\experiments\33_build_two_lead_dataset.py
python export_weights.py --data-dir ..\outputs\datasets\resnet18_mlii_v1 `
  --cnn-checkpoint <path\to\cnn2d_seed42.pt> `
  --cnn-preprocess <path\to\stft32_mlii_v1\preprocessing.json> `
  --mlp-checkpoint <path\to\three_class_MLP.joblib> `
  --task three_class --seed 42 --n-per-class 20 --select-seed 20261210
#    The MLP joblib may be experiment 50's bundle {model, imputer, scaler};
#    bundled preprocessing is detected automatically. Without a bundle,
#    train-only preprocessing is recomputed. For the primary 2D-CNN, pass its
#    preprocessing.json so raw-lead and spectrogram normalization match the
#    supplied checkpoint. Omit it only for the legacy Part-D protocol.
#    For binary export, use binary checkpoints and --task binary (experiment
#    41 uses the same stft32_mlii_v1/preprocessing.json).
#    Alternative when checkpoints are unavailable (trains Part-D seed-42
#    float32 models; do NOT call the resulting checkpoint the primary FP16-
#    cached paper checkpoint):
#      python export_weights.py --data-dir ..\outputs\datasets\resnet18_mlii_v1 `
#        --train-missing --task three_class

# 2. Host tests (optional, no hardware; gcc + numpy)
gcc -std=c11 -O2 -Wall -Wextra -Ifirmware\common host_test\test_kernels.c -o host_test\test_kernels.exe -lm
.\host_test\test_kernels.exe
gcc -std=c11 -O2 -Wall -Wextra -Ifirmware\common host_test\test_int8_kernels.c -o host_test\test_int8_kernels.exe -lm
.\host_test\test_int8_kernels.exe
python host_test\verify_stft_numpy.py
python host_test\verify_inference_numpy.py

# 3. Flash best model (2D-CNN) to COM6, then capture >=3 raw runs
.\build_flash.ps1 -Model cnn2d -Port COM6
python capture_com6.py --port COM6 --out logs\cnn2d_run1.csv
python capture_com6.py --port COM6 --out logs\cnn2d_run2.csv
python capture_com6.py --port COM6 --out logs\cnn2d_run3.csv

# 4. Flash MLP and capture >=3 raw runs
.\build_flash.ps1 -Model mlp -Port COM6
python capture_com6.py --port COM6 --out logs\mlp_run1.csv
python capture_com6.py --port COM6 --out logs\mlp_run2.csv
python capture_com6.py --port COM6 --out logs\mlp_run3.csv

# 5. Analyze logs -> summary tables for the manuscript
python analysis\analyze_logs.py --logs logs --out analysis\summary
```

## Firmware
- `firmware/common/ecg_kernels.h` — zero-dependency C kernels: 648-D MLP
  (FP32 + INT8) and 2D-CNN on exact STFT (FP32 + INT8, BN-folded).
- `firmware/cnn2d_esp32s3/` — PlatformIO project (ESP32-S3, 240 MHz, `-O3`).
- `firmware/mlp_esp32s3/` — PlatformIO project (same settings).
- Serial protocol: `META,...` / `mode,beat_id,true,pred,t_pre_us,t_inf_us` /
  `SUMMARY,...` / `BENCHMARK_DONE`. Power is **not** measured unless a meter
  is attached (state this in the paper).
- Raw evidence = `logs/*_run*.csv` captured from COM6. The exporter's
  `logs/export_manifest.json` and `logs/embedded_beats_selection.csv` are
  metadata, not measurement logs; the analyzer skips files without SUMMARY.
- `analysis/summary_tables.csv` (per reset run),
  `analysis/summary_aggregate.csv` (pooled median/P95 + three-run spread), and
  `analysis/summary.md` are recomputed from raw logs only. INT8 uses per-channel
  weight scales and training-calibrated activation scales (`max_abs/127`).
  Do not type on-device numbers into the manuscript by hand.

## Arduino IDE deployment (separate 2D-CNN and MLP folders)
- `arduino_ide/cnn2d_esp32s3/cnn2d_esp32s3.ino` — self-contained 2D-CNN
  sketch (on-device STFT + FP32/INT8 inference).
- `arduino_ide/mlp_esp32s3/mlp_esp32s3.ino` — self-contained 648-D MLP sketch
  (median-impute/z-scale preprocessing + FP32/INT8 inference).
- Export authentic headers first, then run
  `python arduino_ide\prepare_sketches.py` to copy them into both sketch folders.
  The script writes SHA-256 manifests and refuses to invent missing weights.
- Arduino IDE board settings, capture procedure, memory/flash estimates, and
  limitations are in `arduino_ide/README.md`; the detailed FP32/INT8/PSRAM/
  dual-model verdict is in `arduino_ide/FEASIBILITY.md`.
- Arduino `.ino` host syntax/runtime checks passed in the preparation sandbox;
  physical latency, RAM, agreement, recall, and power remain
  **[PENDING: COM6 capture]**.

## Failure handling
If compilation/flashing/capture fails, stop after at most three documented
fixes and preserve the exact error text. Do not substitute another board,
port, model, precision, or fabricated timing. Common checks: (1) close any
other COM6 monitor, (2) verify `COM6` in Device Manager and both
`platformio.ini` files, (3) install `espressif32`/Arduino packages and press
EN/reset while the capture script is listening.

## Manuscript
- `final_submission/` — revised IEEE PDF/DOCX/TEX (new title, ≤250-word
  abstract, Step 5(c)–(n) fixes, ESP32-S3 subsection with `[PENDING: COM6]`
  table until real logs are uploaded), anonymous point-by-point response,
  `CHANGELOG.md`, and `SUBMISSION_CHECKLIST.md`.
