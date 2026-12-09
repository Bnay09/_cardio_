# Host Validation Results (No ESP32 Hardware)

These tests validate the exported-kernel software only. They are **not** on-device
ESP32-S3 measurements and must not be cited as COM6 latency/RAM evidence.

Environment used for these checks: Linux x86_64, `gcc/g++ 12.2.0`, Python 3.11
with NumPy. Physical ESP32-S3/COM6 access was unavailable.

## Executed checks

1. **C smoke test** (`host_test/test_kernels.c`)
   - Result: `HOST TEST PASS`
2. **Sparse exact INT8 kernel test** (`host_test/test_int8_kernels.c`)
   - Result: `INT8 KERNEL TEST PASS`
   - MLP FP32/INT8 argmax agreement: 1/1 test vector
   - CNN FP32/INT8 argmax agreement: 1/1 test vector
   - Maximum INT8 logit discrepancy: `3.73e-9` (MLP), `2.38e-7` (CNN)
3. **STFT C vs independent NumPy** (`host_test/verify_stft_numpy.py`)
   - `max_abs_err=3.99e-06`, `mean_abs_err=4.54e-07`
   - Result: `STFT REGRESSION PASS`
4. **Random-weight FP32/INT8 inference vs independent NumPy**
   (`host_test/verify_inference_numpy.py`)
   - MLP FP32 max error `1.19e-7`; CNN FP32 max error `1.19e-7`
   - MLP INT8 logits exact; CNN INT8 logits exact
   - Result: `RANDOM INFERENCE REGRESSION PASS`
5. **Firmware syntax with generated-header stubs**
   - Both `main.cpp` files passed `g++ -std=gnu++11 -O3 -Wall -Wextra -fsyntax-only`.
   - This is not a PlatformIO/ESP-IDF build and does not replace COM6 flashing.
6. **Exporter synthetic-input integration**
   - A fake MLP bundle and fake CNN checkpoint exercised both legacy and direct
     `--cnn-preprocess` branches, header writing, activation-scale semantics,
     selection CSV, and manifest generation.
   - Result: `DIRECT_EXPORT_TEST PASS`
   - This validates control flow only; it does **not** validate paper accuracy or
     substitute for authentic MIT-BIH data/checkpoints.
7. **Analyzer synthetic-log integration**
   - Two synthetic complete logs exercised per-run and aggregate CSV/Markdown
     generation, agreement parsing, FP32/INT8 agreement, per-class recalls,
     median/P95 timing, and reset-run spread.
   - Synthetic logs were written under `/tmp` and are not deliverables.
8. **Arduino IDE sketch host syntax and execution smoke tests**
   - Both separate `.ino` sketches passed `g++ -std=gnu++11 -O3 -Wall -Wextra
     -fsyntax-only` with ESP32 Arduino API stubs.
   - Full-shape generated-header stubs also linked into host executables, ran
     setup/warm-up/FP32/INT8 loops, printed both SUMMARY rows and reached
     `BENCHMARK_DONE` for each model.
   - These are host compiler/runtime smoke tests only, not an ESP32 Arduino
     core build and not physical-board validation.
9. **Binary sklearn MLP output-head regression**
   - `MLP_BINARY_HEAD_EXPANSION PASS`
   - `MLP_BINARY_ARGMAX_100_CASES PASS`
   - The exporter now expands a binary single-sigmoid output `z` to
     `[-z/2, +z/2]`; this preserves all 100 tested `z > 0` decisions while
     preventing the firmware from reading a nonexistent second output row.
10. **Generated C float-literal regression**
   - `C_FLOAT_LITERAL_EXPORT PASS`
   - Non-finite values are emitted as C/C++ `NAN`, `INFINITY`, and
     `(-INFINITY)` with `<math.h>` included, so missing raw samples handled by
     the MLP median imputer cannot produce an invalid C identifier.
11. **Synthetic MLP export-to-Arduino control-flow integration**
   - Temporary sklearn binary and three-class MLP fixtures exercised the real
     exporter, header writer, binary two-logit expansion, generated-header
     compilation, host execution, and `SUMMARY` output.
   - Binary: `agree_pc=40/40` in FP32 and INT8; three-class: `agree_pc=60/60`
     in FP32 and INT8. These are control-flow checks on synthetic data only,
     not project accuracy results.
   - A synthetic NaN sample was exported as `NAN`, compiled, and ran through
     both MLP modes. The temporary fixtures/headers were under `/tmp` and are
     not deliverables.

## Reproducibility note

The INT8 kernels consume `scale = max_abs/127`; weights use per-output-channel
symmetric scales and activations use training-only calibration. The earlier
ambiguity between storing `max_abs` and the actual quantization scale was tested
explicitly. No random-weight or synthetic-log result appears in the manuscript.

## Hardware still required

- Authentic MIT-BIH NPZ splits or raw PhysioNet files
- Paper MLP/CNN checkpoints and, for the primary 2D-CNN, its
  `preprocessing.json` (or an explicitly labeled `--train-missing` run)
- Successful real header export and PlatformIO build
- At least three genuine reset runs per model from the physical ESP32-S3/COM6
- Raw `logs/cnn2d_run*.csv` and `logs/mlp_run*.csv`, followed by
  `analysis/analyze_logs.py`
