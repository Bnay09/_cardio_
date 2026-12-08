# Changelog — ESP32-S3 Revision of `02J41Q8G (1).pdf`

All work is in the new `esp32_com6_kit/` folder. The original submission and
the earlier `revision/conference_paper_revised.*` files were not modified.

## Status of Step 5(a): physical ESP32-S3 / COM6 measurement
**Pending raw hardware logs.** The preparation environment is Linux x86_64
without a USB serial device, `COM6`, ESP32 toolchain, MIT-BIH raw data, or the
paper checkpoints. Therefore no on-device number is claimed or estimated.
The deployable kit is ready for the Windows PC:

- 2D-CNN (STFT) firmware is flashed first (`firmware/cnn2d_esp32s3/`), then
  the 648-D MLP (`firmware/mlp_esp32s3/`), both at 240 MHz with `-O3`.
- `export_weights.py` exports the 2D-CNN (STFT) and 648-D MLP as FP32 and
  INT8 C headers, embeds the same fixed stratified DS2 subset (20/class,
  seed 20261210), and records PC FP32 reference predictions.
- `capture_com6.py` / `capture_com6.ps1` preserve raw serial bytes/lines.
- `analysis/analyze_logs.py` recomputes latency (median/P95), RAM/flash,
  agreement, and subset metrics from raw logs only.
- `response_to_reviewers.pdf` / `.md` provide the anonymous point-by-point
  response; Step 5(a) is explicitly pending rather than marked complete.
- Table IX and the abstract/Section IV-E/conclusion explicitly mark
  `[PENDING: COM6 capture]`.

Host checks completed in the preparation sandbox:

- `host_test/test_kernels.c`: `HOST TEST PASS`.
- `host_test/test_int8_kernels.c`: `INT8 KERNEL TEST PASS` (sparse exact FP32/INT8
  agreement for both MLP and CNN, including activation-scale semantics).
- `host_test/verify_stft_numpy.py`: C vs NumPy STFT `max_abs_err=3.99e-06`,
  `STFT REGRESSION PASS`.
- `host_test/verify_inference_numpy.py`: independent random-weight NumPy
  regression gives FP32 max errors 1.19e-7 and exact INT8 logits for both
  MLP and CNN (`RANDOM INFERENCE REGRESSION PASS`).
- Exporter synthetic-input integration passed for bundled-MLP preprocessing,
  direct primary-CNN `preprocessing.json`, FP32/INT8 headers, manifest, and
  selection CSV (`DIRECT_EXPORT_TEST PASS`; not paper accuracy evidence).
- Analyzer synthetic-log integration passed for per-run/aggregate tables,
  agreement, recalls, median/P95, and reset-run spread (synthetic logs kept in
  `/tmp`, not deliverables).
- Generated-header/firmware syntax checked with host stubs for both models.

## Surgical manuscript edits (Step 5(c)–(n))
1. **Title (c):** replaced “Balancing Clinical Performance …” with
   “Balancing Classification Performance and Computational Efficiency in ECG
   Arrhythmia Classification”. No “clinical performance” overclaim.
2. **Abstract (d):** reduced from 300 to **226 words**; preserves the primary
   result, x86 CPU scope, low S sensitivity, and explicit pending on-device
   status. Keywords retained.
3. **Imbalance-ablation range (e):** corrected the focal/CB-focal/
   logit-adjusted/augmentation argmax range to **S recall 0.06%–5.94% and
   S F1 0.11%–6.24%**. Inverse-frequency CE is separately identified as
   **6.11% / 8.57%**, so the previous 6.11%/8.57% upper bounds are no longer
   misassigned.
4. **Training-time consistency (f):** Tables VI and VIII now use the same
   3-seed mean elapsed setup + fit + DS2 prediction seconds (RBF-SVM
   81.1/258.4, RF 90.0/93.5, MLP 18.4/20.2, 2D-CNN 123.6/187.5 s for
   binary/three-class). Inference-only latency remains separate.
5. **N/L and per-epoch entries (g):** InceptionTime, ResNet18-1D, and BiLSTM
   now show `N/L / N/L` for unavailable total fit wall-clock times.
   InceptionTime (~247 s/epoch) and BiLSTM (~1,003 s/epoch) are explicitly
   labelled as per-epoch profiling, not total training time.
6. **Checkpoint labeling (h):** the primary seed-42 FP32 model with
   FP16-cached STFT inputs (30-epoch cap, patience 6) is distinguished from
   the legacy float32 STFT repeat (15-epoch cap, patience 4) and from
   score-logged AUC checkpoints. The primary 3-class macro-F1 56.17% and
   S recall 7.55% are quantified as **+2.19 and +13.41 sample-SD** from the
   legacy 3-seed means (50.89 ± 2.41% and 3.61 ± 0.29%).
7. **Pareto size definition (i):** Fig. 10 and Section IV-D now state that
   the plotted frontier uses **serialized disk size**. The text also reports
   the raw-FP32 reversal: MLP (0.349 MB, 80.39% binary balanced accuracy)
   dominates InceptionTime (0.458 MB, 79.42%).
8. **Revision-history wording (j):** removed “correcting an earlier text
   omission”, “fresh checkpoint”, and similar revision-history phrasing.
   Methods now read as a standalone scientific account.
9. **Novelty/claim moderation:** “uniquely Pareto-optimal” is restricted
   to the evaluated serialized-size frontier; “proving” S-class collapse is
   changed to evidence within the tested protocol; “desktop” CPU wording is
   changed to **single-thread x86 cloud-VM CPU**.
10. **On-device scope:** new Section IV-E and Table IX give 2D-CNN first,
    MLP second, FP32/INT8, exact timing boundary, RAM/flash/agreement fields,
    subset limitation, and no power claim. No “real-time” or “edge-ready”
    conclusion is drawn.
11. **Reproducibility:** checkpoint/protocol distinctions, training-time
    definitions, per-beat buffering delay, raw-data/weight sources, and raw
    COM6 evidence requirements are explicit in the manuscript and kit.
12. **Formatting/integrity:** retained the original section order, prose
    voice, seven-model benchmark, equations, 16 references, blank double-blind
    author block, and monochrome IEEE layout. PDF/DOCX/TEX are synchronized.

## Deliberately not changed
- No headline DS2 metric was recomputed or replaced with a different
  checkpoint’s score.
- No heavy-model multi-seed result was invented.
- No original manuscript PDF/DOCX/TEX was overwritten.
- No on-device latency, RAM, agreement, subset accuracy, power, or
  “real-time” claim was filled in without raw COM6 evidence.
