# Submission Checklist

## Current deliverables (safe to review; not yet hardware-complete)
- `conference_paper_esp32_revised.pdf` — 10-page A4 IEEE-style revision.
- `conference_paper_esp32_revised.docx` — editable two-column Word version.
- `conference_paper_esp32_revised.tex` — IEEEtran conference source.
- `response_to_reviewers.pdf` / `.md` — anonymous point-by-point response;
  Step 5(a) is explicitly pending, not marked as measured.
- `CHANGELOG.md` — surgical change record.

## Scientific integrity
- [x] Original paper structure, seven-model benchmark, equations, and 16
      references preserved; no wholesale rewrite.
- [x] Title no longer claims “clinical performance”.
- [x] Abstract is 226 words (limit 250).
- [x] Abstract and Table IX distinguish primary FP16-cached-STFT, legacy
      float32, and score-logged checkpoints.
- [x] Imbalance argmax ranges corrected to S recall 0.06%–5.94% and S F1
      0.11%–6.24%; inverse-frequency CE reported separately.
- [x] Tables VI and VIII use the same fit + DS2 prediction timing definition.
- [x] Heavy-model total training times marked N/L; per-epoch profiles are not
      presented as total training time.
- [x] Fig. 10 frontier is labelled serialized-size; the raw-FP32
      MLP/InceptionTime reversal is stated.
- [x] “Desktop” replaced by single-thread x86 cloud-VM CPU scope.
- [x] No claim of clinical deployment, autonomous alarming, edge readiness,
      real-time operation, or external validation.
- [x] Original manuscript files were not overwritten.

## Double-blind / file hygiene
- [x] Blank author block; no affiliation, acknowledgement, email, or repo URL.
- [x] PDF author/creator fields blank; title retained.
- [x] DOCX core author/last-modified-by blank.
- [x] Monochrome IEEE-style layout, no running header or page-number banner.
- [x] No replacement characters, doubled citations, Markdown backticks, or
      “NaN” values in the manuscript.
- [x] Sequential Table I–IX, Fig. 1–10, and Eq. (1)–(3).
- [ ] Re-run the audit after replacing any pending on-device value.

## Hardware completion gate — REQUIRED before claiming on-device results
- [ ] Build `outputs/datasets/resnet18_mlii_v1/{train,validation,test}_raw.npz`
      or point `--mitbih-dir` at the PhysioNet files.
- [ ] Supply the paper checkpoints, or run `export_weights.py --train-missing`
      and label the resulting Part-D float32 checkpoint correctly.
- [ ] Run `python export_weights.py ...`; confirm the manifest, selection CSV,
      and all five generated headers exist.
- [ ] Run all four host tests; require `HOST TEST PASS`,
      `INT8 KERNEL TEST PASS`, `STFT REGRESSION PASS`, and
      `RANDOM INFERENCE REGRESSION PASS`.
- [ ] Flash **2D-CNN first** on ESP32-S3 / COM6; capture at least three raw
      `logs/cnn2d_run*.csv` files containing `BENCHMARK_DONE`.
- [ ] Flash **MLP second**; capture at least three raw `logs/mlp_run*.csv`
      files containing `BENCHMARK_DONE`.
- [ ] Run `analysis/analyze_logs.py`; retain the raw logs and generated
      `summary_tables.csv` / `summary_aggregate.csv` / `summary.md`.
- [ ] Replace every `[PENDING: COM6 capture]` cell from the recomputed summary
      only; include median/P95 and the three-run spread.
- [ ] Update the abstract, Section IV-E, Table IX, conclusion, and this
      checklist with the measured values; keep the full-DS2 vs embedded-subset
      distinction and state that power was not measured (unless a meter was
      actually used).
- [ ] Re-run PDF/DOCX/TEX builds and the complete manuscript audit.

## Files that must remain outside the manuscript
- Raw COM6 logs belong in `esp32_com6_kit/logs/`, not in the paper folder.
- Export metadata (`export_manifest.json`, `embedded_beats_selection.csv`) is
  not measurement evidence.
- Do not substitute the legacy 664-D causal-RR headers in
  `revision/esp32_export/`; they are for a different model.
- Do not use `Final_Results/master_test_results.csv` (incompatible mixed
  protocols/latencies).
