# CARDIO: ECG Arrhythmia Classification

## Overview

CARDIO is a research project for ECG heartbeat classification using
machine learning and deep learning, with an emphasis on record-wise
evaluation and computational efficiency for potential edge deployment.

The project uses the MIT-BIH Arrhythmia Database and evaluates
heartbeat classification from raw ECG waveform segments.

## Research Objectives

- Classify normal and abnormal heartbeats.
- Compare classical machine-learning and deep-learning approaches.
- Evaluate minority-class detection under imbalanced data.
- Preserve record-wise separation between training, validation, and testing.
- Measure predictive performance, model complexity, and CPU inference time.

## Dataset and Input

- Dataset: MIT-BIH Arrhythmia Database.
- Sampling frequency: 360 Hz.
- ECG leads: MLII and V1 for the two-lead experiments.
- Input window: 0.9 seconds per heartbeat.
- Samples per lead: 324.
- Two-lead input shape: `(2, 324)`.

The dataset is not included in this repository. Obtain it from its
official source and follow its applicable terms of use.

## Classification Tasks

### Binary classification

- N: Normal beats
- S+V: Combined supraventricular and ventricular ectopic beats

### Three-class classification

- N: Normal beats
- S: Supraventricular ectopic beats
- V: Ventricular ectopic beats

## Models

The research code includes experiments with classical machine-learning
and deep-learning models. These include:

- RBF Support Vector Machine (SVM)
- Random Forest
- Multilayer Perceptron (MLP)
- 2D CNN
- BiLSTM
- InceptionTime
- ResNet18

The availability and configuration of individual experiments should be
checked in the `experiments/` directory.

## Evaluation

Evaluation may include:

- Accuracy
- Macro-F1
- Per-class sensitivity / recall
- Specificity
- Confusion matrices
- Model parameter count and checkpoint size
- CPU inference time per beat

Accuracy is considered alongside Macro-F1 and class-wise metrics because
heartbeat datasets can be substantially imbalanced.

## Repository Structure

```text
CARDIO/
├── config.py
├── experiments/          # Legacy exploratory & seed-42 training scripts
├── Final_Results/        # Stored seed-42 confusion matrices (N=41,889) & legacy summaries
├── models/               # Modular PyTorch & scikit-learn architectures (optional RR head)
├── revision/             # Peer-review revision suite (audit, E2E latency, fair 3-seed, figures, PDFs)
│   ├── 01_audit_existing_results.py
│   ├── 02_benchmark_end_to_end_latency.py
│   ├── 03_multiseed_benchmark.py
│   ├── 04_imbalance_and_threshold_experiments.py
│   ├── 05_generate_publication_figures.py
│   ├── 06_update_manuscript_tables.py
│   ├── 07_fair_comparison_analysis.py
│   ├── 08_fair_improvement_suite.py
│   ├── 09_compile_real_enhanced_results.py
│   ├── 10_compile_multiseed3_results.py
│   ├── build_pdfs.py
│   ├── build_enhanced_report_pdf.py
│   ├── figures/          # 300-DPI PNG + vector PDF publication figures (fig1–fig13)
│   ├── results/          # Audited legacy CSVs + 451 CM-verified real MIT-BIH DS2 enhanced CSVs
│   ├── revised_manuscript.{md,tex,pdf}       # 12-page IEEE two-column manuscript
│   ├── fair_comparison_report.{md,pdf}       # 6-page strictly fair comparison report
│   ├── enhanced_fair_results_report.pdf      # 4-page enhanced real DS2 executive report
│   ├── response_to_reviewers.{md,pdf}        # 3-page rebuttal letter
│   ├── fair_improvement_guide.md
│   └── audit_report.md
├── src/                  # Shared extraction, AAMI mapping, and fair_ecg_features.py
├── requirements.txt
├── README.md
└── .gitignore
```

Experiment outputs, raw MIT-BIH waveforms (`data/raw/`), and trained model checkpoints (`outputs/`) are kept outside version control by default.

## Peer-Review Revision Suite & Verified 3-Seed Results (`revision/`)

A full code-vs-manuscript audit, controlled paired end-to-end CPU latency benchmark (including STFT preprocessing), modular `models/` package (including weight-equivalent PyTorch `MLP1D`), strictly fair enhancement pipeline (`src/fair_ecg_features.py`), publication figures (`fig1`–`fig13`), revised manuscript (`IEEEtran` LaTeX, Markdown, and 12-page two-column PDF), and standalone fair/enhanced comparison reports live under `revision/`:

- **Verified Real MIT-BIH DS2 Execution (`N = 41,889`, zero test leakage, 144/144 raw files SHA-256 verified):** `82` independent model×seed runs (`451` confusion-matrix-verified operating-point rows) across balanced all-8/8 `E1` (cap-2500, seed 42; `16/16` pairs improved), uncapped strictly causal 3-seed `E2` (`{42, 123, 2026}`, 6 models, `+0 ms`: binary `MLP` `95.01 ± 1.02%` Acc / `88.44 ± 2.67%` MF1; 3-class `ResNet18-1D` `74.37 ± 0.93%` MF1 `val_joint`, `MLP-PyTorch` `73.42 ± 2.59%` def MF1 / `60.91 ± 8.02%` `S`-recall `val_joint`), and uncapped full-RR 3-seed `E3` (`{42, 123, 2026}`, 5 models, `+1 beat`: binary `MLP` `95.25 ± 0.54%` / `88.76 ± 1.42%` MF1; 3-class `MLP` `94.52 ± 0.24%` / `76.67 ± 4.15%` MF1 `val_joint`, `MLP-PyTorch` `61.69 ± 13.32%` `S`-recall; equal-weight soft-vote ensemble up to `78.59%` 3-class MF1). All neural streaming latencies remain `< 4.7 ms/beat` (`< 0.8%` of the 600 ms post-R buffer).
- **Note on `Final_Results/master_test_results.csv`:** Retained untouched for provenance, but mixes experimental cohorts (`N=49,294` single-lead vs. `N=41,889` two-lead/RR) and contains a 1,000× scaling bug in binary classical `Inference_ms_per_beat`. Always use `revision/results/` for audited and enhanced metrics (see `revision/audit_report.md`).
- **Quick commands (after placing `mit-bih-arrhythmia-database-1.0.0/` under `data/raw/`):**

```bash
python revision/01_audit_existing_results.py
python revision/02_benchmark_end_to_end_latency.py
python revision/03_multiseed_benchmark.py --preset fair_enhanced_causal --seeds 42 123 2026 --threads 1
python revision/04_imbalance_and_threshold_experiments.py --backbone 2D_CNN_STFT --rr-mode causal
python revision/07_fair_comparison_analysis.py
python revision/10_compile_multiseed3_results.py
python revision/build_pdfs.py && python revision/build_enhanced_report_pdf.py
```

All pipeline scripts (`03_`, `04_`, `06_`) also support fast synthetic verification via `--smoke-test`.

## Setup

Create and activate a virtual environment from the project root.

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Run an experiment using the command and configuration documented in
its corresponding script.

## Reproducibility Notes

- Use record-wise train, validation, and test separation.
- Fit preprocessing and normalization using training data only.
- Report class-wise metrics in addition to overall accuracy.
- Record the random seeds, data split, model configuration, and software
  environment for each experiment.
- Treat results as comparable only when their data splits and evaluation
  protocols are consistent.

## Research Status

This repository is intended for research and experimentation. Reported
performance should be interpreted in the context of the dataset,
class imbalance, record-wise split, and evaluation protocol. The models
are not intended for clinical diagnosis without further validation.
