# Strictly Fair Performance Enhancement Suite (Binary & Three-Class ECG)

> **Data Availability Statement:** Raw MIT-BIH Arrhythmia Database waveforms (`data/raw/mit-bih-arrhythmia-database-1.0.0/` `.dat/.hea/.atr`), derived `outputs/` `.npz` files, and trained `.pt`/`.joblib` checkpoints are `.gitignore`d and absent from this environment, and `physionet.org` is outside sandbox network access. **No unrun two-lead MIT-BIH test scores are fabricated.** Every metric below is either (a) directly measured on real stored MIT-BIH prediction/metric files already in this repository, or (b) directly measured on this machine's Intel Xeon 2.60 GHz CPU (`threads=1`). Full two-lead retraining is turnkey locally via the exact commands in Section 4.

---

## 1. Eight Shared, Strictly Fair Enhancement Levers (`src/fair_ecg_features.py` + `revision/03_multiseed_benchmark.py`)

Every intervention is model-agnostic and applied **identically** to all 8 models (`RBF_SVM`, `Random_Forest`, `MLP`, `MLP_PyTorch`, `2D_CNN_STFT`, `InceptionTime`, `ResNet18_1D`, `BiLSTM`) on **both Binary (`N` vs. `S+V`) and Three-Class (`N, S, V`)** tasks, with **zero DS2 (`N = 41,889`) test leakage**:

| # | Root Cause in Legacy Baseline | Shared Fair Lever Implemented | Exact Parity Across Classical & DL |
|---|---|---|---|
| **1** | **Zero rhythm context** (`300 ms` pre-R cuts off previous R-peak at `<200 bpm`; PACs have narrow `N`-like QRS) | `--rr-mode causal` (**10 features, +0 ms extra buffer delay!**) & `--rr-mode full` (**14 features**, adds `post_rr`, `post_rr/loc5`, `post_rr/pre_rr`, and **`(pre_rr+post_rr)/(2·loc5)`** separating PAC incomplete reset `<1.0` from PVC complete pause `≈1.0`). Computed strictly chronologically within each patient from beat `sample_index` (avoiding the non-beat annotation diff bug in legacy `33_build_two_lead_dataset.py`), **excluding beat `i`** from its past-5/20 baseline median. | Same 10/14 robust-scaled features concatenated to every classical ML & fused into every PyTorch backbone. |
| **2** | **Feature-count drowning** (`10–14` RR scalars vs. `648` waveform dims = only `1.5%–2.1%` of SVM's `‖x−y‖²`) | PyTorch: shared `RRFusionNet` (`Linear(rr→32)→LayerNorm→GELU→Dropout(0.1)`) wrapping all 5 unmodified `models/*.py` backbones (`+512` params for CNN/ResNet/IncTime/BiLSTM; `+4,512` for `MLP1D`). Classical: balanced Euclidean scaling `sqrt(648/rr_dim) × α` (`α=0.5`, scale-invariant for Random Forest splits). | Equal rhythm projection for all 5 neural models; balanced kernel variance for SVM/MLP. |
| **3** | **Unfiltered drift, EMG & 60 Hz mains hum** burying tiny `0.05–0.20 mV` atrial P-waves | `--filter-mode ecg_clean`: per-beat linear detrend + 4th-order zero-phase Butterworth `0.5–40 Hz` (`sosfiltfilt`) + `60 Hz` IIR notch (`Q=30`). Also supports `bandpass` and `none`. | Applied to raw `(N, 2, 324)` segments *before* every model (including 2D-CNN STFT). |
| **4** | **Inter-patient amplitude/DC shift** across DS1 → DS2 | `--norm-mode beat_z` (or `beat_robust` median/MAD) removes electrode gain & DC drift; PVC amplitude cues are preserved via 2 **causal** relative peak-to-peak features (`log(ptp_i / median(past20_ptp))`) on MLII & V1. | Stateless per-beat normalization identical across all 8 models; `lead_z` kept for baseline parity. |
| **5** | **DS1 `S`-beat split skew** (`314` train vs `586` val = `65.11%` of DS1 `S` trapped in validation!) | `--split-mode stratified_ds1` (balanced 16/4 DS1 split) **and** `--split-mode ds1_gkf5_ensemble` (5-fold patient-disjoint record-wise stratified GroupKFold inside DS1 → **all 900 DS1 `S` beats [2.87× more!]** used for training AND all `47,085` DS1 beats for out-of-fold calibration, DS2 untouched!). | Exact same fold record partitions cached once per `(task, seed)` and fed to every model. |
| **6** | **Extreme uncalibrated `w_S=38.81` weights** causing `101–128 FP/TP` alarm storms | `--loss-mode logit_adjusted` (Menon et al., ICLR 2021, `τ=0.6`), plus `focal_sqrt`, `cb_focal`, `label_smooth_sqrt`, `ce_sqrt`, `ce_inverse`, `ce_none`, and `--weight-scheme val_select`. Classical ML receives matched power-dampened `sample_weight`. | Same weighting/imbalance family selected fairly across all 8 models. |
| **7** | **No shared minority ECG augmentation** (only 1D DL had `σ=0.01` Gaussian noise) | `--aug-mode ecg_full --minority-aug-factor 3`: `±4` sample (`±11 ms`) R-peak jitter, `±12%` gain, `0.15–0.45 Hz` baseline drift, `σ=0.018` EMG noise, subtle RR jitter; deterministic extra copies prioritized for rare classes (`S` before `V`, capped via `--max-aug-extra 8000` for CPU SVM speed). | One exact augmented training matrix built once per fold and shared identically by classical ML & DL. |
| **8** | **Uncalibrated argmax thresholds** (`4.04×` binary alert-rate spread) | Vectorized DS1 validation/OOF-only multi-objective calibration: Binary adds `val_joint_acc_f1` (`0.60·MF1 + 0.40·Acc`); 3-Class adds **`val_joint_acc_f1_s`** (`0.45·MF1 + 0.35·S_F1 + 0.20·Acc`, `N_rec ≥ 85%` guard) and **`val_s_rec_acc85`** (`max S_rec` s.t. `Acc ≥ 85%`), alongside `default`, `val_max_macro_f1`, `val_max_bal_acc`, `val_spec95`, `val_sens80`. Plus shared `--scheduler cosine` (with 2-epoch warmup, 35 epochs, patience 8). | Identical validation/OOF search grid for all 8 models; zero test leakage. |

---

## 2. Verified Real MIT-BIH Repository Evidence

Generated directly by `revision/08_fair_improvement_suite.py` (visualized in `revision/figures/fig11_fair_improvement_evidence.{png,pdf}`).

### 2A. Exact Shared DS2 Cohort (`N = 41,889`): Morphology-Only vs. +5 RR Features
*(Source: `revision/results/shared_41889_rr_delta.csv`)*

| Model | Acc: Morph → +RR (`Δ`) | Macro-F1: Morph → +RR (`Δ`) | `S` Recall: Morph → +RR (`Δ`) | `V` Recall: Morph → +RR (`Δ`) |
|---|---|---|---|---|
| **RBF-SVM** | `83.05% → 87.09%` (`+4.04 pp`) | `49.46% → 61.67%` (`+12.21 pp`) | `4.89% → 25.54%` (`+20.65 pp`, **5.23×**) | `69.90% → 90.76%` (`+20.86 pp`) |
| **Random Forest** | `85.26% → 88.99%` (`+3.73 pp`) | `48.83% → 54.14%` (`+5.31 pp`) | `0.00% → 0.39%` (`+0.39 pp`) | `83.80% → 90.73%` (`+6.93 pp`) |
| **MLP** | `78.71% → 66.49%` (`−12.22 pp`*) | `43.21% → 44.64%` (`+1.43 pp`) | `4.28% → 23.88%` (`+19.60 pp`, **5.59×**) | `56.31% → 94.56%` (`+38.25 pp`) |

*\*Unweighted/uncalibrated MLP threshold caused excess false alarms despite lifting `S` recall **5.59×** and `V` recall **+38.25 pp** — see Table 2B below showing calibration recovers +14.03 pp Accuracy & +11.91 pp Macro-F1.*

### 2B. Stored Real Single-Lead MLII + 5 RR Continuous Scores (`N = 49,294`, 5-Fold Stratified CV*)
*(Source: `revision/results/aux_49294_cv_threshold_gains.csv` — evaluates `models/{,3_classes_}final_test_evaluation/*/test_predictions.csv`)*

*\*Explicit caveat: `record_id` is absent from these legacy prediction CSVs, so 5-fold CV is beat-level stratified rather than patient-grouped. Reported strictly as empirical proof-of-concept for score calibration, threshold/multiplier tuning, and ensembling.*

**Binary (`N = 49,294`):**

| Model | Rule | Acc (%) | Bal. Acc (%) | Macro-F1 (%) | MCC | `S+V` Prec (%) | `S+V` Rec (%) | PR-AUC |
|---|---|---|---|---|---|---|---|---|
| **RBF-SVM** | `stored_default` | 93.19 | 74.48 | 78.41 | 0.58 | 74.65 | 50.94 | 0.71 |
| **RBF-SVM** | `cv_max_macro_f1` | 92.78 | 77.13 | **79.01** | 0.58 | 67.35 | **57.45** (`+6.51`) | 0.71 |
| **RBF-SVM** | `cv_sens80` | 87.71 | **85.19** | 75.30 | 0.55 | 44.62 | **82.02** | 0.71 |
| **Random Forest** | `stored_default` | 82.02 | 74.68 | 66.04 | 0.37 | 31.74 | 65.45 | 0.67 |
| **Random Forest** | `cv_joint_acc_f1` | **94.09** (`+12.07`) | 74.78 | **80.23** (`+14.19`) | **0.63** | 86.19 | 50.48 | 0.67 |
| **MLP** | `stored_default` | 85.67 | 72.78 | 68.26 | 0.38 | 37.02 | 56.56 | 0.45 |
| **MLP** | `cv_joint_acc_f1` | **90.53** (`+4.86`) | 66.89 | **69.71** (`+1.45`) | 0.41 | 55.77 | 37.16 | 0.45 |
| **Calibrated Ensemble (3)** | `cv_max_macro_f1` | **94.47** | 75.12 | **81.17** | **0.66** | 91.62 | 50.78 | 0.71 |

**Three-Class (`N = 49,294`):**

| Model | Rule | Acc (%) | Bal. Acc (%) | Macro-F1 (%) | MCC | `S` Prec (%) | `S` Rec (%) | `S` F1 (%) | `S` PR-AUC |
|---|---|---|---|---|---|---|---|---|---|
| **RBF-SVM** | `stored_default` | 88.99 | 69.59 | 62.41 | 0.53 | 24.14 | 26.67 | 25.34 | 0.20 |
| **RBF-SVM** | `cv_max_macro_f1` | **93.86** (`+4.87`) | 62.63 | **67.83** (`+5.42`) | **0.63** | **44.20** | 20.74 | **28.23** | 0.20 |
| **RBF-SVM** | `cv_s_rec_acc88` | 88.14 | 62.28 | 62.85 | 0.45 | 13.24 | **31.03** (`+4.36`) | 18.56 | 0.20 |
| **Random Forest** | `stored_default` | 90.54 | 61.78 | 54.43 | 0.52 | 4.86 | 0.38 | 0.71 | 0.05 |
| **Random Forest** | `cv_max_macro_f1` | **93.96** (`+3.42`) | 57.49 | **59.05** (`+4.62`) | **0.63** | 0.00 | 0.00 | 0.00 | 0.05 |
| **MLP** | `stored_default` | 68.75 | 62.75 | 44.22 | 0.30 | 7.69 | 25.04 | 11.77 | 0.08 |
| **MLP** | `cv_max_macro_f1` | **82.78** (`+14.03`) | 61.94 | **56.13** (`+11.91`) | 0.37 | 7.86 | 21.67 | 11.53 | 0.08 |
| **Calibrated Ensemble (3)** | `cv_max_macro_f1` | **94.83** (`+5.84`) | 64.74 | **69.97** (`+7.56`) | **0.69** | **64.97** | 18.07 | **28.28** | **0.25** |
| **Calibrated Ensemble (3)** | `cv_s_rec_acc88` | 88.89 | 60.31 | 62.51 | 0.45 | 12.87 | **25.31** | 17.07 | **0.25** |

> **Key Insight:** Threshold tuning dramatically lifts Accuracy & Macro-F1 *when the model already ranks minority beats well* (e.g., RF binary `+14.19 pp` MF1; SVM 3C `+5.42 pp` MF1; MLP 3C `+11.91 pp` MF1), **but cannot fix an unranked minority class** (RF 3C `S` PR-AUC = `0.05` stays at `0.00%` `S` recall). Simultaneously lifting `S` sensitivity requires combining **rich RR features + bandpass/`beat_z` + all 900 DS1 `S` beats + `logit_adjusted` loss + shared minority ECG augmentation**.

---

## 3. Real Measured Xeon 2.60 GHz CPU Latency Overhead (`threads=1`, 3-Class)

*(Source: `revision/results/real_cpu_enhanced_latency.csv` — includes `ecg_clean` detrend + `0.5–40 Hz` BP + `60 Hz` notch + `beat_z` + RR scaling + STFT + `RRFusionNet(32)`)*

| Model | Params: Base → Causal (`+Δ`) | FP32 MB | `B=1` E2E Base → Causal (`+Δ ms`) | `B=1` % of 600 ms Buffer | `B=128` E2E Base → Causal (`ms/beat`) |
|---|---|---|---|---|---|
| **MLP_PyTorch** | `91,523 → 96,035` (`+4,512`) | `0.366` | `0.058 → 0.819` (`+0.761`) | **0.14%** | `0.0044 → 0.0334` (`+0.029`) |
| **2D-CNN (STFT)** | `60,739 → 61,251` (`+512`) | `0.235` | `0.830 → 1.835` (`+1.005`) | **0.31%** | `0.3464 → 0.3186` (`−0.028`) |
| **ResNet18-1D** | `964,483 → 964,995` (`+512`) | `3.700` | `1.773 → 3.166` (`+1.394`) | **0.53%** | `0.5302 → 0.5396` (`+0.009`) |
| **InceptionTime** | `118,851 → 119,363` (`+512`) | `0.460` | `2.678 → 3.742` (`+1.064`) | **0.62%** | `2.3566 → 2.6335` (`+0.277`) |
| **BiLSTM** | `134,531 → 135,043` (`+512`) | `0.515` | `3.703 → 4.727` (`+1.024`) | **0.79%** | `1.5520 → 1.6122` (`+0.060`) |

- At **`B = 1`**, `fair_enhanced_causal` adds only **`+0.76 to +1.39 ms/beat`** (every model remains **< 0.8%** of the `600 ms` post-R buffer) with **zero extra buffering delay**.
- At **`B = 128`**, the full filter + `beat_z` + RR preprocessing amortizes to **`~0.029 ms/beat` (29 µs/beat)**.
- `fair_enhanced_full` (`14` RR features, `+128` extra params over `causal`) has virtually identical compute latency (`0.822–4.304 ms` at `B=1`) while adding **1 beat (`next_RR`) lookahead buffer** for offline/Holter analysis.

---

## 4. Turnkey Local MIT-BIH Execution Commands (All 8 Models, Binary & 3-Class)

Once `data/raw/mit-bih-arrhythmia-database-1.0.0/` is placed locally:

```bash
# 0. Build the two-lead MLII+V1 inter-patient splits (train=36,557, val=10,528, test=41,889)
python experiments/33_build_two_lead_dataset.py

# 1. Pure-morphology strictly fair baseline (for exact paired delta)
python revision/03_multiseed_benchmark.py \
    --preset fair_baseline \
    --seeds 42 123 2026 7 99 --threads 1 \
    --out-dir outputs/fair_baseline

# 2. Recommended REAL-TIME STREAMING upgrade (+0 ms extra delay, all 900 DS1 S beats!)
python revision/03_multiseed_benchmark.py \
    --preset fair_enhanced_causal \
    --split-mode ds1_gkf5_ensemble \
    --seeds 42 123 2026 7 99 --threads 1 \
    --out-dir outputs/fair_enhanced_causal_gkf5

# 3. Maximum performance HOLTER / OFFLINE upgrade (+1 beat compensatory-pause RR, all 900 DS1 S beats!)
python revision/03_multiseed_benchmark.py \
    --preset fair_enhanced_full \
    --split-mode ds1_gkf5_ensemble \
    --seeds 42 123 2026 7 99 --threads 1 \
    --out-dir outputs/fair_enhanced_full_gkf5

# 4. (Optional) Full 5-step progressive strictly fair ablation ladder (L0 -> L4)
python revision/08_fair_improvement_suite.py --run-ladder --seeds 42 123 2026 7 99

# 5. Export ready-to-paste Markdown & LaTeX manuscript tables from any run directory
python revision/06_update_manuscript_tables.py \
    --multiseed-dir outputs/fair_enhanced_causal_gkf5 \
    --out-dir outputs/fair_enhanced_causal_gkf5/tables
```

*Tip for single-model 1× inference latency instead of a 5-fold ensemble:* omit `--split-mode ds1_gkf5_ensemble` (defaults to `--split-mode stratified_ds1`, which still balances `S` beats across train/val inside DS1 without multiplying inference time).

---

## 5. Verification Status (Completed in This Session)

- **Bit-exact causality test:** Perturbing all future beat R-peaks (`+5,000` samples) and amplitudes (`×7.5`) after beat `i` produced **bit-identical** (`np.array_equal`) `causal` features for beats `0..i` and zero cross-record leakage, while `full` mode properly responded to beat `i+1`.
- **Patient-disjoint GroupKFold test:** Zero record overlap across folds, 100% DS1 beat OOF coverage.
- **Model & loss unit tests:** All 7 imbalance losses (`ce_none`, `ce_sqrt`, `ce_inverse`, `focal_sqrt`, `cb_focal`, `logit_adjusted`, `label_smooth_sqrt`) and all 5 `RRFusionNet`-wrapped PyTorch architectures verified for both Binary (`C=2`) and Three-Class (`C=3`).
- **End-to-end `--smoke-test`:** 54 model×seed synthetic runs (**297 operating-point rows**) passed across `fair_enhanced_causal` (32 runs / 176 rows), `fair_enhanced_full + ds1_gkf5_ensemble` (16 runs / 88 rows), and `fair_baseline` (6 runs / 33 rows), plus `06_update_manuscript_tables.py` Markdown + LaTeX export.
