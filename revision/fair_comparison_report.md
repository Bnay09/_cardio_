# Strictly Fair Cross-Model Comparison Report (Binary & Three-Class ECG Classification)

**Repository:** `janakisingh-bme/CARDIO` (branch `arena/02af393b-cardio`)  
**Cohort:** Held-out MIT-BIH Arrhythmia Database DS2 — **18 non-paced two-lead (`MLII + V1`) records, `N = 41,889` isolated beats** (`N = 36,872` [88.02%], `S = 1,801` [4.30%], `V = 3,216` [7.68%]; binary abnormal `S+V = 5,017` [11.98%]), `f_s = 360 Hz`, 0.9 s window (`108` pre-R / `216` post-R = **600.0 ms mandatory post-R buffering delay**).  
**Integrity Guarantee:** Sections 1–7 are computed deterministically from the **audited legacy `N = 41,889` confusion matrices** (`Final_Results/Confusion_Matrices/*_counts.csv`) and **controlled paired CPU latency benchmarks** (`revision/results/controlled_cpu_latency.csv`) via `revision/07_fair_comparison_analysis.py`. **Section 9 (Added)** reports the **freshly executed enhanced strictly fair benchmarks directly on SHA-256-verified MIT-BIH Arrhythmia Database v1.0.0** (`144/144` raw files matched against PhysioNet `SHA256SUMS.txt`): **82 model×seed runs / 451 confusion-matrix-verified operating-point rows** across all 8/8 architectures (`E1`, seed 42) and **complete 3-seed `{42, 123, 2026}` uncapped runs** (`E2` strictly causal 6/6 models, `E3` full-RR 5/5 models; zero DS2 leakage, zero fabricated numbers).

---

## 1. Executive Verdict: No Single Model Wins Every Objective

A strictly fair comparison shows that **"which model is best?" depends directly on BOTH the task (binary vs. 3-class) AND the clinical objective** (balanced discrimination vs. high-sensitivity screening vs. low-alarm compact edge deployment):

| Criterion / Objective | **Binary Winner** (`N` vs. `S+V`) | Runner-Up | **Three-Class Winner** (`N`, `S`, `V`) | Runner-Up |
|---|---|---|---|---|
| **Accuracy / Macro-F1 / MCC** | **2D-CNN (STFT)** (`92.45% / 78.34% / 0.591`) | RBF-SVM (`88.77% / 70.92% / 0.422`) | **2D-CNN (STFT)** (`87.21% / 56.17% / 0.438`) | RBF-SVM (`49.46%` MF1) / RF (`0.411` MCC) |
| **Balanced Accuracy** | **MLP** (`80.39%`) | InceptionTime (`79.42%`) | **ResNet18-1D** (`59.89%`) | 2D-CNN (`57.86%`) ≈ RF (`57.78%`) |
| **Geometric Mean (G-Mean)** | **MLP** (`80.39%`) | InceptionTime (`79.39%`) | **2D-CNN (STFT)** (`37.18%`) | ResNet18-1D (`36.75%`) *(RF = 0.00%!)* |
| **Abnormal / Minority Recall** | **InceptionTime** (`81.34%` `S+V`) | MLP (`80.17%` `S+V`) | `S`: **2D-CNN** (`7.55%`, *all collapse*) · `V`: **ResNet18-1D** (`92.23%`) | `S`: ResNet (`6.66%`) · `V`: RF (`83.80%`) |
| **Recall-Weighted F2 Score** | **MLP** (`64.38%` `S+V` F2) | InceptionTime (`62.88%`) | **2D-CNN (STFT)** (`57.14%` Macro-F2) | ResNet18-1D (`53.28%`) |
| **Distribution Calibration (TVD)** | **RBF-SVM** (`9.67%` vs `11.98%` prev.) | Random Forest (`15.69%`) | **2D-CNN (STFT)** (**`1.31%`** TVD) | RBF-SVM (`5.45%` TVD) |
| **Smallest Weight Footprint** | **2D-CNN (STFT)** (`0.233 MB` FP32 / `0.241 MB` disk) | MLP (`0.349 MB` FP32; `1.420 MB` disk*) | **2D-CNN (STFT)** (`0.233 MB` FP32 / `0.242 MB` disk) | MLP (`0.349 MB` FP32; `1.422 MB` disk*) |
| **Fastest Paired CPU E2E (`B=1`, 1 thr)** | **MLP (NumPy FP32)** (`0.0161 ms` vs `0.5287 ms` sklearn) | 2D-CNN (`0.7342 ms` incl. STFT) | **MLP (NumPy FP32)** (`0.0154 ms` vs `0.5864 ms` sklearn) | 2D-CNN (`0.7834 ms` incl. STFT) |
| **Profile A — Balanced Overall** | **2D-CNN (STFT)** (`86.2 / 100`) | MLP (`73.0`) | **2D-CNN (STFT)** (`93.9 / 100`) | Random Forest (`75.0`) |
| **Profile B — High-Sens. Screening** | **MLP** (`98.6 / 100`) | InceptionTime (`97.5`) | **ResNet18-1D** (`91.9 / 100`) | 2D-CNN (`81.9`) |
| **Profile C — Low-Alarm Compact** | **2D-CNN (STFT)** (`100.0 / 100`) | RBF-SVM (`49.7`) | **2D-CNN (STFT)** (`100.0 / 100`) | BiLSTM (`53.5`) |

*\*Critical fairness caveat:* scikit-learn's `.joblib` inflates `MLP` disk size **4.07×** by bundling Adam moment vectors (`m, v`), imputer, and scaler (`1.422 MB` vs. `0.349 MB` raw FP32 weights), and its Python input-validation wrapper slows single-beat (`B=1`) inference **32.9× (binary) / 38.0× (3-class)** compared to pure NumPy FP32 matrix multiplication! Exact `paper_ds1` re-fits for RBF-SVM and Random Forest (`revision/11_fill_classical_latency_and_prauc.py`, reproducing legacy `.joblib` sizes `7.434 / 7.417 / 21.117 / 8.252 MB` and DS2 accuracy/Macro-F1 identically to 3 decimal places) are included directly in Section 6 below.

![Unified Fair Cross-Model Comparison](figures/fig10_fair_unified_comparison.png)  
*Figure 1 (`fig10_fair_unified_comparison.png`). Four-panel unified fair comparison on DS2 (`N = 41,889`): (a) binary Sensitivity–Specificity operating-point mismatch (bubble area ∝ predicted alert rate, 7.3%–29.6% vs. 11.98% true prevalence); (b) binary-to-three-class rank reversals (`MLP` #1→#7 BalAcc, `ResNet18-1D` #6→#1); (c) composite rankings across three transparent clinical weighting profiles; and (d) paired single-thread binary and three-class E2E CPU latency isolating the 33–38× scikit-learn MLP wrapper overhead.*

---

## 2. Binary Fair Comparison (`N` vs. `S+V`, `N = 41,889`, seed 42)

*Source: `revision/results/fair_comparison_binary_41889.csv` (true prevalence `S+V = 5,017 / 41,889 = 11.98%`).*

### 2A. Complete Discrimination Metrics with 95% Wilson Confidence Intervals

| Model | Family | Acc. (%) [95% CI] | Bal. Acc (%) | G-Mean (%) | Youden J (%) | Macro-F1 (%) | Macro-F2 (%) | MCC | κ | N Spec. (%) | NPV (%) | S+V PPV (%) | S+V Sens. (%) [95% CI] | S+V F1 (%) | S+V F2 (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **2D-CNN (STFT)** | 2D Spec. DL | **92.45** [92.19, 92.70] | 73.69 | 69.43 | 47.38 | **78.34** | **75.24** | **0.591** | **0.570** | **98.36** | 93.41 | **80.28** | 49.01 [47.63, 50.40] | **60.87** | 53.15 |
| **MLP** | Classical ML | 80.57 [80.18, 80.94] | **80.39** | **80.39** | **60.79** | 68.83 | 73.89 | 0.446 | 0.397 | 80.62 | 96.76 | 36.01 | 80.17 [79.04, 81.25] | 49.70 | **64.38** |
| **Random Forest** | Classical ML | 85.67 [85.33, 86.00] | 72.71 | 70.69 | 45.42 | 69.94 | 71.47 | 0.406 | 0.401 | 89.75 | 93.70 | 42.50 | 55.67 [54.29, 57.04] | 48.20 | 52.42 |
| **RBF-SVM** | Classical ML | 88.77 [88.47, 89.07] | 69.22 | 64.27 | 38.44 | 70.92 | 69.84 | 0.422 | 0.419 | 94.93 | 92.51 | 53.87 | 43.51 [42.15, 44.89] | 48.14 | 45.25 |
| **ResNet18-1D** | 1D Wave DL | 78.46 [78.07, 78.86] | 66.42 | 64.51 | 32.85 | 61.53 | 63.82 | 0.259 | 0.243 | 82.26 | 92.44 | 27.95 | 50.59 [49.20, 51.97] | 36.01 | 43.54 |
| **InceptionTime** | 1D Wave DL | 77.95 [77.55, 78.35] | 79.42 | 79.39 | 58.83 | 66.50 | 71.80 | 0.419 | 0.360 | 77.49 | **96.83** | 32.96 | **81.34** [80.24, 82.40] | 46.91 | 62.88 |
| **BiLSTM** | 1D Wave DL | 73.67 [73.24, 74.09] | 63.40 | 61.95 | 26.81 | 57.47 | 59.88 | 0.198 | 0.177 | 76.90 | 91.86 | 22.72 | 49.91 [48.53, 51.29] | 31.22 | 40.27 |

### 2B. Binary Clinical Alarm Burden & Operating-Point Mismatch Diagnostics

Because legacy scripts evaluated each classifier at its **uncalibrated default threshold**, models operate at drastically different alert rates (**4.04× spread** from `7.31%` to `29.56%`, vs. `11.98%` true prevalence):

| Model | Alert Rate (%) | Alert / Prev. Ratio | FPR (%) | FNR (%) | LR+ | LR− | DOR | False Alarms / 1k Beats | Missed Abnormal / 1k Beats | FP per TP | Pareto (MF1)* | Pareto (BalAcc)* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|
| **2D-CNN (STFT)** | **7.31%** | 0.61× *(conservative)* | **1.64** | 50.99 | **29.92** | 0.518 | **57.7** | **14.4** | 61.1 | **0.25** | **✓** | **✓** |
| **RBF-SVM** | 9.67% | 0.81× *(conservative)* | 5.07 | 56.49 | 8.58 | 0.595 | 14.4 | 44.6 | 67.7 | 0.86 | *NR* | *NR* |
| **Random Forest** | 15.69% | 1.31× *(mildly aggr.)* | 10.25 | 44.33 | 5.43 | 0.494 | 11.0 | 90.2 | 53.1 | 1.35 | *NR* | *NR* |
| **ResNet18-1D** | 21.68% | 1.81× *(aggressive)* | 17.74 | 49.41 | 2.85 | 0.601 | 4.7 | 156.2 | 59.2 | 2.58 | — | — |
| **BiLSTM** | 26.31% | 2.20× *(aggressive)* | 23.10 | 50.09 | 2.16 | 0.651 | 3.3 | 203.3 | 60.0 | 3.40 | — | — |
| **MLP** | 26.66% | 2.23× *(aggressive)* | 19.38 | 19.83 | 4.14 | 0.246 | 16.8 | 170.6 | 23.8 | 1.78 | **✓** | **✓** |
| **InceptionTime** | 29.56% | 2.47× *(very aggr.)* | 22.51 | **18.66** | 3.61 | **0.241** | 15.0 | 198.1 | **22.3** | 2.03 | — | **✓** |

*\*Pareto dominance (`pareto5_*`) computed over `(Quality, Disk Size, Controlled B=1 1-thr E2E Latency)` for the 5 benchmarked neural/MLP models. Note `2D-CNN`'s Diagnostic Odds Ratio (`DOR = 57.7`) is **3.4× higher** than `MLP` (`16.8`) and **3.8× higher** than `InceptionTime` (`15.0`), indicating stronger raw separation — yet until thresholds are matched on validation (`val_spec95` / `val_sens80` in `03_multiseed_benchmark.py`), `2D-CNN` misses `2,558` abnormal beats while `MLP` misses `995` and `InceptionTime` misses `936`.*

---

## 3. Three-Class Fair Comparison (`N`, `S`, `V`, `N = 41,889`, seed 42)

*Source: `revision/results/fair_comparison_three_class_41889.csv` (true shares: `N = 88.02%`, `S = 4.30%`, `V = 7.68%`).*

### 3A. Overall & Per-Class Performance Metrics (with 95% Wilson CIs)

| Model | Acc. (%) [95% CI] | Bal. Acc (%) | 3-Cls G-Mean (%) | Macro-F1 (%) | Macro-F2 (%) | MCC | κ | N F1 (%) | S Prec. (%) | S Rec. (%) [95% CI] | S F1 (%) | V Prec. (%) | V Rec. (%) [95% CI] | V F1 (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **2D-CNN (STFT)** | **87.21** [86.89, 87.53] | 57.86 | **37.18** | **56.17** | **57.14** | **0.438** | **0.437** | **92.92** | **7.70** | **7.55** [6.42, 8.86] | **7.63** | **63.00** | 73.76 [72.21, 75.25] | **67.96** |
| **RBF-SVM** | 83.05 [82.69, 83.40] | 54.27 | 31.09 | 49.46 | 51.95 | 0.360 | 0.352 | 90.82 | 4.35 | 4.89 [3.98, 5.98] | 4.60 | 42.61 | 69.90 [68.29, 71.46] | 52.94 |
| **Random Forest** | 85.26 [84.91, 85.59] | 57.78 | **0.00** | 48.83 | 53.20 | 0.411 | 0.401 | 91.50 | 0.00 | 0.00 [0.00, 0.21] | 0.00 | 40.92 | 83.80 [82.49, 85.03] | 54.99 |
| **ResNet18-1D** | 78.47 [78.07, 78.86] | **59.89** | 36.75 | 48.31 | 53.28 | 0.357 | 0.326 | 87.04 | 5.82 | 6.66 [5.60, 7.91] | 6.21 | 35.91 | **92.23** [91.25, 93.10] | 51.69 |
| **BiLSTM** | 80.95 [80.57, 81.33] | 53.52 | 13.54 | 45.49 | 49.24 | 0.313 | 0.300 | 88.92 | 0.78 | 0.39 [0.19, 0.80] | 0.52 | 34.30 | 74.75 [73.22, 76.22] | 47.02 |
| **MLP** | 78.71 [78.31, 79.10] | 48.29 | 27.28 | 43.21 | 45.57 | 0.227 | 0.219 | 87.74 | 5.79 | 4.28 [3.43, 5.31] | 4.92 | 27.53 | 56.31 [54.59, 58.02] | 36.98 |
| **InceptionTime** | 66.40 [65.95, 66.85] | 48.59 | 23.72 | 38.81 | 42.07 | 0.235 | 0.191 | 79.84 | 0.98 | 2.61 [1.97, 3.45] | 1.42 | 23.02 | 74.35 [72.81, 75.83] | 35.15 |

> **Why 3-Class G-Mean exposes `Random Forest`:** Although RF achieves `85.26%` accuracy and `57.78%` balanced accuracy (nearly tied with `2D-CNN`'s `57.86%`), it detects **0 out of 1,801 true `S` beats** (`2` total `S` predictions across all `41,889` beats!). Its 3-class geometric mean collapses to **`0.00%`**, whereas `2D-CNN` (`37.18%`) and `ResNet18-1D` (`36.75%`) maintain non-zero recall across all three classes.

### 3B. Three-Class Leakage, False-Alarm Overload, and Legacy Weighting Asymmetry

| Model | Legacy 3-Cls Weight (`w_S`) | S→N (%) | S→V (%) | S FP / TP | V→N (%) | V FP / TP | Pred. Share (N / S / V %) | Dist. TVD (%)* | Pareto (MF1) | Pareto (BalAcc) |
|---|---|---:|---:|---:|---:|---:|---|---:|:---:|:---:|
| **2D-CNN (STFT)** | `sqrt` (**6.23**) | 90.62 | 1.83 | **12.0** | 21.86 | **0.59** | 86.8 / 4.2 / 9.0 | **1.31%** | **✓** | **✓** |
| **RBF-SVM** | `val_select(inv=38.81)` | 65.24 | 29.87 | 22.0 | 29.91 | 1.35 | 82.6 / 4.8 / 12.6 | 5.45% | *NR* | *NR* |
| **MLP** | `val_select(inv=38.81)` | 91.84 | 3.89 | 16.3 | 38.65 | 2.63 | 81.1 / 3.2 / 15.7 | 8.03% | **✓** | **✓** |
| **Random Forest** | `val_select(inv=38.81)` | 97.95 | 2.05 | ∞ *(0 TP)* | 16.14 | 1.44 | 84.3 / 0.0 / 15.7 | 8.05% | *NR* | *NR* |
| **BiLSTM** | `inverse` (**38.81**) | 93.61 | 6.00 | 127.7 | 24.69 | 1.92 | 81.1 / 2.2 / 16.7 | 9.05% | — | — |
| **ResNet18-1D** | `inverse` (**38.81**) | 87.01 | 6.33 | 16.2 | 6.69 | 1.78 | 75.4 / 4.9 / 19.7 | 12.67% | — | **✓** |
| **InceptionTime** | `inverse` (**38.81**) | **64.52** | 32.87 | 101.3 | **4.79** | 3.34 | 63.7 / 11.5 / 24.8 | **24.30%** | — | — |

*\*Total Variation Distance `TVD = 0.5 * sum(|p_pred - p_true|)`: `2D-CNN` used dampened `sqrt` weighting (`w_S = 6.23`), producing almost exact marginal calibration (`TVD = 1.31%`), whereas all three 1D DL models were handicapped in legacy scripts by extreme `w_S = 38.81` (`TVD = 9.05%–24.30%`, emitting up to `4,762` false `S` alarms for `47` TPs in InceptionTime!). Re-running under `--protocol strict_fair --weight-scheme sqrt` removes this confound.*

---

## 4. Cross-Task Comparison & Rank Reversals (Binary → Three-Class)

*Source: `revision/results/fair_comparison_cross_task_summary.csv`.*

| Model | Bin MF1 (#Rank) | 3C MF1 (#Rank) | Δ MF1 (pp) | Avg MF1 Rank | Bin BalAcc (#Rank) | 3C BalAcc (#Rank) | Δ BalAcc (pp) | Avg BalAcc Rank | Δ MCC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **2D-CNN (STFT)** | 78.34 (#1) | 56.17 (#1) | −22.18 | **1.0** | 73.69 (#3) | 57.86 (#2) | −15.83 | **2.5** | −0.153 |
| **RBF-SVM** | 70.92 (#2) | 49.46 (#2) | −21.47 | 2.0 | 69.22 (#5) | 54.27 (#4) | −14.96 | 4.5 | −0.062 |
| **Random Forest** | 69.94 (#3) | 48.83 (#3) | −21.11 | 3.0 | 72.71 (#4) | 57.78 (#3) | −14.93 | 3.5 | +0.006 |
| **ResNet18-1D** | 61.53 (#6) | 48.31 (#4) | −13.22 | 5.0 | 66.42 (#6) | **59.89 (#1)** | **−6.53** | 3.5 | **+0.098** |
| **MLP** | 68.83 (#4) | 43.21 (#6) | −25.62 | 5.0 | **80.39 (#1)** | 48.29 (#7) | **−32.10** | 4.0 | −0.219 |
| **InceptionTime** | 66.50 (#5) | 38.81 (#7) | **−27.69** | 6.0 | 79.42 (#2) | 48.59 (#6) | −30.82 | 4.0 | −0.183 |
| **BiLSTM** | 57.47 (#7) | 45.49 (#5) | **−11.98** | 6.0 | 63.40 (#7) | 53.52 (#5) | −9.88 | 6.0 | +0.115 |

Two dramatic rank reversals jump out immediately:
1. **`MLP` & `InceptionTime` collapse from Binary BalAcc `#1/#2` (`80.4% / 79.4%`) to 3-Class `#7/#6` (`48.3% / 48.6%`, drops of `−32.1` and `−30.8 pp`)** once abnormal beats must be separated into `S` vs. `V`.
2. **`ResNet18-1D` & `BiLSTM` actually *gain* MCC (+0.098, +0.115) in 3-class** because ResNet18-1D separates wide-QRS `V` beats strongly (`92.23%` recall), jumping from Binary BalAcc `#6` to 3-Class **`#1` (`59.89%`)**!

---

## 5. Transparent Multi-Profile Composite Rankings (0–100 Scale)

To eliminate metric cherry-picking, each indicator is min–max normalized across the 7 models (`0` = worst, `100` = best) under three explicit clinical weighting profiles (`revision/results/fair_comparison_composite_rankings.csv`):
- **Profile A (Balanced Overall):** `0.35·Macro-F1 + 0.35·BalAcc + 0.30·MCC`
- **Profile B (High-Sensitivity Screening):** Binary `0.40·SV_Rec + 0.25·BalAcc + 0.20·G-Mean + 0.15·NPV`; 3-Class `0.30·BalAcc + 0.25·S_Rec + 0.25·V_Rec + 0.20·Macro-F2`
- **Profile C (Low-Alarm Compact Edge):** Binary `0.30·MF1 + 0.25·SV_PPV + 0.20·N_Spec + 0.25·(−log₁₀ Disk MB)`; 3-Class `0.30·MF1 + 0.25·V_PPV + 0.20·N_Rec + 0.25·(−log₁₀ Disk MB)`

| Model | Bin: A (Rank) | Bin: B (Rank) | Bin: C (Rank) | 3C: A (Rank) | 3C: B (Rank) | 3C: C (Rank) | **Mean A** | **Mean B** | **Mean C** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **2D-CNN (STFT)** | **86.2 (#1)** | 33.8 (#4) | **100.0 (#1)** | **93.9 (#1)** | 81.9 (#2) | **100.0 (#1)** | **90.0 (#1)** | 57.8 (#3) | **100.0 (#1)** |
| **Random Forest** | 55.9 (#4) | 41.6 (#3) | 38.5 (#3) | 75.0 (#2) | 58.4 (#3) | 51.4 (#3) | 65.5 (#2) | 50.0 (#5) | 45.0 (#3) |
| **RBF-SVM** | 51.7 (#5) | 13.0 (#6) | 49.7 (#2) | 58.4 (#4) | 54.2 (#4) | 47.0 (#4) | 55.0 (#3) | 33.6 (#6) | 48.3 (#2) |
| **ResNet18-1D** | 17.7 (#6) | 16.5 (#5) | 18.1 (#7) | 72.7 (#3) | **91.9 (#1)** | 44.4 (#5) | 45.2 (#4) | 54.2 (#4) | 31.2 (#6) |
| **MLP** | 73.0 (#2) | **98.6 (#1)** | 37.6 (#5) | 8.9 (#6) | 18.8 (#7) | 38.7 (#6) | 40.9 (#5) | 58.7 (#2) | 38.2 (#4) |
| **InceptionTime** | 65.0 (#3) | 97.5 (#2) | 37.7 (#4) | 2.0 (#7) | 22.0 (#6) | 21.0 (#7) | 33.5 (#6) | **59.7 (#1)** | 29.4 (#7) |
| **BiLSTM** | 0.0 (#7) | 6.8 (#7) | 19.4 (#6) | 41.4 (#5) | 37.2 (#5) | 53.5 (#2) | 20.7 (#7) | 22.0 (#7) | 36.4 (#5) |

---

## 6. Paired End-to-End CPU Latency & True Footprint Parity (Binary & Three-Class)

*Intel Xeon @ 2.60 GHz (2 vCPUs, CPU-only, Linux 6.1.158+, Python 3.11.2, PyTorch 2.15.0, scikit-learn 1.9.1). Inside every timed iteration, `T_pre + T_model == T_e2e`.*

| Task | Model | Params (+Buf) | FP32 MB | Disk MB (Ratio) | MACs (M) | `B=1` 1-thr Pre / Mod / **E2E** (ms) | Pre % | `B=128` 1-thr E2E (ms) | `B=1` 2-thr E2E (ms) | `B=128` 2-thr E2E (ms) |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| **Binary** | **MLP (NumPy FP32)** | 91,393 (0) | 0.349 | *0.349 (1.00×)* | 0.09 | 0.0028 / 0.0133 / **0.0161** | 17.3% | **0.0022** | **0.0162** | **0.0022** |
| **Binary** | **MLP (sklearn)** | 91,393 (0) | 0.349 | 1.420 (4.07×) | 0.09 | 0.3245 / 0.1875 / **0.5287** | 61.4% | 0.0118 | 0.6065 | 0.0132 |
| **Binary** | **2D-CNN (STFT)** | **60,674** (352) | **0.233** | **0.241** (1.04×) | 3.24 | 0.1654 / 0.5651 / **0.7342** | 22.5% | 0.3435 | 0.7307 | 0.1567 |
| **Binary** | **ResNet18-1D** | 964,226 (4,800) | 3.697 | 3.734 (1.01×) | 14.63 | 0.0105 / 1.7333 / **1.7452** | 0.6% | 0.5296 | 2.0762 | 0.2978 |
| **Binary** | **InceptionTime** | 118,786 (1,216) | 0.458 | 0.494 (1.08×) | 38.05 | 0.0103 / 2.6189 / **2.6329** | 0.4% | 2.4678 | 4.0831 | 1.3329 |
| **Binary** | **BiLSTM** | 134,402 (0) | 0.513 | 0.519 (1.01×) | 42.80 | 0.0135 / 3.3202 / **3.3363** | 0.4% | 1.5811 | 4.7025 | 1.6117 |
| **Binary** | **RBF-SVM** *(unw.)* | 1,494 SVs × 648 | 3.699 | 7.434 (2.01×) | 0.97 | 0.2960 / 0.5309 / **0.8435** | 35.1% | 0.3976 | 0.8651 | 0.4004 |
| **Binary** | **Random Forest** *(unw.)* | 200 trees (95,964) | 2.196 | 7.417 (3.38×) | 7.1k cmp | 0.3413 / 7.4529 / **7.7700** | 4.4% | 0.0817 | 33.3981† | 0.3457 |
| **3-Class** | **MLP (NumPy FP32)** | 91,523 (0) | 0.349 | *0.349 (1.00×)* | 0.09 | 0.0027 / 0.0128 / **0.0154** | 17.4% | **0.0024** | **0.0160** | **0.0028** |
| **3-Class** | **MLP (sklearn)** | 91,523 (0) | 0.349 | 1.422 (4.07×) | 0.09 | 0.3457 / 0.2322 / **0.5864** | 59.0% | 0.0144 | 0.5905 | 0.0130 |
| **3-Class** | **2D-CNN (STFT)** | **60,739** (352) | **0.233** | **0.242** (1.04×) | 3.24 | 0.1679 / 0.6091 / **0.7834** | 21.4% | 0.3054 | 0.7457 | 0.1773 |
| **3-Class** | **ResNet18-1D** | 964,483 (4,800) | 3.698 | 3.735 (1.01×) | 14.63 | 0.0104 / 1.7272 / **1.7404** | 0.6% | 0.5203 | 2.1715 | 0.3130 |
| **3-Class** | **InceptionTime** | 118,851 (1,216) | 0.458 | 0.494 (1.08×) | 38.05 | 0.0123 / 2.9230 / **2.9372** | 0.4% | 2.3733 | 5.3189 | 1.2626 |
| **3-Class** | **BiLSTM** | 134,531 (0) | 0.513 | 0.519 (1.01×) | 42.80 | 0.0164 / 3.7494 / **3.7646** | 0.4% | 1.6092 | 7.4036 | 1.2871 |
| **3-Class** | **RBF-SVM** *(bal.)* | 4,238 SVs × 648 | 10.508 | 21.117 (2.01×) | 2.75 | 0.2998 / 1.4819 / **1.7952** | 16.7% | 1.3423 | 1.8158 | 1.3528 |
| **3-Class** | **Random Forest** *(unw.)* | 200 trees (97,174) | 2.595 | 8.252 (3.18×) | 7.5k cmp | 0.3268 / 7.5876 / **7.9158** | 4.1% | 0.0817 | 33.4783† | 0.2620 |

*†At `B=1`, `RandomForest(n_jobs=2)` incurs heavy joblib thread-pool dispatch overhead (`33.4 ms` vs `7.8–7.9 ms` single-threaded). `FP32 MB` for SVM/RF reports FP32-equivalent tensor memory (native `float64` is 2×; source: `revision/results/classical_paper_ds1_complexity_latency.csv`).*

*Note on PyTorch `MLP1D` (`models/mlp.py`):* Our newly added `MLP1D` (`648 → 128 → 64 → C`, optional `rr_dim`, `91,458` binary / `91,523` 3-class params, `0.349 MB` FP32, `0.352 MB` `.pt` checkpoint) gives the MLP the **exact same PyTorch runtime, optimizer, scheduler, and checkpoint serialization** as all 1D and 2D deep models (~`0.046 ms` streaming `B=1` E2E verified during smoke test!). Also remember that in online streaming, **600.0 ms post-R buffering wait** dominates all compute latencies (`~770×` 2D-CNN `B=1` E2E!).

---

## 7. Ten-Axis Legacy Confound Audit & `strict_fair` Resolution Matrix

*Source: `revision/results/fair_comparison_confound_audit.csv`.*

| ID | Severity | Confound Axis | Legacy Asymmetry Audited in Repo | Who Benefited / Was Penalized | Control Implemented in `03_multiseed_benchmark.py --protocol strict_fair` |
|---|---|---|---|---|---|
| **A1** | **Critical** | Weighting search budget | Classical ML got 2 val tries (`none` vs `weighted`); DL got 1 fixed scheme. | Classical ML | Identical candidate set for ALL 8 models: fixed `{none,sqrt,inverse}` OR equal 3-way `val_select`. |
| **A2** | **Critical** | 3-class weight severity | `2D-CNN` used `sqrt` (`w_S=6.23`); 1D DL & classical used full `inverse` (`w_S=38.81`). | `2D-CNN` (higher prec/F1); 1D DL (over-predicted S/V) | Identical formula via `sample_weight` (classical) & `CrossEntropyLoss(weight)` (DL); default `sqrt`. |
| **A3** | **Critical** | Unmatched decision thresholds | Binary alert rate spans `7.31%` (`2D-CNN`) to `29.56%` (`InceptionTime`) vs `11.98%` prev. (`4.04×`). | `2D-CNN` on F1; `MLP`/`IncTime` on BalAcc | Identical val-only calibration: `default`, `val_max_macro_f1`, `val_max_bal_acc`, `val_spec95`, `val_sens80`. |
| **A4** | **High** | DL epochs, patience & scheduler | `2D-CNN` `30/6/RLROP` vs `ResNet18` `20/5/none` vs `IncTime`/`BiLSTM` `15/4/none`; grad clip BiLSTM only. | `2D-CNN (STFT)` | Unified recipe for all PyTorch models (incl. `MLP1D`): `AdamW(1e-3,1e-4)`, `B=128`, `30 ep`, `pat=6`, `RLROP(0.5,2)`, `clip=1.0`. |
| **A5** | **High** | Private Gaussian noise aug. | `σ=0.01` applied only to 1D waveform DL; omitted from `2D-CNN` & classical ML. | 1D Waveform DL | Unified `--noise-std` (default `0.0`) applied to raw `(2, 324)` train waveforms *before* any model transform. |
| **A6** | **High** | DS1 validation `S` skew | 4 val records (`201,203,209,223`) hold **65.11% (`586/900`)** of DS1 `S` beats (`314` in train). | Penalizes all models on `S` | Keeps exact `paper_ds1` default + adds `--split-mode stratified_ds1` (DS2 `N=41,889` untouched). |
| **A7** | **High** | MLP wrapper & disk overhead | `sklearn` wrapper adds `33–38×` `B=1` latency & `4.07×` disk bloat (Adam `m,v`). | Penalizes `MLP` vs PyTorch CNNs | Reports raw FP32 MB + disk MB, `MLP (NumPy FP32)` timing, AND weight-equivalent `MLP1D` (`MLP_PyTorch`). |
| **A8** | **Moderate** | Feature normalization | Classical used 648-feature `StandardScaler` (`1,296` stats); DL used 2-lead z-norm (`4` stats). | Alignment-dependent | `--norm-mode lead_z` default applies identical per-lead training z-norm to classical & DL. |
| **A9** | **Moderate** | Threading & timing repeats | `RF(n_jobs=-1)` vs 1-thread PyTorch; legacy `03_` used `20/100` vs `30/150` repeats. | `RF` & batch latency | Enforces identical `--threads` on `OMP/MKL/OPENBLAS`, `torch`, `RF(n_jobs)`; identical warm-up/repeats. |
| **A10** | **Moderate** | Single seed & legacy CSV bugs | Seed 42 only; `master_test_results.csv` mixed `N=49,294` cohorts + `1,000×` bin. classical latency bug. | Variance & historical tables | Exact `N=41,889` recomputation + 95% Wilson CIs + 5-seed `mean±SD`, Holm-McNemar & DS2 Wilcoxon. |

*Bonus architecture verification:* Code audit of `experiments/40_train_2dcnn_stft.py` & `models/cnn2d_stft.py` confirmed `CNN2D` applies `MaxPool2d(2)` after conv blocks **1–3** (not 1–2 as previously stated in Table III) with dataset-wide per-lead raw z-normalization (`X_train.mean(axis=(0, 2))`). All manuscript files (`revised_manuscript.{md,tex,pdf}`) have been corrected accordingly.

---

## 8. Reproducible Commands for Full Local MIT-BIH Execution

Once `data/raw/mit-bih-arrhythmia-database-1.0.0/` is placed locally, run:

```bash
# 1. Extract the exact 38-record (MLII + V1) two-lead DS1/DS2 dataset
python experiments/33_build_two_lead_dataset.py

# 2. Primary STRICTLY FAIR 5-seed benchmark (all 8 models incl. MLP_PyTorch, Binary & 3-Class)
python revision/03_multiseed_benchmark.py \
  --protocol strict_fair --weight-scheme sqrt --split-mode paper_ds1 \
  --norm-mode lead_z --noise-std 0.0 --threads 1 \
  --seeds 42 123 2026 7 99 --tasks binary three_class \
  --out-dir outputs/fair_multiseed_sqrt

# 3. Optional equal 3-way validation class-weight sweep ({none, sqrt, inverse} for EVERY model)
python revision/03_multiseed_benchmark.py \
  --protocol strict_fair --weight-scheme val_select --split-mode paper_ds1 \
  --threads 1 --seeds 42 123 2026 7 99 --out-dir outputs/fair_multiseed_valselect

# 4. Optional DS1 record-stratified ablation (rebalances train/val S beats; DS2 100% untouched)
python revision/03_multiseed_benchmark.py \
  --protocol strict_fair --weight-scheme sqrt --split-mode stratified_ds1 \
  --threads 1 --seeds 42 123 2026 7 99 --out-dir outputs/fair_multiseed_stratds1

# 5. Direct ablation reproducing legacy asymmetric settings
python revision/03_multiseed_benchmark.py \
  --protocol legacy_replica --threads 1 --seeds 42 123 2026 7 99 \
  --out-dir outputs/legacy_replica_multiseed

# 6. Auto-generate publication Markdown & IEEE LaTeX tables (default + tuned + McNemar)
python revision/06_update_manuscript_tables.py \
  --multiseed-dir outputs/fair_multiseed_sqrt \
  --out-dir revision/generated_tables
```

*Generated artifacts verified in this session:* `revision/results/fair_comparison_{binary_41889,three_class_41889,cross_task_summary,composite_rankings,confound_audit}.csv`, `revision/results/real_ds2_*.csv` (9 verified real MIT-BIH CSVs incl. 3-seed `{42, 123, 2026}` summaries), `revision/figures/fig10_fair_unified_comparison.{png,pdf}`, `fig12_real_ds2_before_after.{png,pdf}`, `fig13_real_ds2_multiseed3_stability.{png,pdf}`, `revision/fair_comparison_report.{md,pdf}`, `revision/enhanced_fair_results_report.pdf`, `models/mlp.py` (`MLP1D`), and `revision/{03_multiseed_benchmark,06_update_manuscript_tables,09_compile_real_enhanced_results,10_compile_multiseed3_results}.py`.

---

## 9. Verified Enhanced Strictly Fair Results on Real MIT-BIH DS2 (`N = 41,889`; All-8 & 3-Seed Uncapped)

All ten legacy confounds (`A1–A10`) and five `S`-class collapse mechanisms were resolved simultaneously on SHA-256-authenticated MIT-BIH v1.0.0 (`144/144` `.dat/.hea/.atr` files matched against PhysioNet `SHA256SUMS.txt`) using **identical shared controls across every model** (`src/fair_ecg_features.py`, zero DS2 test leakage): `stratified_ds1` (`val = {109, 122, 207, 223}`, raising training `S` beats **2.30×** from `314 → 721`), ECG cleaning + per-beat z-normalization, 3× training-only physiological minority augmentation, shared causal Huber patient-template + RR-interval features (`RRFusionNet(32)` for DL / concatenation for ML), uniform `sqrt` class weighting, and validation-only decision rules. **Total executed: 82 model×seed runs, 451 confusion-matrix-verified operating-point rows (every matrix sums to exactly `41,889`).**

### 9A. Regime `E1` — All 8/8 Models Balanced (`--normal-cap 2500`, Full-RR 20 Feats, Seed 42)
*Source: `revision/results/real_ds2_all8_full_cap2500.csv` & `real_ds2_all8_mcnemar.csv`. **16/16** model×task pairs improved simultaneously on both Accuracy and Macro-F1 (zero regressions). Holm–McNemar ($\alpha=0.05$): **28/28** binary and **27/28** 3-class pairs significant (sole non-sig.: 3C `2D-CNN` `92.000%` vs. `InceptionTime` `92.010%`, $p_{\text{Holm}}=0.955$).*

| Model | Bin. Acc / MF1 (`def`) | Δ Bin. MF1 | 3C Acc / MF1 (`def`) | Δ 3C MF1 | 3C `S`-Rec (`def → jnt`) | 3C `V`-Rec | `S`-AUC | E2E `B=1` Bin / 3C (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **MLP (sklearn)** | **94.46 / 87.33%** | +18.50 pp | **94.60 / 78.54%** | **+35.33 pp** | 44.25% → 56.08% | 95.55% | 0.934 | 0.86 / 0.92 |
| **InceptionTime** | 85.27 / 75.47% | +8.97 pp | 92.01 / 71.82% | +33.02 pp | 34.31% → 59.91% | 96.49% | 0.921 | 3.76 / 3.97 |
| **RBF-SVM** | 93.61 / 84.35% | +13.43 pp | 93.48 / 70.75% | +21.29 pp | 17.88% → 38.15% | 97.42% | 0.779 | 1.22 / 1.13 |
| **MLP (PyTorch)**\* | 81.72 / 71.91% | +3.08 pp | 85.16 / 68.79% | +25.58 pp | **86.17% → 90.95%** | 93.44% | **0.949** | **0.83 / 0.83** |
| **Random Forest** | 91.31 / 80.76% | +10.82 pp | 92.90 / 67.48% | +18.65 pp | 13.88% → 22.38% | **98.23%** | 0.594 | 12.91 / 12.92 |
| **2D-CNN (STFT)** | 92.73 / 78.40% | +0.06 pp | 92.00 / 64.28% | +8.11 pp | 10.83% → 44.59% | 83.30% | 0.874 | 1.78 / 1.79 |
| **BiLSTM** | 88.91 / 77.11% | +19.64 pp | 86.73 / 63.44% | +17.95 pp | 24.82% → 8.44% | 96.33% | 0.720 | 4.52 / 4.63 |
| **ResNet18-1D** | 86.49 / 74.87% | +13.34 pp | 88.45 / 59.25% | +10.94 pp | 10.83% → 18.38% | 84.05% | 0.793 | 2.73 / 2.72 |

*\*`MLP (PyTorch)` deltas relative to legacy `MLP` baseline.*

![Before vs After Real MIT-BIH DS2 Enhancement](figures/fig12_real_ds2_before_after.png)  
*Figure 2 (`fig12_real_ds2_before_after.png`). Before-vs.-after impact on untouched real MIT-BIH DS2 (`N = 41,889`, seed 42) across `E1` (all 8/8), `E2` (causal `+0 ms`), and `E3` (full-RR `+1 beat`).*

### 9B. Complete Three-Seed (`{42, 123, 2026}`) Uncapped DS2 Benchmarks — Mean ± SD (`ddof = 1`)
*Source: `revision/results/real_ds2_multiseed3_deltas.csv` (`363` CM-verified rows across `36` `E2` causal runs + `30` `E3` full-RR runs). **22/22** multi-seed means beat legacy morphology-only simultaneously on Accuracy, Macro-F1, and 3-class `S`-recall with zero regressions.*

**Binary (`N` vs. `S+V`, `default` rule):**

| Regime | Model | Acc. (%) Mean ± SD | MF1 (%) Mean ± SD | Δ MF1 (pp) | Bal. Acc (%) | `S+V` Rec (%) | ROC / PR-AUC | MCC | E2E `B=1` (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **E2** *(+0 ms)* | **MLP (sklearn)** | **95.01 ± 1.02** | **88.44 ± 2.67** | +19.61 | **89.61 ± 4.00** | 82.50 ± 7.96 | **0.980 / 0.886** | **0.770** | 0.88 |
| **E2** *(+0 ms)* | RBF-SVM | 94.67 ± 0.02 | 86.01 ± 0.03 | +15.08 | 82.61 ± 0.03 | 66.75 ± 0.10 | 0.830 / 0.755 | 0.728 | 1.58 |
| **E2** *(+0 ms)* | 2D-CNN (STFT) | 94.00 ± 1.69 | 84.41 ± 4.20 | +6.07 | 81.50 ± 4.09 | 65.07 ± 7.61 | 0.961 / 0.833 | 0.695 | 1.81 |
| **E2** *(+0 ms)* | Random Forest | 93.73 ± 0.27 | 84.08 ± 0.46 | +14.13 | 81.84 ± 0.02 | 66.20 ± 0.37 | 0.923 / 0.781 | 0.685 | 13.14 |
| **E2** *(+0 ms)* | ResNet18-1D | 90.37 ± 4.40 | 81.49 ± 5.68 | **+19.96** | 87.65 ± 1.95 | 84.07 ± 6.14 | 0.958 / 0.835 | 0.654 | 2.79 |
| **E2** *(+0 ms)* | MLP (PyTorch) | 87.86 ± 3.12 | 77.80 ± 3.68 | +8.98 | 86.37 ± 1.15 | **84.41 ± 1.84** | 0.953 / 0.800 | 0.591 | **0.86** |
| **E3** *(+1 beat)* | **MLP (sklearn)** | **95.25 ± 0.54** | **88.76 ± 1.42** | **+19.94** | **88.94 ± 2.10** | 80.65 ± 4.20 | **0.981 / 0.892** | **0.776** | 0.88 |
| **E3** *(+1 beat)* | RBF-SVM | 94.46 ± 0.05 | 85.58 ± 0.10 | +14.65 | 82.49 ± 0.03 | 66.76 ± 0.12 | 0.853 / 0.769 | 0.718 | 1.61 |
| **E3** *(+1 beat)* | 2D-CNN (STFT) | 94.34 ± 0.40 | 85.51 ± 1.02 | +7.17 | 82.97 ± 1.89 | 68.00 ± 4.32 | 0.960 / 0.843 | 0.715 | 1.78 |
| **E3** *(+1 beat)* | Random Forest | 93.68 ± 0.20 | 84.06 ± 0.43 | +14.11 | 82.01 ± 0.27 | 66.67 ± 0.36 | 0.926 / 0.790 | 0.684 | 13.38 |
| **E3** *(+1 beat)* | MLP (PyTorch) | 90.29 ± 1.18 | 80.87 ± 1.10 | +12.04 | 87.42 ± 1.49 | **83.65 ± 4.94** | 0.955 / 0.818 | 0.637 | **0.83** |

**Three-Class (`N`, `S`, `V`, `default` & `val_joint` rules):**

| Reg. | Model | Rule | Acc. (%) Mean ± SD | MF1 (%) Mean ± SD | Δ MF1 (pp) | Bal. Acc (%) | `S`-Rec (%) Mean ± SD | `S`-Prec (%) | `S`-F1 (%) | `V`-Rec (%) | `S`-AUC |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **E2** | MLP (PyTorch) | `def` | 91.54 ± 1.53 | **73.42 ± 2.59** | **+30.20** | 78.71 ± 1.75 | **49.49 ± 7.14** | 36.74 | **41.77 ± 4.18** | 93.20 | **0.919** |
| **E2** | MLP (PyTorch) | `jnt` | 89.59 ± 2.25 | 72.17 ± 4.49 | +28.96 | **81.33 ± 2.79** | **60.91 ± 8.02** | 31.15 | **40.92 ± 7.22** | 92.32 | **0.919** |
| **E2** | ResNet18-1D | `def` | 94.21 ± 0.51 | 73.13 ± 0.53 | +24.82 | 72.46 ± 1.11 | 24.28 ± 5.08 | 44.27 | 31.25 ± 5.11 | 95.61 | 0.899 |
| **E2** | ResNet18-1D | `jnt` | 93.01 ± 1.14 | **74.37 ± 0.93** | +26.05 | 76.35 ± 4.35 | 40.14 ± 13.42 | 35.43 | 36.88 ± 7.08 | 93.36 | 0.899 |
| **E2** | MLP (sklearn) | `def` | 94.27 ± 0.22 | 71.04 ± 2.24 | +27.83 | 69.90 ± 1.48 | 17.29 ± 5.55 | 36.58 | 23.39 ± 6.58 | 94.39 | 0.917 |
| **E2** | MLP (sklearn) | `jnt` | 94.09 ± 0.20 | 72.56 ± 2.00 | +29.35 | 71.65 ± 1.42 | 23.17 ± 5.84 | 36.11 | 28.11 ± 5.48 | 94.25 | 0.917 |
| **E2** | RBF-SVM | `def` | **94.64 ± 0.02** | 70.05 ± 0.03 | +20.59 | 68.63 ± 0.11 | 11.62 ± 0.06 | 31.06 | 16.91 ± 0.06 | **95.67** | 0.744 |
| **E2** | 2D-CNN (STFT) | `def` | 92.65 ± 1.92 | 69.15 ± 1.48 | +12.98 | 67.76 ± 1.27 | 22.04 ± 7.86 | 31.76 | 24.09 ± 3.68 | 84.41 | 0.873 |
| **E2** | 2D-CNN (STFT) | `jnt` | 90.63 ± 3.22 | 69.80 ± 1.92 | +13.64 | 70.59 ± 1.35 | 38.35 ± 9.08 | 25.10 | 29.17 ± 3.10 | 79.23 | 0.873 |
| **E2** | Random Forest | `def` | 93.67 ± 0.26 | 65.21 ± 0.52 | +16.38 | 65.97 ± 0.32 | 6.89 ± 0.17 | **47.88** | 12.03 ± 0.41 | 93.05 | 0.610 |
| **E3** | MLP (sklearn) | `def` | **94.66 ± 0.29** | **74.70 ± 4.56** | **+31.49** | 73.10 ± 4.97 | 28.39 ± 16.34 | 43.38 | 33.77 ± 15.21 | 92.86 | **0.937** |
| **E3** | MLP (sklearn) | `jnt` | **94.52 ± 0.24** | **76.67 ± 4.15** | **+33.46** | 76.37 ± 5.82 | 38.57 ± 19.32 | **44.00** | 40.39 ± 13.96 | 93.16 | **0.937** |
| **E3** | MLP (PyTorch) | `def` | 90.83 ± 1.47 | 74.20 ± 3.71 | +30.99 | **81.91 ± 4.77** | **61.69 ± 13.32** | 33.89 | **43.69 ± 10.68** | 91.89 | 0.925 |
| **E3** | MLP (PyTorch) | `jnt` | 90.16 ± 0.71 | 72.43 ± 1.22 | +29.22 | 81.06 ± 4.45 | 58.02 ± 13.03 | 33.22 | 42.23 ± 8.42 | 93.75 | 0.925 |
| **E3** | 2D-CNN (STFT) | `def` | 91.15 ± 1.59 | 70.02 ± 3.67 | +13.86 | 71.20 ± 4.30 | 34.87 ± 9.27 | 30.52 | 31.68 ± 11.88 | 84.24 | 0.879 |
| **E3** | 2D-CNN (STFT) | `jnt` | 90.26 ± 3.84 | 69.72 ± 5.44 | +13.55 | 70.30 ± 5.60 | 41.68 ± 4.93 | 27.97 | 32.49 ± 12.31 | 75.28 | 0.879 |
| **E3** | RBF-SVM | `def` | 94.39 ± 0.06 | 69.72 ± 0.19 | +20.26 | 68.53 ± 0.13 | 11.46 ± 0.19 | 26.34 | 15.97 ± 0.34 | **95.81** | 0.759 |
| **E3** | Random Forest | `def` | 94.17 ± 0.30 | 66.37 ± 0.74 | +17.54 | 66.56 ± 0.14 | 7.03 ± 0.37 | 44.41 | 12.14 ± 0.60 | 94.24 | 0.670 |

![Three-Seed Stability Across Uncapped Real MIT-BIH DS2](figures/fig13_real_ds2_multiseed3_stability.png)  
*Figure 3 (`fig13_real_ds2_multiseed3_stability.png`). Three-seed (`{42, 123, 2026}`) mean ± 1 SD with per-seed markers (`○` 42, `□` 123, `△` 2026) on untouched real MIT-BIH DS2 (`N = 41,889`). Exposes the single-seed ranking flip where `MLP (sklearn)` overtakes `2D-CNN (STFT)` in strictly causal `E2` binary (`88.44%` vs `84.41%` MF1).*

### 9C. Key Soft-Vote Ensembles (Equal-Weight, Seed 42, Zero DS2 Tuning)
- **Binary peak (`E3 All5_Full`):** `95.31%` Acc / `88.57%` MF1 (`MCC 0.772`); causal `E2 All6_Causal`: `94.92% / 87.72%`.
- **3-Class peaks:** `E1 Top3_E1` (`MLP+MLP-PT+IncTime`) **`94.21%` Acc / `80.42%` BalAcc / `78.59%` MF1 / `48.08%` `S`-Rec / `47.45%` `S`-Prec** (`S`-ROC `0.964`); `E3 Top3_Fast_Full` **`94.92% / 78.40%` MF1 / `39.26%` `S`-Rec**; strictly causal `E2 3DL_Causal` **`95.00% / 76.27%` MF1 / `29.37%` `S`-Rec / `48.53%` `S`-Prec** (`+0 ms`).
- **Peak single-seed 3-Class / Binary runs:** `E3 MLP (sklearn)` seed 123 hit **`94.79%` Acc / `81.25%` MF1 / `60.2%` `S`-Rec** (`val_joint`); strictly causal `E2 MLP (sklearn)` seed 123 binary hit **`95.95%` Acc / `91.01%` MF1** (`0.88 ms`); strictly causal `E2 MLP (PyTorch)` seed 2026 3-Class hit **`92.18%` Acc / `77.07%` MF1 / `66.7%` `S`-Rec** (`0.82 ms`).
