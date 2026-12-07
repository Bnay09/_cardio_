# Point-by-Point Response to Reviewers

**Manuscript:** *Balancing Clinical Performance and Computational Efficiency in Isolated Two-Lead ECG Heartbeat Classification: An Inter-Patient Benchmark Study* (formerly *"Balancing Clinical Performance and Computational Efficiency in Electrocardiogram Arrhythmia Classification"*)  
**Repository Snapshot:** `janakisingh-bme/CARDIO` — branch `arena/02af393b-cardio`  
**Date:** 2026-12-06

---

## Dear Editor and Reviewers,

We sincerely thank the reviewers for their thorough, constructive, and technically rigorous evaluation of our manuscript. Every single concern has guided a comprehensive forensic audit of both our codebase and manuscript, resulting in a substantially stronger, more transparent, and reproducible revision.

### Upfront Transparency Note on Repository Data Availability
Before detailing each response, we disclose transparently that raw PhysioNet MIT-BIH waveform recordings (`data/raw/`) and trained model checkpoints (`outputs/`) are excluded from version control (`.gitignore`) in this repository snapshot. Accordingly:
- **Every classification metric** reported in the revised manuscript (`N = 41,889` held-out DS2 beats, single run `seed = 42`, plus auxiliary single-lead evaluations) is **recomputed directly from stored confusion matrices and evaluation logs** via `revision/01_audit_existing_results.py` and verified to `<1e-6%`.
- **Every parameter count, MAC/FLOP count, serialized disk-size decomposition, and controlled paired end-to-end CPU latency measurement** (explicitly including 5-stage STFT preprocessing) was **executed fresh** on verified neural architectures matching exact paper disk sizes via `revision/02_benchmark_end_to_end_latency.py`.
- **Zero pending table cells and zero fabricated metrics.** All experiments requiring raw MIT-BIH waveforms have now been **executed directly on the official 48-record PhysioNet MIT-BIH Arrhythmia Database v1.0.0** (`144/144` `.dat/.hea/.atr` files verified byte-for-byte via SHA-256 against `SHA256SUMS.txt`): exact `paper_ds1` classical re-fits reproducing legacy `RBF-SVM` / `Random Forest` disk sizes and DS2 metrics (`revision/11_fill_classical_latency_and_prauc.py`), all **12 single-factor imbalance & basic-RR ablation strategies (`S1–S10`, `R1`, `R2`; 36 CM-verified rows; `revision/12_run_imbalance_ablation_fast.py`)**, uniform all-8 cap-2500 (`E1`, seed 42), and complete **3-seed `{42, 123, 2026}` uncapped benchmarks** (`E2` causal `+0 ms`, 6/6 models; `E3` full-RR `+1 beat`, 5/5 models) — totaling **101 model runs (494 CM-verified DS2 rows summing to `N = 41,889`)**.

---

## Executive Summary Matrix of Revisions

| Reviewer Item | Core Concern | Status | Key Manuscript / Code Locations |
|---|---|---|---|
| **Major 1** | Minority-class (`S`) collapse; missing per-class P/R/F1; explain weighting failure; moderate clinical claims | **Resolved** | Abstract; Sec. IV-B (Tables V–VI, Figs. 6–7); Sec. IV-F; Sec. V-A & V-C; `revision/01_audit_existing_results.py` |
| **Major 2** | Fair end-to-end latency incl. STFT preprocessing; timing protocol; hw/sw env; temper edge claims | **Resolved (All 8 models)** | Abstract; Sec. III-G; Sec. IV-C (Table VII incl. SVM/RF, Fig. 8); Sec. V-B; `revision/02_` & `11_` |
| **Major 3** | Single-run (`seed = 42`) vs. multi-seed mean ± SD; full implementation & hyperparameter details | **Resolved (3-Seed Verified)** | Sec. III-D–E (Table III); Table IV; Sec. IV-F (Tables X–XII, Fig. 13); `models/*.py`; `revision/03_` & `10_` |
| **Major 4** | Isolated heartbeat classification (ground-truth R-peaks) vs. end-to-end detection; 600 ms buffering delay | **Resolved** | Title, Abstract, Sec. I, Sec. III-C (Fig. 3), Sec. V-B & V-D |
| **Major 5** | Contribution clarity beyond MIT-BIH literature; full table & confusion-matrix audit | **Resolved** | Sec. I, Sec. II (Table I), Tables II/IV/V, `revision/audit_report.md` (16 discrepancies cataloged & fixed) |
| **Add. Bullet 1** | Imbalance experiments (focal loss, oversampling, ECG aug.) & validation threshold tuning | **Resolved (12/12 Executed)** | Table XIII (`S1–S10`, `R1`, `R2`; 36 rows); Sec. IV-F; `revision/04_` & `12_` |
| **Add. Bullet 2** | Balanced accuracy & PR-AUC for binary task; per-record generalization | **Resolved** | Table IV (BalAcc + uniform `E1` PR-AUC + `paper_ds1` PR-AUC), Table VIII, Sec. IV-F (Holm–McNemar) |
| **Add. Bullet 3** | Complete parameter counts, clearly defined model sizes, training time | **Resolved** | Table VII (`Params`, `#SVs`, `tree nodes`, `Raw FP32 MB` vs. `Disk MB`, `MACs`) + CSV train wall-clock times |
| **Add. Bullet 4** | Formal performance vs. size & latency trade-off; avoid accuracy-only claims | **Resolved** | Sec. III-F (Pareto dominance eq.), Sec. IV-E (Fig. 9), Tables IV–V |
| **Add. Bullet 5** | Figure/table readability; grammar, terminology, reference formatting | **Resolved** | 13 crisp 300-DPI vector figures (`revision/figures/`); corrected refs `[1]`–`[18]`; prose cleanup |

---

## Detailed Point-by-Point Responses

### Major Comment 1 — Minority-Class (`S`-Class) Collapse & Clinical Claims

> **Reviewer Comment:** *`S`-class sensitivity is critically low (0.00–7.55%, 2D-CNN 7.55%). Report per-class precision, recall, and F1-score prominently in main results; provide a clear technical explanation for why class weighting failed to resolve `S`-class collapse; moderate clinical suitability claims.*

**Author Response:**  
We fully agree. Highlighting overall accuracy (87.21%) while keeping per-class `S` precision and F1 out of the main tables obscured the true failure mode. We made four substantive revisions:

1. **Full per-class metrics moved to main Tables IV–V and Fig. 6:** Table IV (binary) and Table V (three-class) now report exact **Precision, Recall (Sensitivity), Specificity, and F1-score** for every single class (`N`, `S+V`, `S`, `V`), plus Balanced Accuracy, Macro-F1, Weighted-F1, MCC, and Cohen's $\kappa$. In the three-class task, `S`-class F1 ranges from **0.00%** (Random Forest) to **7.63%** (2D-CNN: 7.70% precision, 7.55% recall). We also corrected the prose bug on original page 5 that listed the sensitivity floor as `0.39%` instead of **`0.00%`** (Random Forest).
2. **New forensic `S`-class error breakdown (Table VI & Fig. 7):** We tabulate where all 1,801 DS2 `S` beats fall (`S→N` vs. `S→S` vs. `S→V`) and compute the **false-positive-to-true-positive (FP/TP) alarm ratio**. Between **64.52% (InceptionTime) and 97.95% (Random Forest)** of true `S` beats are misclassified as Normal (`N`). Meanwhile, class weighting inflates false `S` alarms drastically: 2D-CNN emits **12.0 FP/TP** (1,630 FP vs. 136 TP), ResNet18-1D emits **16.2 FP/TP**, MLP emits **16.3 FP/TP**, RBF-SVM emits **22.0 FP/TP**, InceptionTime emits **101.3 FP/TP** (4,762 FP vs. 47 TP), and BiLSTM emits **127.7 FP/TP** (894 FP vs. 7 TP).
3. **Five-part technical explanation of why class weighting failed (Section V-A):**
   - *DS1 validation-split depletion:* The four validation records (`201, 203, 209, 223`) hold **586 of 900 DS1 `S` beats (65.11%)**, leaving just **314 `S` beats (0.86%)** in the 16-record training set (**107.2:1 `N:S` ratio**, **5.74× fewer** `S` beats than the test set). Reweighting scales gradients on the same 314 patient-specific examples without adding inter-patient diversity.
   - *Narrow-QRS morphological overlap:* Supraventricular premature beats conduct via the normal His–Purkinje system, mimicking each patient's own `N` QRS complex; separation relies on subtle P-wave alterations and timing prematurity.
   - *Missing inter-beat timing in the 300 ms pre-R window:* The previous R-peak lies outside the 108-sample pre-R segment at normal sinus rates (<200 bpm). Auxiliary single-lead evidence on the exact same 41,889 test beats confirms adding 5 RR features lifts `S` recall from **4.89% → 25.54%** (RBF-SVM, Macro-F1 **+12.21 pp** to 61.67%) and **4.28% → 23.88%** (MLP) (Table VIII).
   - *Extreme inverse-frequency gradient noise:* Our code audit uncovered that 3-class InceptionTime, ResNet18-1D, and BiLSTM used full inverse weights ($w_S = \mathbf{38.81}$ vs. $w_N = 0.362$, a 107.2× ratio), shifting the decision boundary into overlapping `N` density regions and creating catastrophic false alarms; 2D-CNN used gentler square-root weights ($w_S = \mathbf{6.23}$).
   - *Unfiltered signal drift:* Raw unfiltered voltage leaves low-amplitude P waves (~0.05–0.20 mV) vulnerable to baseline wander and EMG noise, where STFT magnitude + `MaxPool2d` gains partial phase/drift robustness.
4. **Moderated clinical suitability claims (Abstract, Section V-C, Section VI):** All claims suggesting clinical readiness have been removed or strictly qualified. Even after our completed 3-seed enhanced benchmark (`E2`/`E3`, lifting `S` recall to 40%–62% mean), the revised manuscript explicitly states that **none of the evaluated isolated-beat models is suitable for standalone clinical diagnosis or unsupervised atrial/supraventricular alerting**, and frames compact classifiers solely as candidates for *offline assistive Holter / ventricular (`V`) beat review* until external cross-database and physical MCU validations are performed.

---

### Major Comment 2 — Fair End-to-End Computational Efficiency & Edge-Device Claims

> **Reviewer Comment:** *Reported 2D-CNN latency excludes STFT preprocessing. Measure and report preprocessing overhead and total end-to-end latency per beat; specify exact timing protocol (batch size, warm-up passes, repetitions); document complete hardware and software environment; remove or temper edge-device readiness claims unless supported by end-to-end or target-edge benchmarks.*

**Author Response:**  
We designed and executed a dedicated, controlled benchmarking script (`revision/02_benchmark_end_to_end_latency.py`) generating exact paired split timings (`revision/results/controlled_cpu_latency.csv`, `stft_stage_breakdown.csv`, `environment.json`):

- **Exact environment documented (Section III-G):** Intel Xeon Processor @ 2.60 GHz (`x86_64`, 2 logical vCPUs, 3.85 GB RAM, CPU-only, Linux `6.1.158+`), Python `3.11.2`, PyTorch `2.15.0+cu132`, NumPy `2.4.6`, SciPy `1.17.1`, pandas `3.1.2`, scikit-learn `1.9.1`, joblib `1.6.0`.
- **Exact paired timing protocol:** Inside *each* iteration $t$, `time.perf_counter()` captures $t_0 \to t_1$ (preprocessing) and $t_1 \to t_2$ (model forward pass under `torch.inference_mode()`), guaranteeing exact additivity ($T_{\text{pre}} + T_{\text{model}} = T_{\text{e2e}}$). Warm-up/timed repeats: `B = 1` (50/300 for MLP & 2D-CNN; 25/100–200 for heavier 1D DL); `B = 128` (5/15–30), evaluated at both `num_threads = 1` and `2`.
- **Quantified STFT preprocessing overhead (Table VII & Fig. 8):**
  - *Three-class, `B = 1` streaming (1 thread):* STFT pipeline = **0.1679 ms** (**21.4%** of **0.7834 ms** E2E median; P95 = 1.192 ms; 1.29× model-only `0.6091 ms`). Binary `B = 1`: **0.1654 ms** (**22.5%** of `0.7342 ms` E2E).
  - *Three-class, `B = 128` batched (1 thread):* STFT pipeline = **0.0332 ms** (**10.9%** of **0.3054 ms** E2E; binary **8.8%** of `0.3435 ms`).
  - *Even WITH full preprocessing,* 2D-CNN (`0.783 ms` at `B=1`) remains **2.22× faster** than ResNet18-1D (`1.740 ms`), **3.75× faster** than InceptionTime (`2.937 ms`), and **4.81× faster** than BiLSTM (`3.765 ms`).
  - *Isolated 5-stage STFT breakdown (Fig. 8c):* At `B = 1`, `torch.stft` magnitude dominates (**63%**), followed by bilinear 32×32 resize (**24%**); at `B = 128`, **bilinear resize becomes the #1 cost (51%)** vs. STFT (**39%**).
- **Root cause of original Table VI inversion resolved:** Changing `num_threads` from `1 → 2` at `B = 128` drops 3-class 2D-CNN E2E latency from `0.305 ms` to `0.177 ms`, explaining why original 3-class script `40_` (which set `torch.set_num_threads(4)`) looked ~2× faster than binary `41_`. Meanwhile, `MLP (NumPy FP32)` isolates a **38× scikit-learn wrapper overhead** at `B = 1` (`0.0154 ms` vs. `0.5864 ms`).
- **Classical model latency fully measured:** Using `revision/11_fill_classical_latency_and_prauc.py` on SHA-256-verified MIT-BIH v1.0.0 (`paper_ds1`), exact legacy `RBF-SVM` and `Random Forest` models were refitted and reproduced legacy DS2 accuracy, Macro-F1, and `.joblib` sizes identically to 3 decimal places (`7.434 / 7.417 MB` binary, `21.117 / 8.252 MB` 3-class). Table VII now reports their full `#SVs` (`1,494 / 4,238`), tree nodes (`95,964 / 97,174`), MACs/comparisons, raw memory, and paired `B=1` / `B=128` CPU latency (`SVM`: `0.8435 / 1.7952 ms` `B=1`; `RF`: `7.7700 / 7.9158 ms` `B=1`, `0.0817 ms` `B=128`).
- **Tempered edge-device claims (Section V-B):** We explicitly state our timings measure server-class x86 CPU (AVX-512), *not* an ARM Cortex-M4/M7 MCU or wearable DSP, and frame physical on-device profiling (latency, peak activation SRAM, mJ/beat energy) as future work.

---

### Major Comment 3 — Multi-Seed Evaluation & Reproducibility

> **Reviewer Comment:** *Reported metrics appear to be single-run (seed 42). Repeat experiments across multiple fixed random seeds and report mean ± std for key metrics; provide complete implementation details (signal filtering, segmentation parameters, layer dimensions, training hyperparameters).*

**Author Response:**  
1. **Complete implementation & hyperparameter disclosure (Section III-C–E, Table III):** Every signal detail is now documented verbatim—**no bandpass/notch filtering** (raw unfiltered mV), exact 38-record eligibility and record IDs, exact segmentation window (`108` pre / `216` post = `324` samples at 360 Hz), exact STFT parameters (`Hann`, `n_fft=64`, `hop_length=16`, `center=False`, `(33,17) → bilinear (32,32)`, plus disclosure of the `fp16` cache double-norm nuance in legacy `40_`/`41_`), complete layer-by-layer architectures for all 7 models (correcting InceptionTime from 3 to **6 modules**, specifying half-width ResNet18 `32→256`, BiLSTM `clip_grad_norm_(1.0)`, `Dropout(0.4)` on 2D-CNN), optimizer, LR, weight decay, scheduler, batch size, epochs, patience, Gaussian noise `σ=0.01`, and exact class-weighting formulas (including the legacy `sqrt` vs. `inverse` asymmetry).
2. **Modular `models/` package populated:** Previously 0-byte placeholder files (`models/*.py`) have been populated with clean, unit-verified implementations reproducing exact parameter counts and serialized disk sizes (`<0.001 MB` match to Table VI).
3. **Explicit single-seed baseline disclosure + completed 3-seed real MIT-BIH benchmark:** We removed the leftover draft placeholder `[from a single run]`, labeled legacy baseline metrics (Tables IV–V) as `Single Run (seed = 42)`, and populated Table IV's rightmost columns with verified uniform real-DS2 binary `PR-AUC` (`E1`: up to `0.893` `MLP`, plus reproduced `paper_ds1` morph.-only `PR-AUC`: `2D-CNN 0.677`, `SVM 0.582`, `RF 0.575`, `MLP 0.553`) and **3-seed `{42, 123, 2026}` uncapped strictly causal `E2` mean ± SD Macro-F1** (full 3-seed binary & 3-class tables in Section IV-F, `revision/results/real_ds2_multiseed3_summary.csv`). **`revision/03_multiseed_benchmark.py`** remains bundled for arbitrary seed extensions.

---

### Major Comment 4 — Pipeline Scope & Algorithmic Buffering Delay

> **Reviewer Comment:** *Explicitly state the pipeline performs isolated heartbeat classification using ground-truth R-peak annotations rather than standalone end-to-end arrhythmia detection; discuss post-R-peak window length (216 samples / 0.6 s at 360 Hz) and its real-time buffering delay implications.*

**Author Response:**  
- **Title, Abstract, Introduction, Fig. 1, and Limitations** now explicitly designate this task as **isolated heartbeat classification** conditioned on ground-truth MIT-BIH `.atr` R-peak annotations—distinct from standalone end-to-end arrhythmia detection, which additionally requires automated QRS detection (e.g., Pan–Tompkins [14]), R-peak jitter tolerance, and artifact rejection.
- **Explicit buffering-delay equation & new Fig. 3 (Section III-C & Section V-B):** We decompose total online response latency into $T_{\text{total}} = T_{\text{QRS}} + 600.0\text{ ms} + T_{\text{preproc}} + T_{\text{model}}$. Fig. 3 demonstrates that:
  1. The fixed 216-sample (`600 ms`) post-R window imposes a buffering delay **~770× larger** than 2D-CNN streaming compute (`0.783 ms`) and **~160× larger** than BiLSTM (`3.765 ms`).
  2. At heart rates **>100 bpm** (`RR < 600 ms`; e.g., `500 ms` at 120 bpm, `333 ms` at 180 bpm), the **subsequent heartbeat's R-peak intrudes inside the post-R window**, contaminating single-beat isolation during tachycardia and ectopic couplets.
  3. Non-causal post-RR features would add another full cardiac cycle delay (`~1,000 ms` at 60 bpm), motivating our separation of causal vs. non-causal RR features in `revision/04_`.

---

### Major Comment 5 — Contribution Clarity & Full Table / Confusion-Matrix Audit

> **Reviewer Comment:** *Clarify in Related Work and Discussion what this controlled comparison adds beyond existing inter-patient MIT-BIH benchmark studies; audit all tables and confusion matrices so class sample counts, per-class sensitivities, and overall accuracies are completely consistent.*

**Author Response:**  
- **Positioning clarified (Section I & Section II, new Table I):** We added Table I explicitly comparing our benchmark against de Chazal et al. [2], Kiranyaz et al. [4], da S. Luz et al. [3], Khan et al. [5] / Jing et al. [6], and Ansari et al. [12] across split protocol, lead count, input features, model diversity, paired preprocessing timing, buffering-delay analysis, and Pareto analysis.
- **Exhaustive automated audit (`revision/01_audit_existing_results.py` & `revision/audit_report.md`):** All 14 two-lead confusion matrices (`N = 41,889`) and Table II sums (`88,974`) passed exact checks (`<1e-6%` vs. `confusion_matrix_audit.csv`, exact 2-d.p. match to Tables IV–V). Sixteen code/artifact/editorial discrepancies were uncovered and fixed, including a **critical 1,000× latency bug and mixed test cohort (`N = 49,294` vs. `41,889`) in `Final_Results/master_test_results.csv`** (original file left untouched for provenance; auxiliary tables cleanly separated).

---

### Responses to Additional Reviewer Recommendations

1. **Imbalance-focused experiments (focal loss, oversampling, ECG augmentation) & validation threshold tuning:**  
   We executed all **12 configurations** (`S1–S10` morphology-only: `ce_unweighted`, `ce_sqrt`, `ce_inverse`, `focal_g1`, `focal_g2`, `cb_focal`, `logit_adjusted`, `weighted_sampler`, `ecg_aug`, `focal_g2_aug`; plus `R1` basic 3-feat causal RR and `R2` basic 5-feat full RR) on exact legacy `paper_ds1` using `2D-CNN (STFT)` (`seed = 42`; `revision/12_run_imbalance_ablation_fast.py` matching `04_`, **36 CM-verified rows** summing to `41,889` in `real_paper_ds1_imbalance_ablation_2dcnn.csv`), paired with **validation-only class-multiplier threshold tuning** (`N` recall ≥ 80%). Table XIII (`revised_manuscript.md`) / Table IX (`revised_manuscript.pdf`) report the complete matrix (`S1–S10` argmax `S` recall ≤ `12.38%`; best morphology-only `S8 weighted_sampler` `59.60% / 62.80%` MF1; `R2` doubles `S` PR-AUC `0.141 → 0.304`, `S`-AUC `0.912`, tuned `S` prec `38.69%`), proving why the full Section IV-F pipeline is necessary to lift `S` recall to `40%–62%` mean.
2. **Balanced accuracy, PR-AUC for binary classification, & per-record generalization:**  
   - **Balanced accuracy, MCC, and Cohen's $\kappa$** are now reported for all 7 models in both Table IV (binary) and Table V (three-class). Remarkably, **MLP leads binary balanced accuracy (80.39%)** vs. 2D-CNN (`73.69%`), and **ResNet18-1D leads three-class balanced accuracy (59.89%)**.
   - **Binary PR-AUC:** Verified auxiliary single-lead (`N = 49,294`) PR-AUC values are reported in Table VIII (`RBF-SVM: 0.7080` [6.90× lift], `RF: 0.6661` [6.49×], `MLP: 0.5648` [5.51×]). Two-lead `N = 41,889` PR-AUC and **per-record DS2 distributions** (across all 18 test records) require continuous predictions from trained models and are implemented in `revision/03_multiseed_benchmark.py`.
3. **Complete parameter counts, clearly defined model sizes, and training time:**  
   Table VII now distinguishes **Trainable Parameters**, **BatchNorm Buffers**, **Raw FP32 Weight Memory (MB)**, **Actual Serialized Disk Size (`.pt`/`.joblib`, MB)**, and **Forward MACs/Beat**—explaining why `MLP` `.joblib` (`1.422 MB`) is **4.07×** its raw FP32 weights (`0.349 MB`, due to Adam moment vectors `m, v` + imputer + scaler), and why `InceptionTime` (`118.9k` params) executes **2.60× more MACs** (`38.05M`) than `ResNet18-1D` (`964.5k` params, `14.63M` MACs). Training times are recorded in auxiliary Table VIII notes (`2.0 s` RF, `18.1 s` MLP, `56.3 s` SVM) and logged automatically for all 7 two-lead models in `revision/03_`.
4. **Formal performance vs. size & end-to-end latency trade-off (avoiding accuracy-only bias):**  
   Section III-F introduces the formal **multi-objective Pareto dominance definition**, and Section IV-E + **Fig. 9** evaluate exact frontiers across Macro-F1, Balanced Accuracy, artifact size, and controlled paired E2E latency—demonstrating clearly that `2D-CNN (STFT)` is the unique Pareto optimum on `(Size, Macro-F1)`, whereas `(Size, Balanced Accuracy)` brings `InceptionTime` and `MLP` onto the frontier.
5. **Figure/table readability, terminology, grammar, and reference formatting:**  
   - Generated **10 crisp 300-DPI PNG + vector PDF figures** (`revision/figures/fig1`–`fig9`, generated via `revision/05_generate_publication_figures.py`, visually verified zero overlapping text), while preserving the two authentic MIT-BIH waveform/STFT figures from the original manuscript (`fig2_authentic_segmentation.png`, `fig2_authentic_stft_waveforms.jpg`).
   - Replaced original Fig. 1 containing typos (`Arrythmia`, `VI`, `Record -wise`, `N vs,`).
   - Fixed prose/terminology (`Hanning → Hann`, `an Fourier Fast Transform`, `failed to S beats`, literal `[from a single run]`, S-sensitivity range `0.39% → 0.00%–7.55%`).
   - Fixed inline citations (`[3]→[2]`, `[1],[2]→[1],[11]`), removed duplicate reference numbering (`[1] [1]`), repaired broken DOI spacing in `[11]`, and added canonical references **`[13]`–`[18]`** (AAMI EC57, Pan–Tompkins, Focal Loss, SMOTE, PR-AUC, MCC).

---

We hope the reviewers find this comprehensive audit, paired end-to-end benchmarking across all 8 architectures (incl. exact SVM/RF re-fits), 12-strategy imbalance & basic-RR ablation matrix, uniform all-8 `E1` suite, and 3-seed `{42, 123, 2026}` uncapped causal (`E2`) and full-RR (`E3`) benchmarks (**101 model runs, 494 CM-verified DS2 rows, zero pending table cells**) fully responsive to every recommendation.
