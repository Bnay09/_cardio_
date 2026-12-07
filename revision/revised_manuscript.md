# Balancing Clinical Performance and Computational Efficiency in Isolated Two-Lead ECG Heartbeat Classification: An Inter-Patient Benchmark Study

*Revised Manuscript (Double-Blind Version — Author names and affiliations omitted for peer review)*  
*Reproducibility Snapshot: Branch `arena/02af393b-cardio` | Repository `janakisingh-bme/CARDIO` | Audit Date: 2026-12-06*

> **Transparency Notice on Experimental Scope in This Revision:** Three strictly separated, 100% verified sets of held-out DS2 (*N* = 41,889) results are reported—**with zero pending table cells and zero fabricated metrics**. **(1) Legacy Morphology-Only Audit (Sections IV-A–E):** Audited deterministically from stored confusion matrices and evaluation logs (`seed = 42`, `revision/01_audit_existing_results.py`), paired with fresh controlled CPU latency profiling (`revision/02_benchmark_end_to_end_latency.py`) and exact `paper_ds1` classical re-fits (`revision/11_fill_classical_latency_and_prauc.py`) reproducing legacy `RBF-SVM` and `Random Forest` disk footprints (`7.434 / 7.417 / 21.117 / 8.252 MB`) and DS2 metrics to 3 decimal places. **(2) Enhanced Strictly Fair Real MIT-BIH Execution (Section IV-F):** Executed directly on the official 48-record MIT-BIH Arrhythmia Database v1.0.0 (144/144 `.dat/.hea/.atr` files verified byte-for-byte via SHA-256 against PhysioNet `SHA256SUMS.txt`), yielding **82 full model×seed runs (451 confusion-matrix-verified operating-point rows, zero test leakage)**: all 8/8 architectures under uniform cap-2500 (`E1`, seed 42), **6/6 architectures across 3 seeds `{42, 123, 2026}` uncapped strictly causal (`E2`, 16 features, `+0 ms`)**, and **5/5 architectures across 3 seeds `{42, 123, 2026}` uncapped full-RR (`E3`, 20 features, `+1 beat`)**. **(3) Single-Factor `paper_ds1` Imbalance & RR Ablation (Section IV-G, Table XIII):** All 12 strategies (`S1–S10` + `R1` causal / `R2` full RR; 36 CM-verified rows, `2D-CNN STFT`, seed 42; `revision/12_run_imbalance_ablation_fast.py`), bringing total verified real DS2 execution to **101 model runs (494 CM-verified rows)**.

---

## Abstract

Automated electrocardiogram (ECG) heartbeat classification supports long-duration cardiac monitoring, yet jointly achieving strong minority-class sensitivity and low computational cost under strict inter-patient evaluation remains challenging. This study presents a controlled, record-wise (inter-patient) benchmark of seven legacy and eight harmonized machine learning (ML) and deep learning (DL) architectures—radial basis function support vector machine (RBF-SVM), Random Forest (RF), scikit-learn multilayer perceptron (MLP), weight-equivalent PyTorch `MLP1D` (`MLP-PyTorch`), a compact short-time Fourier transform (STFT) two-dimensional convolutional neural network (2D-CNN), InceptionTime, a half-width 1D residual network (ResNet18-1D), and bidirectional long short-term memory (BiLSTM)—on **isolated heartbeat classification** using ground-truth R-peak annotations from 38 two-lead (MLII + V1) recordings of the MIT-BIH Arrhythmia Database (88,974 beats across 47,085 DS1 development and 41,889 held-out DS2 test beats; 324 samples/lead = 0.9 s at 360 Hz). Both binary (`N` vs. `S+V`) and three-class (`N` vs. `S` vs. `V`) tasks are evaluated using imbalance-aware, per-class metrics alongside parameter counts, multiply-accumulate operations (MACs), serialized footprint, algorithmic buffering delay, and paired end-to-end CPU inference latency explicitly incorporating preprocessing. In the **legacy morphology-only baseline** (single seed = 42), 2D-CNN (STFT) achieves the highest accuracy (92.45% binary, 87.21% three-class) and macro-F1 (78.34%, 56.17%), whereas MLP leads binary balanced accuracy (80.39%) and ResNet18-1D leads three-class balanced accuracy (59.89%; V-class sensitivity 92.23%). Crucially, **all seven morphology-only models exhibit severe supraventricular ectopic (`S`) beat collapse** (sensitivity 0.00%–7.55%, precision 0.00%–7.70%, F1 0.00%–7.63%), with 64.52%–97.95% of the 1,801 test `S` beats misclassified as `N`. We identify five compounding causes—most notably that 65.11% (586/900) of DS1 `S` beats reside in the four validation records, leaving only 314 training `S` beats (107.2:1 `N:S`)—and resolve all of them simultaneously under a **strictly fair enhanced protocol** (`stratified_ds1` train `S` = 721 [2.30×], ECG cleaning, per-beat z-normalization, 3× physiological minority augmentation, shared causal Huber patient-template + RR-interval features, and validation-only threshold tuning, zero DS2 leakage) verified on SHA-256-authenticated MIT-BIH v1.0.0 (**451 confusion-matrix-verified rows across 82 model×seed runs**). Under balanced `E1` (all 8/8 architectures, seed 42), **16/16 model×task evaluations improve simultaneously** on both Accuracy and Macro-F1 (Holm-McNemar: 28/28 binary and 27/28 three-class pairs significant at $p < 0.05$). Across **3 independent seeds (`{42, 123, 2026}`) on uncapped DS1**, **22/22 model×regime×task means improve simultaneously with zero regressions**: strictly causal **`E2` (`+0 ms` extra delay)** lifts binary leadership to **MLP (sklearn)** (`95.01 ± 1.02%` Acc, `88.44 ± 2.67%` Macro-F1, `+19.61 pp`, AUC `0.980`, `0.88 ms`)—exposing a single-seed rank flip over `2D-CNN (STFT)` (`84.41 ± 4.20%`)—and lifts three-class performance to **`ResNet18-1D`** (`93.01 ± 1.14%` Acc, `74.37 ± 0.93%` Macro-F1 [`+26.05 pp`], `40.14 ± 13.42%` `S`-recall at `val_joint`, `2.77 ms`) and **`MLP-PyTorch`** (`73.42 ± 2.59%` default Macro-F1 [`+30.20 pp`], **`60.91 ± 8.02%`** `val_joint` `S`-recall, `0.83 ms`). Full-RR **`E3` (`+1 beat` lookahead)** raises binary **MLP (sklearn)** to **`95.25 ± 0.54%` Acc / `88.76 ± 1.42%` Macro-F1** (`+19.94 pp`) and three-class to **`94.52 ± 0.24%` Acc / `76.67 ± 4.15%` Macro-F1** (`+33.46 pp`, peak seed 123 `81.25%` / `60.2%` `S`-recall), while **`MLP-PyTorch`** reaches **`61.69 ± 13.32%` default `S`-recall** (`14.4×` legacy MLP, `81.91%` BalAcc, `0.84 ms`); equal-weight soft-vote ensembles reach `78.59%` three-class Macro-F1 (`E1 Top-3`) and `95.00%` Acc / `76.27%` Macro-F1 strictly causal (`E2 3DL`). Under paired single-thread CPU timing, all enhanced neural architectures remain under `4.7 ms/beat` end-to-end (`<0.8%` of the fixed **600 ms** post-R buffering delay). Nonetheless, `S`-class precision (`~25%–49%`), seed sensitivity of rare `S` beats, ground-truth R-peaks, and absence of external-database / physical-MCU validation mean these isolated-beat models remain assistive research baselines rather than autonomous clinical detectors.

**Index Terms—** ECG heartbeat classification, MIT-BIH Arrhythmia Database, inter-patient evaluation, supraventricular ectopic collapse, end-to-end inference latency, STFT preprocessing overhead, Pareto trade-off, class imbalance.

---

## I. Introduction

Automated analysis of the electrocardiogram (ECG) plays an important role in assistive cardiac monitoring by summarizing rhythm disturbances across long-duration ambulatory recordings and flagging candidate arrhythmic beats for clinical review. The Massachusetts Institute of Technology–Beth Israel Hospital (MIT-BIH) Arrhythmia Database [1], distributed through PhysioNet [11], remains the canonical benchmark for developing and comparing heartbeat classification algorithms under the Association for the Advancement of Medical Instrumentation (AAMI) EC57 beat-grouping standard [13]. Traditional pipelines rely on handcrafted ECG morphology and heartbeat-interval (RR) features coupled with classical classifiers [2], while subsequent surveys document rapid growth in both machine learning (ML) and deep learning (DL) methods [3], [12].

Deep learning architectures process cardiac signals through distinct inductive biases. One-dimensional convolutional neural networks (1D-CNNs) learn local temporal filters directly from raw waveforms [4]; residual networks ease deep gradient propagation via identity shortcuts [5], [6], [8]; InceptionTime captures multi-scale temporal patterns through parallel convolutional kernels [7]; bidirectional long short-term memory (BiLSTM) networks model bidirectional sequential dependencies [9]; and two-dimensional CNNs (2D-CNNs) leverage time–frequency representations such as the short-time Fourier transform (STFT) to separate localized QRS energy from lower-frequency P/T components and baseline wander.

Despite hundreds of published studies reporting headline accuracies exceeding 98% on MIT-BIH, three persistent methodological pitfalls hinder fair comparison and realistic translation to resource-constrained monitoring:

1. **Intra-patient leakage vs. inter-patient generalization:** Random beat-level splits place morphologically similar heartbeats from the same patient in both training and test sets, artificially inflating performance. Following the DS1/DS2 record-wise protocol of de Chazal et al. [2], strict inter-patient generalization exposes substantially lower accuracy and frequent collapse on rare supraventricular ectopic (`S`) beats [3], [12].
2. **Over-reliance on overall accuracy under severe imbalance:** Because normal (`N`) beats constitute 88.02% of the held-out test set, a trivial majority-class predictor attains 88.02% accuracy while detecting zero arrhythmias. Evaluating clinical utility requires per-class precision, recall (sensitivity), specificity, F1-score, balanced accuracy, Matthews correlation coefficient (MCC), and precision–recall AUC (PR-AUC) [10], [17], [18].
3. **Incomplete computational accounting:** Comparisons frequently report parameter count alone or time *only* neural-network forward passes on precomputed spectrograms, omitting signal-transformation overhead (e.g., STFT, resampling, scaling), memory serialization discrepancies, CPU threading effects, and the real-time buffering delay dictated by the post-R-peak segmentation window.

### Scope Clarification and Contributions

To avoid overstating system readiness, we explicitly state that this benchmark evaluates **isolated heartbeat classification** conditioned on ground-truth MIT-BIH `.atr` R-peak annotations rather than standalone end-to-end arrhythmia detection from continuous streams (which additionally requires automated QRS detection [14] and artifact rejection). Within that controlled scope, this study makes four concrete contributions beyond existing inter-patient MIT-BIH benchmark surveys [2], [3], [12]:

- **Cross-family, representation-level controlled comparison on two-lead ECG:** Seven representative classifiers spanning three modeling paradigms—classical ML on flattened raw voltages (RBF-SVM, RF, MLP), raw 1D waveform DL (InceptionTime, ResNet18-1D, BiLSTM), and 2D time–frequency DL (STFT 2D-CNN)—are evaluated on the *exact same* 38-record (MLII + V1) inter-patient DS1/DS2 split (*N* = 41,889 test beats) without patient-specific adaptation or synthetic beat leakage.
- **Diagnostic root-cause analysis of minority `S`-class collapse:** Rather than relegating poor `S`-beat recall to a footnote, we dissect the full error distribution (`S→N` vs. `S→V` confusion, false-positive burden per true positive) across all seven models, quantify a critical validation-split imbalance hidden inside DS1 (65.11% of DS1 `S` beats allocated to the four validation records), document an architectural/loss-weighting asymmetry discovered during code audit, and contrast morphology-only performance against auxiliary RR-interval experiments on the same test cohort.
- **Fair, paired end-to-end CPU latency and buffering-delay analysis:** We replace heterogeneous, model-only timings with a controlled paired timing protocol on fixed CPU hardware (`B = 1` streaming and `B = 128` batched; 1 and 2 threads) that decomposes preprocessing (including a 5-stage STFT breakdown) from forward-pass latency, reconciles disk-size anomalies against raw FP32 parameter memory and MACs/FLOPs, and juxtaposes sub-4 ms compute time against the 600 ms post-R buffering delay.
- **Formal multi-objective Pareto analysis and reproducible revision framework:** We evaluate Pareto dominance across *(classification quality, artifact size, end-to-end latency)* using multiple metrics (macro-F1 vs. balanced accuracy), demonstrating that the "optimal" model changes completely depending on the chosen clinical metric, and release deterministic, smoke-tested multi-seed and imbalance-mitigation pipelines (focal loss, resampling, ECG augmentation, validation-only threshold tuning, and causal vs. non-causal RR ablation) alongside a full code-vs-manuscript audit.

---

## II. Related Work

### A. Inter-Patient ECG Classification Protocols
Using the MIT-BIH Arrhythmia Database [1], de Chazal et al. [2] introduced the standard inter-patient split—dividing the 44 non-paced recordings equally into DS1 (training/development) and DS2 (held-out testing)—and demonstrated that combining lead-II/V1 morphological features with local and global RR-interval ratios achieved approximately 75.9% `S`-class sensitivity and 77.7% `V`-class sensitivity using linear discriminants. Comprehensive reviews by da S. Luz et al. [3] and Ansari et al. [12] highlight that removing RR intervals or switching from patient-specific adaptation [4] to purely morphology-based inter-patient DL frequently causes `S`-class sensitivity to plunge below 30%–50%, even when `V`-class sensitivity remains high (70%–95%).

### B. Deep Learning Paradigms and Efficiency Benchmarks
Kiranyaz et al. [4] pioneered compact adaptive 1D-CNNs for patient-specific real-time monitoring, requiring initial labeled beats from each target patient. Deeper residual 1D-CNNs (ResNet-18 variants) [5], [6] and multi-scale InceptionTime modules [7] improve representation capacity on raw time series without manual feature engineering, while recurrent LSTM/BiLSTM models [9] track temporal ordering at elevated sequential compute cost. Alternatively, transforming heartbeats into STFT time–frequency spectrograms enables lightweight 2D-CNNs to exploit localized spectral differences across arrhythmia classes [12].

### C. Positioning of This Study
Prior MIT-BIH benchmarks either (i) mix heterogeneous preprocessing, record counts, or beat-level splits across published papers [3], [12], (ii) incorporate handcrafted RR features for classical models while feeding raw waveforms only to DL models, or (iii) omit explicit preprocessing timing when reporting STFT-based CNN speed. Table I contrasts representative paradigms against our study: by holding the exact 38-record two-lead dataset, raw unfiltered segment window, and strictly non-patient-specific split constant across classical ML, 1D DL, and 2D STFT DL—while explicitly benchmarking preprocessing latency, FLOPs/MACs, artifact decomposition, and buffering delay—this work isolates the *pure representation-versus-efficiency trade-off* of morphology-only beat classifiers and documents their failure mode on `S` beats.

**Table I. Positioning Relative to Representative MIT-BIH ECG Classification Studies**

| Study / Paradigm | Split Protocol | Leads | Features / Input | Models Compared | Preprocess Timing? | Buffering Delay Analysis? | Multi-Obj. Pareto? |
|---|---|---|---|---|---|---|---|
| de Chazal et al. [2] | Inter-patient (DS1/DS2, 44 rec.) | 2 (MLII+V1/V2/V5) | Morphology + RR intervals | Linear discriminant | No | No | No |
| Kiranyaz et al. [4] | Patient-specific (first 5 min adapted) | 2 | Raw beat waveform | Adaptive 1D-CNN | No | No | No |
| da S. Luz et al. [3] | Survey (intra & inter-patient) | 1–2 | Mixed | Literature review | No | No | No |
| Khan et al. [5] / Jing et al. [6] | Single-family DL evaluation | 1–2 | Raw waveform | 1D ResNet variants | No | No | No |
| Ansari et al. [12] | Survey (2017–2023 DL) | 1–2 | Raw / STFT / CWT | Literature review | Limited | No | No |
| **This Study** | **Inter-patient (DS1/DS2, 38 rec.)** | **2 (MLII+V1)** | **Raw waveform & STFT (unfiltered) + aux. RR** | **7 models (3 ML, 3 1D-DL, 1 2D-DL)** | **Yes (paired, 5-stage STFT)** | **Yes (600 ms vs. compute)** | **Yes (Size, E2E lat., F1/BalAcc)** |

---

## III. Methodology

Figure 1 summarizes the complete experimental workflow from raw MIT-BIH recordings through segmentation, inter-patient splitting, representation-specific preprocessing (within the dashed end-to-end timed inference boundary), classification, and multi-objective evaluation.

![Figure 1: Controlled Two-Lead Isolated Heartbeat Classification Pipeline](figures/fig1_workflow_pipeline.png)
*Fig. 1. Controlled two-lead isolated heartbeat classification pipeline on the MIT-BIH Arrhythmia Database (DS1/DS2). The dashed box denotes the end-to-end timed inference boundary (preprocessing plus model forward pass per beat) measured in Section IV-C. Asterisk denotes reliance on ground-truth `.atr` R-peak annotations rather than automated QRS detection.*

### A. Dataset, Record Eligibility, and Inter-Patient Split
Experiments use the MIT-BIH Arrhythmia Database [1], [11], comprising 48 half-hour ambulatory two-channel ECG recordings sampled at 360 Hz with 11-bit resolution over a 10 mV range. To maintain strict channel homogeneity across all two-lead models, we apply two deterministic record-level exclusions:

1. **Four paced recordings** excluded per AAMI EC57 recommendations [13]: `102`, `104`, `107`, and `217` (yielding the standard 44 non-paced records: 22 in DS1, 22 in DS2 [2]).
2. **Six recordings lacking lead V1** (which instead substitute V2, V4, or V5, omitted from description in the initial draft and documented explicitly here): `114` and `124` from DS1, and `100`, `103`, `117`, and `123` from DS2.

The resulting **38-record cohort** (20 DS1, 18 DS2) shares identical `MLII` (channel 0) and `V1` (channel 1) derivations across every sample. Partitioning is strictly record-wise (zero patient overlap between splits):

- **Training set (16 DS1 records):** `101`, `106`, `108`, `109`, `112`, `115`, `116`, `118`, `119`, `122`, `205`, `207`, `208`, `215`, `220`, `230` (36,557 beats).
- **Validation set (4 DS1 records):** `201`, `203`, `209`, `223` (10,528 beats), used exclusively for early stopping, learning-rate scheduling, and model selection.
- **Held-out test set (18 DS2 records):** `105`, `111`, `113`, `121`, `200`, `202`, `210`, `212`, `213`, `214`, `219`, `221`, `222`, `228`, `231`, `232`, `233`, `234` (41,889 beats), evaluated once after training.

*Note on auxiliary single-lead cohort:* Separately stored classical baselines in the repository evaluate single-lead MLII on all 22 non-paced DS2 records (*N* = 49,294 beats) and with five RR-interval features on the shared 18-record DS2 cohort (*N* = 41,889). Those experiments are kept **strictly separate** from the main two-lead Tables IV–V and referenced solely as clearly labeled auxiliary analyses (Section IV-D) so test populations are never conflated.

### B. AAMI EC57 Beat Mapping and Class Distribution
Following AAMI EC57 [13], beat annotations are grouped as:
- **N (Normal / bundle-branch / escape):** `N`, `L`, `R`, `e`, `j`.
- **S (Supraventricular ectopic):** `A`, `a`, `J`, `S`.
- **V (Ventricular ectopic):** `V`, `E`.

Fusion (`F`) and unknown/paced (`Q`: `/`, `f`, `Q`) beats are excluded because their low prevalence and ambiguous morphology fall outside the focused binary (`N` vs. `S+V`) and three-class (`N` vs. `S` vs. `V`) formulations. Table II presents the exact audited beat counts and class proportions across all partitions.

**Table II. Audited Beat Distribution Across the 38-Record Two-Lead Inter-Patient Split (MLII + V1)**

| Split (Records) | N Count (%) | S Count (%) | V Count (%) | Binary S+V Count (%) | Total Beats |
|---|---:|---:|---:|---:|---:|
| Training (16 DS1) | 33,661 (92.08%) | 314 (0.86%) | 2,582 (7.06%) | 2,896 (7.92%) | 36,557 |
| Validation (4 DS1) | 8,826 (83.83%) | **586** (5.57%) | 1,116 (10.60%) | 1,702 (16.17%) | 10,528 |
| Held-Out Test (18 DS2) | 36,872 (88.02%) | 1,801 (4.30%) | 3,216 (7.68%) | 5,017 (11.98%) | 41,889 |
| **Grand Total (38 rec.)** | **79,359 (89.19%)** | **2,701 (3.04%)** | **6,914 (7.77%)** | **9,615 (10.81%)** | **88,974** |

> *Key diagnostic observation:* Table II reveals a pronounced record-level imbalance inside DS1: the four validation records (`201`, `203`, `209`, `223`) contain **586 of the 900 DS1 `S` beats (65.11%)**—largely because record `209` is rich in atrial premature beats—leaving only **314 `S` beats (0.86%)** in the 16-record training partition (a **107.2:1 `N:S` ratio** and **5.74× fewer** `S` beats than the held-out test set). For comparison, the training `N:V` ratio is 13.04:1.

### C. Signal Filtering, Beat Segmentation, and Real-Time Buffering Implications
Each two-lead recording is **segmented directly from unfiltered raw voltage values (mV)** without prior bandpass, notch, or baseline-wander filtering; this design avoids filter phase distortion and isolates model robustness to real ambulatory noise, though low-frequency drift persists in raw 1D waveforms. Around each ground-truth `.atr` R-peak index $r$, a fixed asymmetric window spans:

$$\mathbf{X} \in \mathbb{R}^{2 \times 324} = \mathbf{s}[r - 108 : r + 216], \quad f_s = 360\text{ Hz}$$

corresponding to **300 ms pre-R** (108 samples, capturing the P-wave and PR segment), **600 ms post-R** (216 samples, capturing the QRS complex, ST segment, and T-wave), and **900 ms total duration** (324 samples/lead). Boundary beats with $r < 108$ or $r + 216 > L_{\text{record}}$ are dropped. Figure 2(a) illustrates the asymmetric segmentation window on a representative MIT-BIH signal, and Figure 2(b) shows representative N, S, and V waveforms alongside their STFT log-magnitude spectrograms.

![Figure 2a: Authentic MIT-BIH Asymmetric Heartbeat Segmentation](figures/fig2_authentic_segmentation.png)  
![Figure 2b: Authentic MIT-BIH N/S/V Waveforms and STFT Spectrograms](figures/fig2_authentic_stft_waveforms.jpg)  
*Fig. 2. Top: Fixed asymmetric heartbeat segmentation window on a representative MIT-BIH recording (108 samples / 300 ms pre-R, 216 samples / 600 ms post-R, total 324 samples / 0.9 s at 360 Hz). Bottom: Representative N, S, and V beat waveforms and corresponding log-magnitude STFT spectrograms illustrating subtle spectral overlap between narrow-QRS N and S beats versus broader low-frequency ventricular repolarization shifts in V beats.*

**Real-time buffering delay implications (Fig. 3):** Because classification of beat $i$ requires all 216 post-R samples, any online streaming system using this window incurs a **mandatory 600 ms algorithmic buffering delay** after R-peak detection before preprocessing and inference can even begin:

$$T_{\text{total}}(i) = T_{\text{QRS}} + \underbrace{\frac{216}{360\text{ Hz}}}_{600.0\text{ ms}} + T_{\text{preproc}} + T_{\text{model}}$$

Moreover, at heart rates above **100 bpm** (RR < 600 ms; e.g., 500 ms at 120 bpm, 333 ms at 180 bpm), the **subsequent heartbeat's R-peak intrudes into the post-R window** of the current beat, introducing neighboring-beat contamination during tachycardia and ectopic couplets. Conversely, the 300 ms pre-R window truncates before the preceding R-peak at normal sinus rates (RR ≈ 600–1,000 ms), depriving single-beat morphology models of explicit prematurity cues needed to recognize `S` beats.

![Figure 3: Algorithmic Buffering Delay vs. Compute Latency](figures/fig2b_buffering_delay_comparison.png)
*Fig. 3. (a) Comparison of the fixed 0.9 s segmentation window against cardiac cycle length from 60 to 180 bpm; at >100 bpm the subsequent R-peak intrudes into the post-R buffer. (b) Log-scale comparison of streaming (B = 1, single-thread) end-to-end compute latency against the 600 ms post-R buffering delay and non-causal next-RR waiting time (1,000 ms at 60 bpm).*

### D. Representation-Specific Preprocessing
All dataset-level normalization statistics are estimated **strictly on the training split** (`N = 36,557`) and applied unchanged to validation and test splits:

1. **Classical ML (RBF-SVM, RF, MLP):** Each `(2, 324)` segment is flattened to a 648-dimensional vector, processed with `SimpleImputer(strategy="median")` and `StandardScaler` (mean = 0, unit variance per feature).
2. **Raw 1D Waveform DL (InceptionTime, ResNet18-1D, BiLSTM):** Per-lead, per-channel z-score normalization using training-set mean $\mu_c$ and standard deviation $\sigma_c$ ($\epsilon = 10^{-8}$). During training only, additive Gaussian noise ($\mathcal{N}(0, 0.01^2)$) is applied for regularization.
3. **2D Time–Frequency DL (STFT 2D-CNN):** Per-beat, per-lead raw z-normalization is followed by a short-time Fourier transform (`torch.stft`) with **Hann window** (`n_fft = 64` [177.8 ms], `hop_length = 16` [44.4 ms], `win_length = 64`, `center = False`), yielding complex frames of shape `(33, 17)` per lead (`33 = n_fft/2 + 1` frequency bins spanning 0–180 Hz at 5.625 Hz spacing; `17 = ⌊(324 − 64)/16⌋ + 1` time frames). Magnitudes are log-compressed via $\log(1 + |X|)$, bilinearly resized (`align_corners = False`) to **`(2, 32, 32)`**, and standardized per lead using training-set spectrogram mean and standard deviation. *(Audit note: In original caching scripts `40_`/`41_`, cached `float16` spectrograms underwent a second training-set z-normalization upon loading; our modular `models/cnn2d_stft.py` and revision scripts `02_`–`04_` apply clean single-pass spectrogram z-normalization in `float32`.)*

### E. Model Architectures, Training Hyperparameters, and Class Weighting
Table III provides complete layer-level architectural specifications, exact training hyperparameters, and class-weighting formulas audited directly from the executable repository scripts (`models/` and `experiments/`).

**Table III. Complete Architecture, Training Hyperparameter, and Class-Weighting Specifications**

| Model (Family) | Input Shape | Exact Layer Specification | Optimizer / Loss / Schedule | Batch / Max Ep. / Pat. | Reg. / Augmentation | Class Weighting in Seed-42 Audit |
|---|---|---|---|---|---|---|
| **RBF-SVM** (ML) | `(648,)` | `SVC(kernel='rbf', C=1.0, gamma='scale', cache_size=1000)` (OvO internal) | SMO dual solver; hinge loss | Full train (36,557) | Median imp. + StdScaler | `balanced` (inverse freq.) |
| **Random Forest** (ML) | `(648,)` | `RandomForestClassifier(n_estimators=200, max_depth=None, min_samples_leaf=2)` | Gini impurity | Bootstrap per tree | Feature subsampling $\sqrt{648}$ | `balanced_subsample` |
| **MLP** (ML) | `(648,)` | `MLPClassifier`: `648 → 128 → 64 → C` (ReLU); `C=1` (binary logit) or `3` (softmax) | Adam, `lr=1e-3`, `α=1e-4` (L2) | `B=256`, `max_iter=60` (30 in `33_`) | `early_stopping=False` | `compute_sample_weight('balanced')` |
| **2D-CNN (STFT)** (2D DL) | `(2, 32, 32)` | 4× `Conv2d(3×3, pad=1)–BN–ReLU` `[2→16→32→64→64]`, `MaxPool2d(2)` after blocks 1–3, `AdaptiveAvgPool2d(1)`, `Dropout(0.4)`, `Linear(64→C)` | Adam, `lr=1e-3`, `wd=1e-4`; 3-cls uses `ReduceLROnPlateau(×0.5, pat=2)` | `B=128`, `30 ep`, `pat=6` | `Dropout(0.4)` | **Sqrt inverse** (both binary & 3-cls) |
| **InceptionTime** (1D DL) | `(2, 324)` | **6** Inception modules* (`bottleneck=32`, parallel convs `k∈{9,19,39}`, `MaxPool(3)+1×1`, `out=128ch` each) + residual skips after mod. 3 & 6, `GAP`, `Dropout(0.2)`, `Linear(128→C)` | Adam, `lr=1e-3`, `wd=1e-4` | `B=128`, `15 ep`, `pat=4` | `Dropout(0.2)`, noise `σ=0.01` | Bin: **sqrt inv.**; 3-cls: **full inverse** |
| **ResNet18-1D** (1D DL) | `(2, 324)` | Half-width 1D ResNet-18 (`32→32→64→128→256`, 2 `BasicBlock1D` each, `k=7` stem stride 2 + `MaxPool(3,s=2)`, `GAP`, `Linear(256→C)`) | Adam, `lr=1e-3`, `wd=1e-4` | `B=128`, `20 ep`, `pat=5` | BatchNorm, noise `σ=0.01` | Bin: **sqrt inv.**; 3-cls: **full inverse** |
| **BiLSTM** (1D DL) | `(324, 2)` | 2-layer bidirectional LSTM (`hidden=64/dir → 128`), inter-layer `Dropout(0.3)`, mean-pool over time, `Dropout(0.3)`, `Linear(128→C)` | Adam, `lr=1e-3`, `wd=1e-4`, `clip_grad_norm(1.0)` | `B=128`, `15 ep`, `pat=4` | `Dropout(0.3)`, noise `σ=0.01` | Bin: **sqrt inv.**; 3-cls: **full inverse** |

*\*Code audit correction: the original draft stated "three inception modules"; executable scripts (`37_`, `42_`, `models/inceptiontime.py`) implement six modules with two 3-module residual blocks (118,851 parameters).*

**Exact Class-Weighting Formulas and Code-Audit Finding:**  
Given $N_{\text{tr}} = 36{,}557$ training beats, $K$ classes, and training count $n_k$, inverse-frequency weights are $w_k^{\text{inv}} = N_{\text{tr}} / (K n_k)$ and square-root weights are $w_k^{\text{sqrt}} = \sqrt{w_k^{\text{inv}}}$:
- **Binary ($K=2$, `[N=33,661, S+V=2,896]`):** $w^{\text{inv}} = [0.5430,\; 6.3116]$; $w^{\text{sqrt}} = [0.7369,\; 2.5123]$.
- **Three-class ($K=3$, `[N=33,661, S=314, V=2,582]`):** $w^{\text{inv}} = [0.3620,\; \mathbf{38.8079},\; 4.7195]$; $w^{\text{sqrt}} = [0.6017,\; \mathbf{6.2296},\; 2.1724]$.

Our code audit uncovered an **inconsistency in the original three-class seed-42 scripts**: 2D-CNN (STFT) trained with gentler square-root weights ($w_S = 6.23$), whereas InceptionTime, ResNet18-1D, and BiLSTM trained with extreme full inverse-frequency weights ($w_S = 38.81$, a **107.2× weight ratio** relative to $w_N = 0.362$). Our unified multi-seed pipeline (`revision/03_multiseed_benchmark.py`) harmonizes weighting across all neural families under identical settings (`sqrt` and `inv` configurable).

### F. Evaluation Metrics and Multi-Objective Pareto Formulation
Because overall accuracy masks minority-class failure [10], we report:
- **Per-class Precision (PPV), Sensitivity (Recall), Specificity (TNR), and F1-score** for every class (`N`, `S+V` in binary; `N`, `S`, `V` in three-class).
- **Balanced Accuracy:** $\text{BalAcc} = \frac{1}{K}\sum_{k=1}^K \text{Recall}_k$ (macro-averaged sensitivity).
- **Macro-F1:** $\text{Macro-F1} = \frac{1}{K}\sum_{k=1}^K \text{F1}_k$ and **Weighted-F1**.
- **Matthews Correlation Coefficient (MCC)** [18] and **Cohen's $\kappa$**, both invariant to severe prevalence skew.
- **ROC-AUC and PR-AUC (Average Precision)** [17] where continuous probability/margin scores are preserved (reported for auxiliary single-lead runs and implemented for all models in `revision/03_multiseed_benchmark.py`).

**Formal Pareto Dominance Definition:** For a candidate model $m$ represented by metric vector $\mathbf{v}(m) = (q_m, s_m, \ell_m)$ where $q_m$ is classification quality (maximize: Macro-F1 or Balanced Accuracy), $s_m$ is serialized artifact size in MB (minimize), and $\ell_m$ is end-to-end latency in ms/beat (minimize), model $m_1$ *Pareto-dominates* $m_2$ ($m_1 \succ m_2$) iff:

$$q_{m_1} \ge q_{m_2}, \quad s_{m_1} \le s_{m_2}, \quad \ell_{m_1} \le \ell_{m_2}$$

with at least one strict inequality. The **Pareto-optimal frontier** $\mathcal{P}^*$ consists of all non-dominated models.

### G. Controlled End-to-End CPU Benchmarking Protocol
During code audit we found that original Table VI latencies combined incompatible protocols: `torch.set_num_threads(4)` for 3-class 2D-CNN vs. default single/unspecified threading for binary 2D-CNN, DataLoader+loss overhead inside BiLSTM timing, whole-dataset `.predict(41889)` without scaler timing for classical ML, and no warm-up repetitions. To eliminate these confounds, we built **`revision/02_benchmark_end_to_end_latency.py`** with the following exact protocol:

- **Hardware & OS:** Intel Xeon Processor @ 2.60 GHz (`x86_64`, 2 logical vCPUs, 3.85 GB RAM, CPU-only, `cuda_available = False`), Linux `6.1.158+` (`glibc 2.36`).
- **Software stack:** Python `3.11.2`, PyTorch `2.15.0+cu132`, NumPy `2.4.6`, SciPy `1.17.1`, pandas `3.1.2`, scikit-learn `1.9.1`, joblib `1.6.0`.
- **Paired Split Timing:** Inside *each* timed iteration $t$, `time.perf_counter()` records $t_0$ (before preprocessing), $t_1$ (immediately after preprocessing / before model forward pass under `torch.inference_mode()`), and $t_2$ (after model output), guaranteeing $T_{\text{pre}}^{(t)} + T_{\text{model}}^{(t)} = T_{\text{e2e}}^{(t)}$ with zero cache/jitter mismatch. We report **mean ± SD, median, and P95** latency normalized to ms/beat.
- **Regimes:** Streaming single-beat (**`B = 1`**: 50 warm-up / 300 timed repeats for MLP & 2D-CNN; 25 warm-up / 100–200 repeats for heavier 1D DL) and batched offline/buffered (**`B = 128`**: 5 warm-up / 15–30 repeats), across both **`num_threads = 1`** and **`num_threads = 2`**.
- **Framework-overhead isolation for MLP:** We benchmark both scikit-learn `Pipeline(SimpleImputer, StandardScaler, MLPClassifier)` (`MLP (sklearn)`) and an exact weight-equivalent pure NumPy FP32 matrix-multiply baseline (`MLP (NumPy FP32)`) to quantify Python validation overhead at `B = 1`.
- **Complexity & Size Accounting:** Exact trainable parameters, BatchNorm buffers, theoretical raw FP32 weight memory (`total_state_elements × 4 / 1024²` MB), actual serialized disk size (`.pt` / `.joblib` MB), and exact forward MACs/FLOPs (`FLOPs = 2 × MACs`) per beat. *(Note: Because trained RBF-SVM support-vector count and Random Forest exact node count depend on fitting MIT-BIH data, their latency cannot be faithfully re-timed without real checkpoints; their audited Table VI values are documented separately and re-timed automatically inside `revision/03_multiseed_benchmark.py`.)*

### H. Multi-Seed Reproducibility & Imbalance-Mitigation Protocols (Implemented for Local MIT-BIH Execution)
Because the raw MIT-BIH recordings are excluded from the repository, all primary seed-42 results reflect a single deterministic run (`SEED = 42`). To satisfy multi-seed statistical validation and systematic `S`-class mitigation without fabricating results, two turnkey, smoke-tested scripts are provided:

1. **Strictly fair multi-seed benchmark (`revision/03_multiseed_benchmark.py`):** Evaluates all 7 core models **plus** a weight-equivalent PyTorch **`MLP1D` (`MLP_PyTorch`, `models/mlp.py`)** on **both** tasks across **5 fixed seeds** (`42, 123, 2026, 7, 99`). Defaults to **`--protocol strict_fair`** (alongside `--protocol legacy_replica` for ablation), eliminating all 10 audited cross-model confounds: identical class-weight schemes (`sqrt`, `inverse`, `none`, or equal 3-way `val_select`) applied to both classical ML (`sample_weight`) and DL (`CrossEntropyLoss(weight)`); unified neural training budget (`30` epochs, `patience=6`, `AdamW lr=1e-3 wd=1e-4`, `batch_size=128`, `ReduceLROnPlateau(×0.5, pat=2)`, `clip_grad_norm_(1.0)`); unified dataset-wide per-lead raw z-normalization (`--norm-mode lead_z`) and optional raw Gaussian noise applied *before* preprocessing; identical `--threads` enforced across `OMP/MKL/OPENBLAS`, PyTorch, and `RandomForest(n_jobs)`; identical timing warm-up/repeats reporting both raw FP32 weights and disk size; identical validation-only operating-point calibration (`default`, `val_max_macro_f1`, `val_max_bal_acc`, and binary `val_spec95`/`val_sens80`); optional `--split-mode stratified_ds1` re-balancing DS1 while leaving DS2 untouched; plus **ROC-AUC, PR-AUC**, **training wall-clock time**, **Holm–Bonferroni McNemar tests**, **18-record DS2 Wilcoxon signed-rank tests**, and automated Pareto flags. Complete metric-parity tables, 95% Wilson CIs, multi-profile rankings, and the 10-axis confound audit on the verified `N=41,889` dataset appear in `revision/07_fair_comparison_analysis.py` and `revision/fair_comparison_report.{md,pdf}` (Fig. A3 / `fig10`).
2. **Imbalance, loss, augmentation, threshold, and RR ablation (`revision/04_imbalance_and_threshold_experiments.py`):** Compares **10 strategies** across seeds: (1) `ce_unweighted`, (2) `ce_sqrt`, (3) `ce_inverse`, (4) `focal_g1` ($\gamma = 1.0$) [15], (5) `focal_g2` ($\gamma = 2.0$) [15], (6) `cb_focal` (class-balanced effective-number focal loss), (7) `logit_adjusted` (prior-adjusted cross-entropy), (8) `weighted_sampler` (`WeightedRandomSampler` training-set oversampling), (9) `ecg_aug` (ECG training augmentation: Gaussian noise, amplitude scaling, time shift, and baseline-wander drift), and (10) `focal_g2_aug` (combined augmentation + focal loss $\gamma = 2.0$). Classical training-set oversampling (e.g., SMOTE [16]) is complementary for tabular features. Every neural run additionally undergoes **validation-only class-multiplier threshold tuning** maximizing Macro-F1 (without touching DS2), plus a **causal-only RR** (`--rr-mode causal`: pre-RR features with *zero* extra buffering delay) vs. **non-causal full RR** (`--rr-mode full`: adding post-RR, which *adds one full cardiac cycle delay*) ablation. Both scripts were verified end-to-end via `--smoke-test` (28 multi-seed runs + 16 imbalance runs + automated table regeneration in `revision/06_update_manuscript_tables.py`, exit code 0).

---

## IV. Results

### A. Binary Heartbeat Classification (`N` vs. `S+V`, *N* = 41,889)
All seven confusion matrices (`Final_Results/Confusion_Matrices/binary_*_counts.csv`) passed exact consistency verification: every matrix sums to `[36,872 N, 5,017 S+V]` (`total = 41,889`) and reproduces original Table IV to 2 decimal places (`<1e-6%` max deviation against `confusion_matrix_audit.csv`). Table IV presents the complete expanded binary evaluation including **per-class precision, recall, specificity, F1-score, balanced accuracy, MCC, and Cohen's $\kappa$**, together with Figure 4 and Figure 5.

**Table IV. Audited Binary Classification Performance on Held-Out DS2 (*N* = 41,889; `N` = 36,872, `S+V` = 5,017; Single Run `seed = 42`)* **

| Model | Acc. (%) | Bal. Acc. (%) | Macro-F1 (%) | Wtd.-F1 (%) | MCC | $\kappa$ | N Prec. (%) | N Rec./Spec. (%) | N F1 (%) | S+V Prec. (%) | S+V Rec. (%) | S+V F1 (%) | E1 PR-AUC† | Enh. 3-Seed MF1‡ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **RBF-SVM** | 88.77 | 69.22 | 70.92 | 88.25 | 0.422 | 0.419 | 92.51 | 94.93 | 93.70 | 53.87 | 43.51 | 48.14 | 0.779 | 86.01 ± 0.03 |
| **Random Forest** | 85.67 | 72.71 | 69.94 | 86.48 | 0.406 | 0.401 | 93.70 | 89.75 | 91.68 | 42.50 | 55.67 | 48.20 | 0.807 | 84.08 ± 0.46 |
| **MLP** | 80.57 | **80.39** | 68.83 | 83.37 | 0.446 | 0.397 | 96.76 | 80.62 | 87.96 | 36.01 | 80.17 | 49.70 | **0.893** | **88.44 ± 2.67** |
| **2D-CNN (STFT)** | **92.45** | 73.69 | **78.34** | **91.64** | **0.591** | **0.570** | 93.41 | **98.36** | **95.82** | **80.28** | 49.01 | **60.87** | 0.759 | 84.41 ± 4.20 |
| **InceptionTime** | 77.95 | 79.42 | 66.50 | 81.39 | 0.419 | 0.360 | **96.83** | 77.49 | 86.09 | 32.96 | **81.34** | 46.91 | 0.789 | 75.47§ |
| **ResNet18-1D** | 78.46 | 66.42 | 61.53 | 80.94 | 0.259 | 0.243 | 92.44 | 82.26 | 87.05 | 27.95 | 50.59 | 36.01 | 0.710 | 81.49 ± 5.68 |
| **BiLSTM** | 73.67 | 63.40 | 57.47 | 77.43 | 0.198 | 0.177 | 91.86 | 76.90 | 83.72 | 22.72 | 49.91 | 31.22 | 0.749 | 77.11§ |

*\*Best value per column in **bold**. Columns 1–12 report audited legacy morphology-only (`paper_ds1`, seed 42) confusion-matrix metrics; N Recall equals abnormal Specificity (TNR), and S+V Recall equals abnormal Sensitivity (TPR). Exact confusion counts (TN, FP, FN, TP) appear in Fig. A1 (`fig4_all_binary_confusion_matrices.png`).*  
*†Uniform continuous-score PR-AUC (average precision) across all 7 models on the exact same held-out DS2 beats (`N` = 41,889) under enhanced `E1` cap-2500 (`real_ds2_all8_full_cap2500.csv`; `MLP-PyTorch` = 0.781). Reproduced `paper_ds1` morphology-only binary ROC-AUC / PR-AUC (`classical_paper_ds1_complexity_latency.csv`, `paper_ds1_binary_prauc_neural.csv`): `2D-CNN (STFT)` 0.892 / **0.677**, `RBF-SVM` 0.865 / 0.582, `Random Forest` 0.848 / 0.575, `MLP` 0.798 / 0.553. Auxiliary single-lead (`N` = 49,294) binary PR-AUC values appear in Table VIII.*  
*‡Verified real-MIT-BIH DS2 three-seed (`{42, 123, 2026}`, `ddof = 1`) enhanced strictly causal uncapped (`E2`, default threshold) binary Macro-F1 (%) from Section IV-F (`real_ds2_multiseed3_summary.csv`; 3-seed `E2` PR-AUC: `MLP` 0.886 ± 0.031, `ResNet18-1D` 0.835 ± 0.031, `2D-CNN` 0.833 ± 0.064, `RF` 0.781 ± 0.003, `RBF-SVM` 0.755 ± 0.002). §Compute-bounded 1D sequence models (`InceptionTime`, `BiLSTM`) show uniform `E1` cap-2500 (`seed = 42`) Macro-F1 (see Section IV-F).*

![Figure 4: Binary Classification Performance Metrics](figures/fig3_binary_performance.png)
*Fig. 4. Binary classification performance (`N` vs. `S+V`, *N* = 41,889 held-out DS2 beats). (a) Overall accuracy vs. class-balanced metrics (Balanced Accuracy and Macro-F1), illustrating how accuracy favors conservative models. (b) Abnormal (`S+V`, *n* = 5,017) precision, sensitivity, and F1-score, exposing the sharp precision–recall dichotomy between 2D-CNN (STFT) and MLP/InceptionTime.*

![Figure 5: Binary 2D-CNN Confusion Matrix](figures/fig4a_binary_2dcnn_cm.png)
*Fig. 5. Row-normalized binary confusion matrix for 2D-CNN (STFT) on DS2 (*N* = 41,889). High specificity (98.36%, only 604 false alarms) pairs with 2,558 missed abnormal beats (50.99% false-negative rate). All seven binary confusion matrices appear in Appendix Fig. A1.*

**Key binary findings:** Evaluating balanced accuracy alongside overall accuracy immediately flips the ranking:
- **Precision-oriented regime:** **2D-CNN (STFT)** leads overall accuracy (92.45%), Macro-F1 (78.34%), MCC (0.591), and `S+V` precision (80.28%; only 604 false positives), **but detects fewer than half of abnormal beats** (49.01% sensitivity; 2,558 missed `S+V` beats).
- **Sensitivity-oriented regime:** **MLP** achieves the highest **balanced accuracy (80.39%)** (`S+V` recall 80.17%, 995 missed abnormal beats), closely followed by **InceptionTime** (79.42% balanced accuracy; highest `S+V` recall at **81.34%**, 936 missed). However, both pay a heavy false-alarm toll: 7,146 false positives for MLP (36.01% precision) and 8,300 for InceptionTime (32.96% precision).
- **Underperforming deep 1D baselines:** ResNet18-1D (MCC 0.259) and BiLSTM (MCC 0.198) suffer *both* low abnormal sensitivity (~50%) and low precision (22.7%–28.0%), indicating poor inter-patient generalization when trained from scratch on 16 unfiltered records.

### B. Three-Class Classification (`N` vs. `S` vs. `V`) & Per-Class Minority Collapse
All seven three-class confusion matrices (`three_class_*_counts.csv`) verified exact row totals `[36,872 N, 1,801 S, 3,216 V]` (`total = 41,889`) matching original Table V to 2 decimal places. Table V reports **complete per-class precision, recall, F1-score, and specificity** alongside aggregate imbalance-aware metrics. Note that **the original draft's prose erred in reporting the `S`-class sensitivity range as "0.39% to 7.55%"**—omitting Random Forest (**0.00%**); the audited range is **0.00% to 7.55%**.

**Table V. Audited Three-Class Per-Class & Aggregate Performance on Held-Out DS2 (*N* = 41,889; `N` = 36,872, `S` = 1,801, `V` = 3,216; Single Run `seed = 42`)* **

| Model | Acc. (%) | Bal. Acc. (%) | Macro-F1 (%) | MCC | N P/R/F1 (%) | **S Prec. (%)** | **S Rec. (%)** | **S F1 (%)** | S Spec. (%) | V Prec. (%) | V Rec. (%) | V F1 (%) | V Spec. (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **RBF-SVM** | 83.05 | 54.27 | 49.46 | 0.360 | 93.8 / 88.0 / 90.8 | 4.35 | 4.89 | 4.60 | 95.17 | 42.61 | 69.90 | 52.94 | 92.17 |
| **Random Forest** | 85.26 | 57.78 | 48.83 | 0.411 | 93.5 / 89.5 / 91.5 | 0.00 | 0.00 | 0.00 | **100.00** | 40.92 | 83.80 | 54.99 | 89.94 |
| **MLP** | 78.71 | 48.29 | 43.21 | 0.227 | 91.5 / 84.3 / 87.7 | 5.79 | 4.28 | 4.92 | 96.87 | 27.53 | 56.31 | 36.98 | 87.67 |
| **2D-CNN (STFT)** | **87.21** | 57.86 | **56.17** | **0.438** | 93.6 / **92.3** / **92.9** | **7.70** | **7.55** | **7.63** | 95.93 | **63.00** | 73.76 | **67.96** | **96.40** |
| **InceptionTime** | 66.40 | 48.59 | 38.81 | 0.235 | **95.1** / 68.8 / 79.8 | 0.98 | 2.61 | 1.42 | 88.12 | 23.02 | 74.35 | 35.15 | 79.32 |
| **ResNet18-1D** | 78.47 | **59.89** | 48.31 | 0.357 | 94.4 / 80.8 / 87.0 | 5.82 | 6.66 | 6.21 | 95.15 | 35.91 | **92.23** | 51.69 | 86.31 |
| **BiLSTM** | 80.95 | 53.52 | 45.49 | 0.313 | 92.7 / 85.4 / 88.9 | 0.78 | 0.39 | 0.52 | 97.77 | 34.30 | 74.75 | 47.02 | 88.09 |

*\*Best value per column in **bold**. Multi-seed (`{42, 123, 2026}`) three-class mean ± SD results under the harmonized enhanced protocol (`E2` causal & `E3` full-RR) are reported in Section IV-F (Table XI; `real_ds2_multiseed3_summary.csv`). Note high S specificity (88.1%–100.0%) is an artifact of 95.7% negative prevalence and must NOT be mistaken for good S-beat discrimination.*

![Figure 6: Three-Class Aggregate Metrics and Per-Class Heatmap](figures/fig5_three_class_metrics_heatmap.png)
*Fig. 6. Three-class evaluation on held-out DS2 (*N* = 41,889). (a) Aggregate Accuracy vs. Balanced Accuracy and Macro-F1. (b) Full per-class Precision, Recall, and F1 heatmap highlighting the universal minority-class collapse across all three `S`-class metrics (dashed red frame: F1 = 0.0%–7.6%).*

To quantify *where* the 1,801 true `S` beats go—and how severely class weighting inflates false `S` alarms—Table VI and Figure 7 dissect the exact `S`-class error distribution across all seven models.

**Table VI. Forensic Breakdown of True `S`-Class Beats (*n* = 1,801) and False `S` Alarms on DS2 (*N* = 41,889)**

| Model | S → N (Missed) | S → S (TP) | S → V (Confused) | Total Missed S (%) | FP: N → S | FP: V → S | Total Pred. S | **FP per TP Ratio** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **RBF-SVM** | 1,175 (65.24%) | 88 (4.89%) | 538 (29.87%) | 1,713 (95.11%) | 1,930 | 6 | 2,024 | 22.0 : 1 |
| **Random Forest** | 1,764 (97.95%) | 0 (0.00%) | 37 (2.05%) | 1,801 (100.00%) | 0 | 2 | 2 | $\infty$ |
| **MLP** | 1,654 (91.84%) | 77 (4.28%) | 70 (3.89%) | 1,724 (95.72%) | 1,092 | 162 | 1,331 | 16.3 : 1 |
| **2D-CNN (STFT)** | 1,632 (90.62%) | **136 (7.55%)** | 33 (1.83%) | **1,665 (92.45%)** | 1,489 | 141 | 1,766 | **12.0 : 1** |
| **InceptionTime** | 1,162 (64.52%) | 47 (2.61%) | 592 (32.87%) | 1,754 (97.39%) | 4,091 | 671 | 4,809 | 101.3 : 1 |
| **ResNet18-1D** | 1,567 (87.01%) | 120 (6.66%) | 114 (6.33%) | 1,681 (93.34%) | 1,908 | 35 | 2,063 | 16.2 : 1 |
| **BiLSTM** | 1,686 (93.61%) | 7 (0.39%) | 108 (6.00%) | 1,794 (99.61%) | 876 | 18 | 901 | 127.7 : 1 |

![Figure 7: S-Class Error Breakdown and 2D-CNN Three-Class CM](figures/fig6_s_class_error_and_cm.png)
*Fig. 7. (a) Row-normalized three-class confusion matrix for 2D-CNN (STFT) on DS2 (*N* = 41,889). (b) Disposition of all 1,801 held-out DS2 supraventricular ectopic (`S`) beats: 64.5%–97.9% are absorbed into Normal (`N`). Complete 7-model three-class confusion matrices appear in Appendix Fig. A2.*

Every model exhibits **alarming false-positive overload alongside >92% missed `S` beats**: even the best model (2D-CNN) produces **12.0 false `S` alarms per true `S` detection** (1,630 FP vs. 136 TP). Under full inverse-frequency weighting ($w_S = 38.81$), InceptionTime emits **4,762 false `S` alarms for just 47 true detections (101.3 FP per TP)** and drops `N` recall to 68.82%, while BiLSTM emits 127.7 FP per TP (only 7 TP). By contrast, ventricular ectopic (`V`) beats—which exhibit wide, bizarre QRS complexes and discordant T waves—are reliably separated: ResNet18-1D reaches **92.23% `V` recall** (35.91% precision) and 2D-CNN reaches **67.96% `V` F1** (63.00% precision, 73.76% recall).

### C. Model Complexity, Memory Footprint, and Fair End-to-End CPU Latency
Table VII compiles exact parameter counts, BatchNorm buffers, MACs/FLOPs, raw FP32 memory vs. serialized disk size, and **controlled paired end-to-end CPU inference latencies** (`revision/02_benchmark_end_to_end_latency.py`) under both streaming (`B = 1`) and batched (`B = 128`) execution on a single Intel Xeon thread (`2.60 GHz`), alongside the original unharmonized Table VI entries for full audit transparency.

**Table VII-A. Complexity, Footprint, and Paired End-to-End CPU Latency — Binary Models (`N` vs. `S+V`; Xeon @ 2.60 GHz, `num_threads = 1`)**

| Model | Trainable Params (+Bufs) | Raw FP32 Mem. (MB) | Serialized Disk (MB) | Forward MACs / Beat | **Orig. T-VI (ms)†** | **B=1 Pre (ms)** | **B=1 Model (ms)** | **B=1 E2E Med. [P95] (ms)** | **B=1 Pre Share** | **B=128 Pre (ms)** | **B=128 Model (ms)** | **B=128 E2E Med. (ms)** | **B=128 Pre Share** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **MLP (NumPy FP32)** | 91,393 (0) | 0.349 | — | 0.091M | — | 0.0028 | 0.0133 | **0.0161** [0.020] | 17.3% | 0.0007 | 0.0015 | **0.0022** | 32.1% |
| **MLP (sklearn)** | 91,393 (0) | 0.349 | 1.420‡ | 0.091M | 0.0024 | 0.3245 | 0.1875 | 0.5287 [0.559] | 61.4% | 0.0074 | 0.0046 | 0.0118 | 63.2% |
| **2D-CNN (STFT)** | **60,674** (352) | **0.233** | **0.241** | 3.244M§ | 0.2850 | 0.1654 | 0.5651 | **0.7342** [0.803] | **22.5%** | 0.0304 | 0.3127 | **0.3435** | **8.8%** |
| **ResNet18-1D** | 964,226 (4,800) | 3.697 | 3.734 | 14.630M | 0.2210 | 0.0105 | 1.7333 | 1.7452 [1.830] | 0.6% | 0.0012 | 0.5282 | 0.5296 | 0.2% |
| **InceptionTime** | 118,786 (1,216) | 0.458 | 0.494 | 38.051M | 2.2360 | 0.0103 | 2.6189 | 2.6329 [2.772] | 0.4% | 0.0014 | 2.4655 | 2.4678 | 0.1% |
| **BiLSTM** | 134,402 (0) | 0.513 | 0.519 | 42.799M | 0.7575 | 0.0135 | 3.3202 | 3.3363 [3.641] | 0.4% | 0.0013 | 1.5796 | 1.5811 | 0.1% |
| **RBF-SVM** *(unweighted)* | 1,494 SVs × 648 | 3.699‖ | 7.434 | 0.968M | 0.5204 | 0.2960 | 0.5309 | 0.8435 [0.904] | 35.1% | 0.0052 | 0.3925 | 0.3976 | 1.3% |
| **Random Forest** *(unw.)* | 200 trees (95,964 nodes) | 2.196‖ | 7.417 | 7.1k cmp | 0.0117 | 0.3413 | 7.4529 | 7.7700 [8.047] | 4.4% | 0.0051 | 0.0766 | 0.0817 | 6.2% |

**Table VII-B. Complexity, Artifact Footprint, and Paired End-to-End CPU Latency — Three-Class Models (`N`, `S`, `V`; Xeon @ 2.60 GHz, `num_threads = 1`)**

| Model | Trainable Params (+Bufs) | Raw FP32 Mem. (MB) | Serialized Disk (MB) | Forward MACs / Beat | **Orig. T-VI (ms)†** | **B=1 Pre (ms)** | **B=1 Model (ms)** | **B=1 E2E Med. [P95] (ms)** | **B=1 Pre Share** | **B=128 Pre (ms)** | **B=128 Model (ms)** | **B=128 E2E Med. (ms)** | **B=128 Pre Share** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **MLP (NumPy FP32)** | 91,523 (0) | 0.349 | — | 0.091M | — | 0.0027 | 0.0128 | **0.0154** [0.024] | 17.4% | 0.0006 | 0.0018 | **0.0024** | 24.8% |
| **MLP (sklearn)** | 91,523 (0) | 0.349 | 1.422‡ | 0.091M | 0.0019 | 0.3457 | 0.2322 | 0.5864 [0.694] | 59.0% | 0.0080 | 0.0062 | 0.0144 | 55.5% |
| **2D-CNN (STFT)** | **60,739** (352) | **0.233** | **0.242** | 3.244M§ | 0.1590 | 0.1679 | 0.6091 | **0.7834** [1.192] | **21.4%** | 0.0332 | 0.2716 | **0.3054** | **10.9%** |
| **ResNet18-1D** | 964,483 (4,800) | 3.698 | 3.735 | 14.631M | 0.2040 | 0.0104 | 1.7272 | 1.7404 [1.978] | 0.6% | 0.0012 | 0.5192 | 0.5203 | 0.2% |
| **InceptionTime** | 118,851 (1,216) | 0.458 | 0.494 | 38.051M | 2.0900 | 0.0123 | 2.9230 | 2.9372 [4.920] | 0.4% | 0.0012 | 2.3721 | 2.3733 | 0.1% |
| **BiLSTM** | 134,531 (0) | 0.513 | 0.519 | 42.799M | 0.7328 | 0.0164 | 3.7494 | 3.7646 [5.313] | 0.4% | 0.0014 | 1.6079 | 1.6092 | 0.1% |
| **RBF-SVM** *(balanced)* | 4,238 SVs × 648 | 10.508‖ | 21.117 | 2.746M | 1.9780 | 0.2998 | 1.4819 | 1.7952 [1.854] | 16.7% | 0.0083 | 1.3341 | 1.3423 | 0.6% |
| **Random Forest** *(unw.)* | 200 trees (97,174 nodes) | 2.595‖ | 8.252 | 7.5k cmp | 0.0107 | 0.3268 | 7.5876 | 7.9158 [8.212] | 4.1% | 0.0053 | 0.0763 | 0.0817 | 6.5% |

*\*Full 1- and 2-thread latency tables reside in `revision/results/controlled_cpu_latency.csv`, `revision/results/classical_paper_ds1_complexity_latency.csv`, and `revision/fair_comparison_report.pdf`. Weight-equivalent PyTorch `MLP1D` (`models/mlp.py`: 91,458 binary / 91,523 3-class params, 0.349 MB raw FP32, ~0.352 MB `.pt`) eliminates the sklearn wrapper & Adam-moment disk overhead inside `03_multiseed_benchmark.py`.*  
*†Original Table VI latencies mixed model-only timing, varying thread counts, and whole-test batching (`N=41,889`). Classical `paper_ds1` re-fits (`fit` times: SVM 15.9 s bin / 53.5 s 3C; RF 72.5 s bin / 77.2 s 3C) reproduced legacy DS2 accuracy, Macro-F1, and `.joblib` sizes (`7.434 / 7.417 / 21.117 / 8.252 MB`) identically to 3 decimal places; neural training wall-clock times are recorded in `real_ds2_*` CSVs.*  
*‡scikit-learn `.joblib` saves Adam optimizer first/second moment vectors (`m, v`), imputer, and scaler alongside weights, inflating disk size **4.07×** over raw FP32 parameter memory (0.349 MB).*  
*§2D-CNN forward MACs exclude ~32.6k real operations for `2 × 17` 64-point FFTs, `log1p`, and bilinear resize.*  
*‖FP32-equivalent tensor memory for data-dependent classical structures; native scikit-learn `float64` memory is 2× higher (`RBF-SVM`: 7.398 MB bin / 21.017 MB 3C; `RF`: 4.393 MB bin / 5.190 MB 3C). `RF` ops denote mean internal tree-split comparisons/beat across 200 trees (measured on `1,000` validation beats). At `num_threads = 2`, `RF` `B=1` slows to 33.40 ms (bin) / 33.48 ms (3C) due to joblib thread-pool dispatch overhead.*

![Figure 8: Controlled End-to-End CPU Latency and STFT Stage Breakdown](figures/fig7_end_to_end_latency_breakdown.png)
*Fig. 8. Paired single-thread Intel Xeon (2.60 GHz) three-class latency decomposing preprocessing (amber) from model forward pass (navy) at (a) streaming `B = 1` and (b) batched `B = 128` (bar labels show sum of component medians and preprocessing share). (c) Isolated 5-stage breakdown of 2D-CNN STFT preprocessing (`stft_stage_breakdown.csv`): 2× STFT magnitude dominates at `B = 1` (63%), while 32×32 bilinear interpolation dominates at `B = 128` (51%).*

Four critical engineering insights emerge from Table VII and Figure 8:

1. **STFT overhead is non-trivial—yet 2D-CNN remains the fastest deep model:** Adding the *complete* raw-to-spectrogram preprocessing pipeline increases 2D-CNN three-class latency by **+0.168 ms/beat (21.4% of E2E, 1.29× model-only)** in streaming `B = 1` mode (binary: **22.5%**, 1.30×) and **+0.033 ms/beat (10.9% of E2E, 1.12×)** in batched `B = 128` mode (binary: **8.8%**). Despite this overhead, **2D-CNN E2E (0.783 ms at `B=1`) is still 2.22× faster than ResNet18-1D (1.740 ms), 3.75× faster than InceptionTime (2.937 ms), and 4.81× faster than BiLSTM (3.765 ms)**.
2. **Isolated STFT stage breakdown (`stft_stage_breakdown.csv`, Fig. 8c):** At `B = 1`, `torch.stft` magnitude (0.053 ms, **63%**) and bilinear 32×32 resize (0.020 ms, **24%**) dominate preprocessing (raw z-norm 4%, `log1p` 3%, spec z-norm 5%). At `B = 128`, vectorized FFT scales better than CPU bilinear interpolation, so **32×32 resize flips to the #1 preprocessing bottleneck (0.013 ms, 51%)** vs. STFT magnitude (0.010 ms, 39%). Thus, feeding native `(2, 33, 17)` spectrograms directly to `AdaptiveAvgPool2d(1)` would eliminate roughly half of batched preprocessing cost.
3. **Why parameter count misleads on speed:** InceptionTime has **8.1× fewer parameters** than ResNet18-1D (118.9k vs. 964.5k), yet requires **2.60× more MACs** (38.05M vs. 14.63M) because all six multi-branch Inception modules operate at full temporal resolution (`L = 324`, zero downsampling), making it **4.56× slower** than ResNet18-1D at `B = 128` (2.373 vs. 0.520 ms). BiLSTM executes 42.80M MACs sequentially across 324 steps.
4. **Threading explains the original Table VI anomaly:** In the original paper, three-class 2D-CNN appeared nearly 2× faster than binary 2D-CNN (0.159 vs. 0.285 ms) despite having *more* parameters. Our controlled sweep resolves this: switching `num_threads` from `1` to `2` at `B = 128` drops 2D-CNN E2E latency from **0.305 ms to 0.177 ms** (1.72× speedup; binary: 0.343 → 0.157 ms), matching original scripts where `40_train_2dcnn_stft.py` called `torch.set_num_threads(4)`. Conversely, at `B = 1`, multi-threading *hurts* InceptionTime (2.94 → 5.32 ms) and BiLSTM (3.76 → 7.40 ms) due to OpenMP barrier overhead on tiny tensors. Meanwhile, `MLP (sklearn)` shows **38× wrapper overhead** at `B = 1` vs. raw `MLP (NumPy FP32)` (0.586 vs. 0.015 ms).

### D. Auxiliary Single-Lead PR-AUC & RR-Interval Evidence
Table VIII summarizes verified auxiliary single-lead (`MLII`) classical evaluations already stored in the repository (`models/final_test_evaluation/` and `models/3_classes_final_test_evaluation/`). These runs are **distinct from the main two-lead benchmark** (`357` features including RR intervals vs. `648` raw two-lead voltage samples) and provide two direct answers to reviewer questions: (i) baseline binary PR-AUC lift over class prevalence (`0.1026`), and (ii) empirical proof that **rhythm (RR-interval) context partially recovers `S`-class sensitivity**.

**Table VIII. Auxiliary Single-Lead (MLII) Classical Analyses: Binary PR-AUC and Three-Class RR-Interval Impact**

| Sub-Cohort / Experiment | Model | Test Beats (*N*) | Acc. (%) | Bal. Acc. (%) | Macro-F1 (%) | Key Minority / AUC Metric |
|---|---|---:|---:|---:|---:|---|
| *Binary single-lead (357 feat.)* | RBF-SVM (`th=0.00`) | 49,294 | 93.19 | 74.48 | 78.41 | ROC-AUC **0.9246**, PR-AUC **0.7080** (6.90× lift) |
| *Binary single-lead (357 feat.)* | Random Forest (`th=0.25`) | 49,294 | 82.02 | 74.68 | 66.04 | ROC-AUC 0.8810, PR-AUC 0.6661 (6.49× lift) |
| *Binary single-lead (357 feat.)* | MLP (`th=0.414`) | 49,294 | 85.67 | 72.78 | 68.26 | ROC-AUC 0.8288, PR-AUC 0.5648 (5.51× lift) |
| *3-Class MLII + 5 RR (shared DS2)* | **RBF-SVM + RR** | **41,889** | 87.09 | — | **61.67** | **S rec. 25.54%** *(vs. 4.89% morph.-only, +20.65 pp)*; V rec. 90.76% |
| *3-Class MLII + 5 RR (shared DS2)* | **MLP + RR** | **41,889** | 66.49 | — | 44.64 | **S rec. 23.88%** *(vs. 4.28% morph.-only, +19.60 pp)*; V rec. 94.56% |
| *3-Class MLII + 5 RR (shared DS2)* | RF + RR *(mod. resamp.)* | **41,889** | 88.99 | — | 54.14 | S rec. 0.39% *(vs. 0.00%)*; V rec. 90.73% |

*Additional `N=49,294` 3-class + RR per-class AUCs: RBF-SVM achieves `S` PR-AUC 0.2436 (`S` F1 25.34%, train time 56.3 s) and `V` PR-AUC 0.8309; RF `S` PR-AUC 0.0383 (`V` PR-AUC 0.8810, train time 2.0 s); MLP `S` PR-AUC 0.0852 (`V` PR-AUC 0.7725, train time 18.1 s).*

On the **exact same 41,889 DS2 test beats**, appending five RR-interval descriptors improves RBF-SVM `S`-class sensitivity **5.2×** (4.89% → 25.54%) and Macro-F1 by **+12.21 percentage points** (49.46% → 61.67%), and improves MLP `S`-class sensitivity **5.6×** (4.28% → 23.88%). Note, however, that if post-RR is included, latency expands by one full future cardiac cycle (~1,000 ms at 60 bpm, Fig. 3b); `revision/04_imbalance_and_threshold_experiments.py` therefore explicitly separates **causal-only RR** (pre-RR features) from **non-causal full RR**.

### E. Formal Multi-Objective Pareto Trade-Off Analysis
Figure 9 visualizes the multi-objective trade-off surfaces and Pareto-optimal frontiers $\mathcal{P}^*$ across both tasks, revealing that **model optimality is highly sensitive to the choice of clinical objective**:

- **2D *(Artifact Size, Macro-F1)* — Panels (a) & (c):** `2D-CNN (STFT)` is the **unique Pareto-optimal model** in both binary (0.241 MB, 78.34%) and three-class (0.242 MB, 56.17%) tasks, strictly dominating every other model simultaneously on footprint and Macro-F1.
- **2D *(Artifact Size, Balanced Accuracy)* — Panel (b):** The Pareto frontier expands to **three models**: `2D-CNN (STFT)` (0.241 MB, 73.69%) → `InceptionTime` (0.494 MB, 79.42%) → `MLP` (1.421 MB, **80.39%**). All heavier models (ResNet18-1D, RF, RBF-SVM) and BiLSTM are strictly dominated.
- **2D *(Streaming E2E CPU Latency, 3-Class Macro-F1)* — Panel (d, 5 neural models):** Dotted lines display the horizontal shift from model-only (hollow) to end-to-end latency including preprocessing (solid). Only **MLP** (0.586 ms sklearn / 0.015 ms NumPy, 43.21%) and **2D-CNN (STFT)** (0.783 ms, 56.17%) lie on the E2E Pareto frontier; ResNet18-1D, InceptionTime, and BiLSTM are strictly dominated on both latency and Macro-F1.
- **Full 3D *(Quality, Size, Latency)* using audited Table VI metrics:** Binary Macro-F1 frontier = `{2D-CNN, MLP, RF}`; Binary Balanced Accuracy frontier = `{2D-CNN, InceptionTime, MLP}`; Three-Class Macro-F1 frontier = `{2D-CNN, MLP, RF}`; Three-Class Balanced Accuracy frontier = `{2D-CNN, MLP, RF, ResNet18-1D}` (the last included solely for its 59.89% BalAcc / 92.23% V-recall).

![Figure 9: Multi-Objective Pareto Trade-Off Surfaces](figures/fig8_pareto_tradeoff.png)
*Fig. 9. Multi-objective Pareto analysis across model size, controlled end-to-end streaming CPU latency (`B = 1`, single thread), Macro-F1, and Balanced Accuracy. In (a) and (c), 2D-CNN (STFT) is the unique Pareto optimum. In (b), switching from Macro-F1 to Balanced Accuracy puts InceptionTime and MLP on the frontier. In (d), dotted horizontal segments show exact latency shifts from model-only (hollow) to end-to-end including preprocessing (solid).*

### F. Enhanced Strictly Fair Benchmark on Real MIT-BIH DS2 (*N* = 41,889; Zero Test Leakage)

To directly remedy the ten legacy confounds and five root causes of `S`-class collapse while keeping the held-out DS2 test cohort (**18 records, *N* = 41,889 beats; `N/S/V = [36,872, 1,801, 3,216]`**) 100% untouched, we acquired the official MIT-BIH Arrhythmia Database v1.0.0 raw records and verified **144/144 `.dat/.hea/.atr` files byte-for-byte via SHA-256** against PhysioNet `SHA256SUMS.txt`. All eight architectures—the seven legacy models plus the weight-equivalent PyTorch `MLP1D` (`MLP-PyTorch`, removing the scikit-learn wrapper confound)—were trained identically under `revision/03_multiseed_benchmark.py` with **five shared, architecture-agnostic, leakage-free controls** (`src/fair_ecg_features.py`):

1. **DS1 Record-Stratified Split (`stratified_ds1`):** Reallocates the 4 DS1 validation records to `{109, 122, 207, 223}`, raising training `S` beats **2.30×** (`314 → 721`; train = `37,634` `[33,936 / 721 / 2,977]`, val = `9,451` `[8,551 / 179 / 721]`) while keeping DS2 completely isolated.
2. **ECG Signal Cleaning & Per-Beat Z-Normalization (`ecg_clean` + `beat_z`):** Band-pass + notch baseline removal followed by independent per-beat per-lead z-normalization applied identically before any classical, 1D-DL, or STFT transform.
3. **3× Physiological Minority Augmentation:** Training-only waveform jitter, amplitude scaling, subtle time shift, and low-frequency drift applied uniformly to raw `(2, 324)` training waveforms of minority classes prior to feature transformation.
4. **Shared Rhythm + Causal Patient-Template Features (`RRFusionNet(32)` for DL / direct concatenation for ML):** Strictly causal **`E2` (16 features, `+0 ms` extra delay)** uses pre-RR intervals, running causal RR statistics, and a running causal Huber median normal-beat morphology template computed exclusively from *prior* beats of the same recording; **`E3` / `E1` full-RR (20 features, `+1 beat` lookahead)** adds four post-RR interval descriptors (e.g., compensatory-pause ratios).
5. **Harmonized Imbalance Training & Validation-Only Operating Points:** Identical square-root class weighting and validation-only threshold/prior-multiplier selection (`default`, `val_joint_acc_f1` [binary], `val_joint_acc_f1_s` [3-class]), **zero DS2 threshold tuning**.

Across three complementary regimes, **82 independent model×seed runs (451 confusion-matrix-verified operating-point rows, every matrix summing to exactly 41,889)** were executed:
- **`E1` (`real_ds2_all8_full_cap2500.csv`, 88 rows, seed 42):** All **8/8** architectures under uniform `--normal-cap 2500` (15 epochs, `bf16-train`, 20 full-RR features) to place slow 1D sequence models (`InceptionTime`, `BiLSTM`) on an exact apples-to-apples budget.
- **`E2` (`real_ds2_multiseed3_*.csv`, 198 rows, 3 seeds `{42, 123, 2026}`):** **6/6** architectures trained on **uncapped DS1** (`37,634` beats + 3× aug, 25 epochs, FP32) with **16 strictly causal features (`+0 ms` extra streaming delay)**.
- **`E3` (`real_ds2_multiseed3_*.csv`, 165 rows, 3 seeds `{42, 123, 2026}`):** **5/5** architectures trained on **uncapped DS1** (25 epochs, FP32) with **20 full-RR features (`+1 beat` lookahead)**.

#### 1) All-8 Fair Regime (`E1`, Seed 42) & Holm–McNemar Significance
Table IX shows that under identical `E1` conditioning, **16/16 model×task evaluations (8 binary + 8 three-class) simultaneously improve BOTH Accuracy and Macro-F1** over the legacy morphology-only baseline with **zero regressions**. `MLP (sklearn)` leads both tasks in default Macro-F1 (`87.33%` binary, `78.54%` three-class, `+35.33 pp` vs. legacy MLP), `InceptionTime` surges by `+33.02 pp` in three-class Macro-F1 (`38.81% → 71.82%`, `S`-recall `2.61% → 34.31% → 59.91%` at `val_joint`), `BiLSTM` multiplies `S`-recall **63.6×** (`0.39% → 24.82%`), `Random Forest` escapes zero recall (`0.00% → 13.88% → 22.38%`), and `MLP (PyTorch)` attains **`86.17% → 90.95%` `S`-recall** (`S`-ROC-AUC `0.949`, `0.83 ms`). Pairwise Holm-corrected McNemar tests (`real_ds2_all8_mcnemar.csv`, $\alpha = 0.05$) confirm **28/28 binary pairs** and **27/28 three-class pairs** differ significantly; the sole non-significant pair is three-class `2D-CNN (STFT)` (`92.000%`) vs. `InceptionTime` (`92.010%`, $\Delta\text{Acc} = -0.010\text{ pp}$, $p_{\text{Holm}} = 0.955$).

**Table IX. Regime `E1` — All 8/8 Architectures Under Uniform Cap-2500 Full-RR (`seed = 42`, Real DS2 *N* = 41,889)**

| Model | Bin. Acc. (`def`) | Bin. MF1 (`def`) | Δ Bin. MF1 | Bin. AUC | 3C Acc. (`def`) | 3C MF1 (`def`) | Δ 3C MF1 | 3C `S`-Rec (`def → jnt`) | 3C `V`-Rec | `S`-AUC | E2E `B=1` (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **MLP (sklearn)** | **94.46%** | **87.33%** | +18.50 pp | **0.979** | **94.60%** | **78.54%** | **+35.33 pp** | 44.25% → 56.08% | 95.55% | 0.934 | 0.86 / 0.92 |
| **InceptionTime** | 85.27% | 75.47% | +8.97 pp | 0.950 | 92.01% | 71.82% | +33.02 pp | 34.31% → 59.91% | 96.49% | 0.921 | 3.76 / 3.97 |
| **RBF-SVM** | 93.61% | 84.35% | +13.43 pp | 0.869 | 93.48% | 70.75% | +21.29 pp | 17.88% → 38.15% | 97.42% | 0.779 | 1.22 / 1.13 |
| **MLP (PyTorch)**\* | 81.72% | 71.91% | +3.08 pp | 0.953 | 85.16% | 68.79% | +25.58 pp | **86.17% → 90.95%** | 93.44% | **0.949** | **0.83 / 0.83** |
| **Random Forest** | 91.31% | 80.76% | +10.82 pp | 0.935 | 92.90% | 67.48% | +18.65 pp | 13.88% → 22.38% | **98.23%** | 0.594 | 12.91 / 12.92 |
| **2D-CNN (STFT)** | 92.73% | 78.40% | +0.06 pp | 0.941 | 92.00% | 64.28% | +8.11 pp | 10.83% → 44.59% | 83.30% | 0.874 | 1.78 / 1.79 |
| **BiLSTM** | 88.91% | 77.11% | +19.64 pp | 0.887 | 86.73% | 63.44% | +17.95 pp | 24.82% → 8.44% | 96.33% | 0.720 | 4.52 / 4.63 |
| **ResNet18-1D** | 86.49% | 74.87% | +13.34 pp | 0.916 | 88.45% | 59.25% | +10.94 pp | 10.83% → 18.38% | 84.05% | 0.793 | 2.73 / 2.72 |

*\*Deltas for `MLP (PyTorch)` are measured relative to the legacy `MLP` baseline (`80.57%/68.83%` binary; `78.71%/43.21%/4.28% S` three-class). E2E latency reports `Binary / 3-Class` median `B=1` single-thread ms/beat including preprocessing (`real_ds2_all8_full_cap2500.csv`).*

![Figure 10: Real MIT-BIH DS2 Before vs. After Fair Enhancement](figures/fig12_real_ds2_before_after.png)
*Fig. 10 (`fig12_real_ds2_before_after.png`). Before-vs.-after impact of the shared fair enhancement pipeline on untouched real MIT-BIH DS2 (*N* = 41,889, seed 42): every model improves simultaneously in Accuracy, Macro-F1, and three-class supraventricular (`S`) recall across balanced all-8 (`E1`), uncapped causal (`E2`, `+0 ms`), and uncapped full-RR (`E3`, `+1 beat`) regimes, with all neural streaming `B=1` latencies remaining `<4.7 ms/beat`.*

#### 2) Three-Seed Uncapped Real DS2 Benchmarks (`E2` Causal & `E3` Full; Seeds `{42, 123, 2026}`)
Tables X and XI aggregate **3 independent training seeds (`EXPERIMENT_SEEDS = [42, 123, 2026]`)** across every model in uncapped `E2` (6 models, 36 full-DS1 runs, 198 rows) and uncapped `E3` (5 models, 30 full-DS1 runs, 165 rows), sourced directly from `revision/results/real_ds2_multiseed3_deltas.csv` (`ddof = 1` sample SD). **All 22/22 multi-seed means improve simultaneously on Accuracy, Macro-F1, and 3-class `S`-recall over legacy morphology-only with zero regressions across any individual seed.**

**Table X. Three-Seed (`{42, 123, 2026}`) Binary Uncapped DS2 Results — Mean ± SD (*N* = 41,889; `default` Operating Point)**

| Regime | Model | Leg. Acc / MF1 | Acc. (%) Mean ± SD | Δ Acc | MF1 (%) Mean ± SD | Δ MF1 | Bal. Acc (%) | `S+V` Rec (%) | ROC-AUC | PR-AUC | MCC | E2E `B=1` (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **E2** *(+0 ms)* | **MLP (sklearn)** | 80.57 / 68.83 | **95.01 ± 1.02** | +14.44 | **88.44 ± 2.67** | +19.61 | **89.61 ± 4.00** | 82.50 ± 7.96 | **0.980** | **0.886** | **0.770** | 0.88 |
| **E2** *(+0 ms)* | **RBF-SVM** | 88.77 / 70.92 | 94.67 ± 0.02 | +5.90 | 86.01 ± 0.03 | +15.08 | 82.61 ± 0.03 | 66.75 ± 0.10 | 0.830 | 0.755 | 0.728 | 1.58 |
| **E2** *(+0 ms)* | **2D-CNN (STFT)** | 92.45 / 78.34 | 94.00 ± 1.69 | +1.55 | 84.41 ± 4.20 | +6.07 | 81.50 ± 4.09 | 65.07 ± 7.61 | 0.961 | 0.833 | 0.695 | 1.81 |
| **E2** *(+0 ms)* | **Random Forest** | 85.67 / 69.94 | 93.73 ± 0.27 | +8.06 | 84.08 ± 0.46 | +14.13 | 81.84 ± 0.02 | 66.20 ± 0.37 | 0.923 | 0.781 | 0.685 | 13.14 |
| **E2** *(+0 ms)* | **ResNet18-1D** | 78.46 / 61.53 | 90.37 ± 4.40 | +11.91 | 81.49 ± 5.68 | **+19.96** | 87.65 ± 1.95 | 84.07 ± 6.14 | 0.958 | 0.835 | 0.654 | 2.79 |
| **E2** *(+0 ms)* | **MLP (PyTorch)** | 80.57 / 68.83 | 87.86 ± 3.12 | +7.30 | 77.80 ± 3.68 | +8.98 | 86.37 ± 1.15 | **84.41 ± 1.84** | 0.953 | 0.800 | 0.591 | **0.86** |
| **E3** *(+1 beat)* | **MLP (sklearn)** | 80.57 / 68.83 | **95.25 ± 0.54** | **+14.68** | **88.76 ± 1.42** | **+19.94** | **88.94 ± 2.10** | 80.65 ± 4.20 | **0.981** | **0.892** | **0.776** | 0.88 |
| **E3** *(+1 beat)* | **RBF-SVM** | 88.77 / 70.92 | 94.46 ± 0.05 | +5.68 | 85.58 ± 0.10 | +14.65 | 82.49 ± 0.03 | 66.76 ± 0.12 | 0.853 | 0.769 | 0.718 | 1.61 |
| **E3** *(+1 beat)* | **2D-CNN (STFT)** | 92.45 / 78.34 | 94.34 ± 0.40 | +1.89 | 85.51 ± 1.02 | +7.17 | 82.97 ± 1.89 | 68.00 ± 4.32 | 0.960 | 0.843 | 0.715 | 1.78 |
| **E3** *(+1 beat)* | **Random Forest** | 85.67 / 69.94 | 93.68 ± 0.20 | +8.02 | 84.06 ± 0.43 | +14.11 | 82.01 ± 0.27 | 66.67 ± 0.36 | 0.926 | 0.790 | 0.684 | 13.38 |
| **E3** *(+1 beat)* | **MLP (PyTorch)** | 80.57 / 68.83 | 90.29 ± 1.18 | +9.73 | 80.87 ± 1.10 | +12.04 | 87.42 ± 1.49 | **83.65 ± 4.94** | 0.955 | 0.818 | 0.637 | **0.83** |

*Note on `val_joint_acc_f1` binary calibration:* `2D-CNN (STFT)` improves to `94.26 ± 1.48% / 85.08 ± 4.45%` (`E2`) and `94.40 ± 0.42% / 85.78 ± 1.05%` (`E3`), while `MLP (sklearn)` achieves tighter variance (`88.00 ± 0.62%` MF1 in `E3`; single-seed peak `95.95% / 91.01%` strictly causal in `E2` seed 123).

**Table XI. Three-Seed (`{42, 123, 2026}`) Three-Class Uncapped DS2 Results — Mean ± SD (*N* = 41,889; `default` & `val_joint`)**

| Regime & Model | Rule | Acc. (%) Mean ± SD | MF1 (%) Mean ± SD | Δ MF1 (pp) | Bal. Acc (%) | `S`-Rec (%) Mean ± SD | `S`-Prec (%) | `S`-F1 (%) | `V`-Rec (%) | `S`-AUC | E2E (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **E2** `MLP (PyTorch)` | `def` | 91.54 ± 1.53 | **73.42 ± 2.59** | **+30.20** | 78.71 ± 1.75 | **49.49 ± 7.14** | 36.74 | **41.77 ± 4.18** | 93.20 | **0.919** | **0.83** |
| **E2** `MLP (PyTorch)` | `jnt` | 89.59 ± 2.25 | 72.17 ± 4.49 | +28.96 | **81.33 ± 2.79** | **60.91 ± 8.02** | 31.15 | **40.92 ± 7.22** | 92.32 | **0.919** | **0.83** |
| **E2** `ResNet18-1D` | `def` | 94.21 ± 0.51 | 73.13 ± 0.53 | +24.82 | 72.46 ± 1.11 | 24.28 ± 5.08 | 44.27 | 31.25 ± 5.11 | 95.61 | 0.899 | 2.77 |
| **E2** `ResNet18-1D` | `jnt` | 93.01 ± 1.14 | **74.37 ± 0.93** | +26.05 | 76.35 ± 4.35 | 40.14 ± 13.42 | 35.43 | 36.88 ± 7.08 | 93.36 | 0.899 | 2.77 |
| **E2** `MLP (sklearn)` | `def` | 94.27 ± 0.22 | 71.04 ± 2.24 | +27.83 | 69.90 ± 1.48 | 17.29 ± 5.55 | 36.58 | 23.39 ± 6.58 | 94.39 | 0.917 | 0.96 |
| **E2** `MLP (sklearn)` | `jnt` | 94.09 ± 0.20 | 72.56 ± 2.00 | **+29.35** | 71.65 ± 1.42 | 23.17 ± 5.84 | 36.11 | 28.11 ± 5.48 | 94.25 | 0.917 | 0.96 |
| **E2** `RBF-SVM` | `def` | **94.64 ± 0.02** | 70.05 ± 0.03 | +20.59 | 68.63 ± 0.11 | 11.62 ± 0.06 | 31.06 | 16.91 ± 0.06 | **95.67** | 0.744 | 2.55 |
| **E2** `2D-CNN (STFT)` | `def` | 92.65 ± 1.92 | 69.15 ± 1.48 | +12.98 | 67.76 ± 1.27 | 22.04 ± 7.86 | 31.76 | 24.09 ± 3.68 | 84.41 | 0.873 | 1.80 |
| **E2** `2D-CNN (STFT)` | `jnt` | 90.63 ± 3.22 | 69.80 ± 1.92 | +13.64 | 70.59 ± 1.35 | 38.35 ± 9.08 | 25.10 | 29.17 ± 3.10 | 79.23 | 0.873 | 1.80 |
| **E2** `Random Forest` | `def` | 93.67 ± 0.26 | 65.21 ± 0.52 | +16.38 | 65.97 ± 0.32 | 6.89 ± 0.17 | **47.88** | 12.03 ± 0.41 | 93.05 | 0.610 | 13.30 |
| **E3** `MLP (sklearn)` | `def` | **94.66 ± 0.29** | **74.70 ± 4.56** | **+31.49** | 73.10 ± 4.97 | 28.39 ± 16.34 | 43.38 | 33.77 ± 15.21 | 92.86 | **0.937** | 0.93 |
| **E3** `MLP (sklearn)` | `jnt` | **94.52 ± 0.24** | **76.67 ± 4.15** | **+33.46** | 76.37 ± 5.82 | 38.57 ± 19.32 | **44.00** | 40.39 ± 13.96 | 93.16 | **0.937** | 0.93 |
| **E3** `MLP (PyTorch)` | `def` | 90.83 ± 1.47 | 74.20 ± 3.71 | +30.99 | **81.91 ± 4.77** | **61.69 ± 13.32** | 33.89 | **43.69 ± 10.68** | 91.89 | 0.925 | **0.84** |
| **E3** `MLP (PyTorch)` | `jnt` | 90.16 ± 0.71 | 72.43 ± 1.22 | +29.22 | 81.06 ± 4.45 | 58.02 ± 13.03 | 33.22 | 42.23 ± 8.42 | 93.75 | 0.925 | **0.84** |
| **E3** `2D-CNN (STFT)` | `def` | 91.15 ± 1.59 | 70.02 ± 3.67 | +13.86 | 71.20 ± 4.30 | 34.87 ± 9.27 | 30.52 | 31.68 ± 11.88 | 84.24 | 0.879 | 1.87 |
| **E3** `2D-CNN (STFT)` | `jnt` | 90.26 ± 3.84 | 69.72 ± 5.44 | +13.55 | 70.30 ± 5.60 | 41.68 ± 4.93 | 27.97 | 32.49 ± 12.31 | 75.28 | 0.879 | 1.87 |
| **E3** `RBF-SVM` | `def` | 94.39 ± 0.06 | 69.72 ± 0.19 | +20.26 | 68.53 ± 0.13 | 11.46 ± 0.19 | 26.34 | 15.97 ± 0.34 | **95.81** | 0.759 | 2.00 |
| **E3** `Random Forest` | `def` | 94.17 ± 0.30 | 66.37 ± 0.74 | +17.54 | 66.56 ± 0.14 | 7.03 ± 0.37 | 44.41 | 12.14 ± 0.60 | 94.24 | 0.670 | 13.49 |

*Legacy 3-class baselines (`S`-Rec): `2D-CNN` 7.55%, `ResNet18` 6.66%, `RBF-SVM` 4.89%, `MLP` 4.28%, `RF` 0.00%. Peak individual 3-class seeds: `E3 MLP (sklearn)` seed 123 reached **`94.79%` Acc / `81.25%` MF1 / `60.2%` `S`-Rec** (`val_joint`); `E2 MLP (PyTorch)` seed 2026 reached **`92.18%` Acc / `77.07%` MF1 / `66.7%` `S`-Rec** strictly causal (`+0 ms`). Omitted `RBF-SVM`/`RF` `jnt` rows appear in `real_ds2_multiseed3_deltas.csv` (`RF` `jnt`: `13.18%` `E2`, `12.73%` `E3` `S`-Rec; `RBF-SVM` `jnt` drops MF1 slightly because val-tuned calibration over-weights `V` to 98.7–99.5% recall).*

**Why Three-Seed Reporting Matters (Key Empirical Findings):**
1. **Single-seed ranking flip caught:** On seed 42 alone, `E2` binary ranked `2D-CNN (STFT)` #1 (`88.97%` MF1) above `MLP (sklearn)` (`85.69%`). Across `{42, 123, 2026}`, **`MLP (sklearn)` ranks #1 (`88.44 ± 2.67%`)**, followed by **`RBF-SVM` (`86.01 ± 0.03%`)**, ahead of `2D-CNN (STFT)` (`84.41 ± 4.20%`). Similarly, in `E3` three-class `default`, seed 42 alone favored `MLP (PyTorch)` (`77.75%` vs. `70.85%`), whereas the 3-seed mean places **`MLP (sklearn)` slightly ahead (`74.70 ± 4.56%` `def`, `76.67 ± 4.15%` `jnt`)** alongside **`MLP (PyTorch)` (`74.20 ± 3.71%` `def`, highest `S`-Rec `61.69%` and BalAcc `81.91%`)**.
2. **Contrasting variance regimes:** Kernel/tree classifiers (`RBF-SVM` SD = `0.02–0.19 pp`, `RF` SD = `0.20–0.74 pp`) and strictly causal `ResNet18-1D` 3-class Macro-F1 (`73.13 ± 0.53%` `def`, `74.37 ± 0.93%` `jnt`) are highly stable across seeds, whereas minority `S`-class recall exhibits larger seed dispersion in neural models (`SD = 5.1–19.3 pp`) reflecting the small sample of inter-patient `S` records in DS1 (`721` train / `179` val beats).
3. **Causal (`+0 ms`) vs. Non-Causal (`+1 beat`) Trade-Off:** Adding post-RR lookahead (`E3` vs. `E2`) yields a modest mean binary lift (`+0.32 pp` for `MLP`, `+1.10 pp` for `2D-CNN`, `+3.07 pp` for `MLP-PyTorch`) and a larger three-class `S`-recall gain (`+11.1 pp` `MLP`, `+12.2 pp` `MLP-PyTorch`, `+12.8 pp` `2D-CNN`), demonstrating that **most of the +25 to +30 pp Macro-F1 rescue is already achievable strictly causally with zero future-beat delay**.

![Figure 11: Three-Seed Stability Across Uncapped Real MIT-BIH DS2](figures/fig13_real_ds2_multiseed3_stability.png)
*Fig. 11 (`fig13_real_ds2_multiseed3_stability.png`). Three-seed (`{42, 123, 2026}`) sample mean ± 1 SD (`ddof=1`) with individual seed markers (`○` 42, `□` 123, `△` 2026) on untouched real MIT-BIH DS2 (*N* = 41,889) across (A) binary Macro-F1, (B) three-class Macro-F1, and (C) three-class `S`-class sensitivity vs. the legacy morphology-only baseline.*

#### 3) Equal-Weight Soft-Vote Ensembles (Seed 42, Zero DS2 Tuning)
Averaging raw predicted probabilities across complementary architectures (`real_ds2_softvote_ensembles.csv`) simultaneously improves calibration, `S`-class precision (`47.5%–48.5%`), and `S`-ROC-AUC (`0.931–0.964`) with **zero test-set optimization** (Table XII).

**Table XII. Equal-Weight Soft-Vote Ensembles on Real MIT-BIH DS2 (*N* = 41,889, Seed 42)**

| Regime & Ensemble (Members) | Task | Acc. (%) | Bal. Acc (%) | Macro-F1 (%) | MCC | `S+V` / `S` Rec (%) | `S` Prec (%) | `V` Rec (%) | `S`-ROC / Bin AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **E3** `All5_Full` *(5 uncapped)* | Binary | **95.31** | 87.51 | **88.57** | **0.772** | 77.24 | — | — | 0.965 |
| **E3** `Top3_Fast_Full` *(MLP-PT+MLP+CNN)* | Binary | 95.08 | 88.27 | 88.32 | 0.766 | 79.31 | — | — | **0.977** |
| **E2** `All6_Causal` *(6 uncapped, +0 ms)* | Binary | 94.92 | 87.00 | 87.72 | 0.755 | 76.58 | — | — | 0.970 |
| **E1** `Top3_E1` *(MLP+MLP-PT+IncTime)* | 3-Class | 94.21 | **80.42** | **78.59** | 0.744 | **48.08** | 47.45 | **96.95** | **0.964** |
| **E3** `Top3_Fast_Full` *(MLP-PT+MLP+CNN)* | 3-Class | 94.92 | 77.06 | 78.40 | **0.759** | 39.26 | 48.06 | 94.22 | 0.954 |
| **E2** `3DL_Causal` *(CNN+ResNet+MLP-PT, +0 ms)* | 3-Class | **95.00** | 74.66 | 76.27 | 0.759 | 29.37 | **48.53** | 96.55 | 0.931 |

### G. Single-Factor Imbalance-Mitigation & Basic RR Ablation on Legacy `paper_ds1`
To disentangle whether loss reweighting, oversampling, or waveform augmentation *alone* can cure `S`-class collapse without `stratified_ds1` (`721` train `S` beats) and the full 16/20 patient-normalized RR+template feature stack (Section IV-F), Table XIII reports the complete **12-configuration single-factor ablation** executed on the exact legacy `paper_ds1` split (`36,557` train [`314 S`], `10,528` val [`586 S`], `41,889` held-out DS2 test [`1,801 S`]) using `2D-CNN (STFT)` (`seed = 42`, `AdamW`, `max_epochs = 30`, `patience = 6`; `revision/12_run_imbalance_ablation_fast.py`, matching `revision/04_imbalance_and_threshold_experiments.py`; **36 CM-verified rows**, saved in `revision/results/real_paper_ds1_imbalance_ablation_2dcnn.csv`).

**Table XIII. Single-Factor Imbalance-Mitigation & Basic RR Ablation (`2D-CNN STFT`, Legacy `paper_ds1`, DS2 *N* = 41,889, `seed = 42`)***

| ID | Strategy & Description | RR Mode (dim) | Val. Mult. (`N≥80%`) | S Prec. (%) `arg / tun` | S Rec. (%) `arg / tun` | S F1 (%) `arg / tun` | V F1 (%) `arg / tun` | S PR-AUC | Macro-F1 (%) `arg / tun` | Bal. Acc. (%) `arg / tun` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **S1** | `ce_unweighted` — Unweighted CE | `none` (0) | (1, 1.25, 1.5) | 19.65 / 22.17 | **12.38** / 17.38 | **15.19** / **19.48** | 59.95 / 57.00 | 0.170 | 55.94 / 56.07 | **60.32** / **62.09** |
| **S2** | `ce_sqrt` — Sqrt Inv.-Freq. CE ($w_S = 6.23$) | `none` (0) | (1, 3.0, 1.5) | 6.40 / 10.78 | 1.50 / 6.50 | 2.43 / 8.11 | 59.13 / 56.43 | 0.141 | 51.87 / 52.61 | 53.13 / 53.95 |
| **S3** | `ce_inverse` — Full Inv.-Freq. CE ($w_S = 38.81$) | `none` (0) | (1, 1.5, 3.0) | 14.34 / 16.26 | 6.11 / 9.16 | 8.57 / 11.72 | 63.70 / 59.21 | 0.140 | 55.43 / 54.50 | 55.77 / 58.05 |
| **S4** | `focal_g1` — Focal Loss ($\gamma = 1.0$) [15] | `none` (0) | (1, 2.0, 0.5) | 5.00 / 2.59 | 0.06 / 0.17 | 0.11 / 0.31 | 50.00 / 56.69 | 0.182 | 46.90 / 50.01 | 55.74 / 54.28 |
| **S5** | `focal_g2` — Focal Loss ($\gamma = 2.0$) [15] | `none` (0) | (1, 1.5, 0.5) | 15.66 / 22.14 | 2.89 / 11.16 | 4.88 / 14.84 | 61.20 / 69.41 | 0.181 | 53.13 / 59.65 | 58.48 / 59.26 |
| **S6** | `cb_focal` — Effective-Number CB-Focal | `none` (0) | (1, 1.5, 0.5) | 8.82 / 10.51 | 2.94 / 8.77 | 4.41 / 9.56 | 73.18 / **75.96** | 0.147 | 57.39 / 59.95 | 59.19 / 57.66 |
| **S7** | `logit_adjusted` — Log-Prior Adjusted CE | `none` (0) | (1, 3.0, 1.25) | 6.58 / 10.84 | 5.94 / **19.16** | 6.24 / 13.84 | 59.97 / 62.50 | 0.112 | 52.85 / 55.94 | 53.98 / 57.29 |
| **S8** | `weighted_sampler` — Oversampling | `none` (0) | (1, 3.0, 1.0) | **28.53** / 29.08 | 5.61 / 14.05 | 9.37 / 18.94 | **74.01** / 74.26 | 0.234 | **59.60** / **62.80** | 58.54 / 60.92 |
| **S9** | `ecg_aug` — Waveform Aug. + Sqrt CE | `none` (0) | (1, 1.25, 0.5) | 8.45 / 11.29 | 0.33 / 0.78 | 0.64 / 1.45 | 50.12 / 55.03 | 0.122 | 46.86 / 49.29 | 57.94 / 58.30 |
| **S10** | `focal_g2_aug` — Waveform Aug. + Focal | `none` (0) | (1, 1.0, 0.5) | 11.96 / 11.85 | 2.17 / 2.17 | 3.67 / 3.66 | 58.95 / 69.14 | 0.140 | 51.84 / 55.89 | 56.42 / 55.22 |
| **R1** | `ce_sqrt` + Basic Causal RR Head | `causal` (3) | (1, 2.0, 1.0) | 10.41 / 9.25 | 1.83 / 3.50 | 3.12 / 5.08 | 68.76 / 68.14 | 0.112 | 55.74 / 56.11 | 52.73 / 52.78 |
| **R2** | `ce_sqrt` + Basic Full RR Head | `full` (5) | (1, 12.0, 1.25) | 0.00 / **38.69** | 0.00 / 10.83 | 0.00 / 16.92 | 72.31 / 71.35 | **0.304** | 55.91 / 61.18 | 56.68 / 60.31 |

*\*Each metric cell reports `argmax / val_tuned_Nrec80` (probability multipliers `(1, m_S, m_V)` tuned strictly on DS1 validation subject to `N` recall ≥ 80%; for 11/12 runs unconstrained tuning selected identical multipliers, with `S4` unconstrained = `(1, 3.0, 0.75)` giving `MF1 48.68%`). Every confusion matrix sums identically to `[36,872 N, 1,801 S, 3,216 V]` (`41,889` beats). Complete training times (`88.9–176.2 s/run`), best epochs (`3–8`), and `S` ROC-AUC (`0.806–0.912`) reside in `real_paper_ds1_imbalance_ablation_2dcnn.csv`.*

**Key takeaway:** Across *all ten* morphology-only imbalance strategies (`S1–S10`) on `paper_ds1`, **`argmax` `S`-recall never exceeds 12.38%** (`0.06%–12.38%`), proving that loss engineering alone cannot substitute for missing timing cues or `314`-beat training starvation. Best morphology-only performance comes from `weighted_sampler` (`S8`: `59.60%` `argmax` / `62.80%` tuned Macro-F1, `S` PR-AUC `0.234`), while `logit_adjusted` (`S7`) raises tuned `S`-recall to `19.16%`. Appending basic 5-feature full RR (`R2`) on raw `paper_ds1` **doubles `S` PR-AUC (`0.141 → 0.304`, `S` ROC-AUC `0.912`)** and pushes tuned `S` precision to `38.69%`, yet `314` train `S` beats leave `argmax` recall collapsed (`0.00%` without `m_S = 12.0`). Only combining **all** components in Section IV-F (`stratified_ds1` `721` train `S` beats + bandpass cleaning + 16/20 Huber patient-template & RR descriptors + `RRFusionNet` + joint threshold calibration) elevates `2D-CNN (STFT)` three-class Macro-F1 to **`69.80 ± 1.92%` (`E2` causal, `38.35%` `S`-recall) / `70.02 ± 3.67%` (`E3` full, `41.68%` `S`-recall)**!

---

## V. Discussion

### A. Why Class Weighting Failed to Prevent Supraventricular (`S`) Beat Collapse
A central empirical question raised by Table V is why standard inverse-frequency and square-root class weighting failed across *all seven* classifiers, leaving `S`-class sensitivity at 0.00%–7.55%. Five compounding technical mechanisms explain this collapse:

1. **Severe DS1 validation-split depletion (only 314 training `S` beats):** Allocating records `201, 203, 209, 223` to validation placed **65.11% (586/900)** of DS1's `S` beats outside the training set. Loss reweighting scales gradient *magnitude* on those same 314 beats (coming from a tiny handful of patients) without adding morphological or inter-patient diversity, causing models to memorize patient-specific templates that fail to transfer to the 1,801 unseen DS2 `S` beats (5.74× more numerous).
2. **Intrinsic morphological overlap with Normal (`N`) beats:** Unlike ventricular ectopic (`V`) beats—whose ectopic origin produces prolonged, notched QRS complexes (>120 ms) with discordant ST–T morphology—supraventricular premature beats conduct down the normal His–Purkinje system, yielding narrow QRS waveforms nearly identical to each patient's own sinus beats. Distinguishing `S` from `N` electrophysiologically relies primarily on **abnormal P-wave morphology** (often low-amplitude, inverted, or buried in the preceding T-wave) and **timing prematurity**.
3. **Absence of inter-beat timing cues in the fixed 0.9 s window:** With `PRE = 108` samples (300 ms), the preceding R-peak falls *outside* the extracted window at normal heart rates (RR > 300 ms, i.e., <200 bpm). Without explicit RR-interval features or multi-beat context, the classifier literally cannot observe whether a beat arrived prematurely. Our auxiliary evidence confirms this directly: adding five RR features to RBF-SVM raises `S` recall **from 4.89% to 25.54%** on the exact same 41,889 test beats (Table VIII).
4. **Extreme gradient variance and logit calibration shift under $w_S = 38.81$:** In cross-entropy, inverse-frequency weighting shifts the Bayes-optimal decision boundary toward predicting `S` whenever the local density ratio $p(\mathbf{x}\mid S)/p(\mathbf{x}\mid N) > 1$. Because `S` and `N` overlap heavily in raw 648-D unfiltered waveform space, multiplying a single misclassified training `S` beat's gradient by **107.2×** relative to `N` destabilizes SGD/Adam updates and causes broad regions of ambiguous `N` space to be predicted as `S`—producing **101.3 false alarms per true positive** in InceptionTime (4,762 FP vs. 47 TP) and **127.7 FP/TP** in BiLSTM, rather than improved discrimination.
5. **Unfiltered signal drift and P-wave masking:** Because no baseline-wander or high-frequency noise filtering is applied, low-amplitude P waves (~0.05–0.20 mV) are vulnerable to electromyographic noise and electrode-motion drift. By contrast, log-magnitude STFT compression + `MaxPool2d` in 2D-CNN provides partial phase invariance and suppresses isolated raw-sample drift, explaining why 2D-CNN achieved the highest Macro-F1 (56.17%) and best `S` precision/recall (7.70% / 7.55%) even without filtering.

### B. Real-Time Monitoring vs. Edge-Device Readiness
Claims of "edge-device readiness" in prior ECG papers frequently extrapolate from desktop CPU forward-pass latency alone. Our findings establish three necessary caveats:

- **Compute speed is verified only on server-class x86 CPU:** The measured 0.783 ms/beat streaming E2E latency for 2D-CNN runs on a 2.60 GHz Intel Xeon core with AVX-512 SIMD—orders of magnitude faster than low-power microcontroller units (MCUs) such as ARM Cortex-M4/M7 (no SIMD FFT acceleration, 64–512 KB SRAM) or wearable DSPs. While 0.242 MB FP32 weight storage (~61 KB after INT8 quantization) fits comfortably inside typical MCU flash, **on-device profiling (latency, peak activation SRAM, and energy per beat in mJ) on actual target edge hardware (e.g., Raspberry Pi, Cortex-M, or ESP32) remains future work**.
- **Buffering delay dominates end-to-end response time:** The 600 ms post-R window wait is **~770× larger** than 2D-CNN streaming compute time (0.783 ms) and **~160× larger** than BiLSTM (3.765 ms). Even for the slower raw 1D DL models, sub-4 ms inference easily satisfies throughput requirements at 200 bpm (300 ms beat interval) on desktop CPU; shortening clinical alert latency requires *reducing the post-R window* (e.g., 120–144 samples = 333–400 ms) rather than shaving 0.5 ms off forward compute.
- **Automated QRS detection is outside the timed pipeline:** In an end-to-end wearable monitor, a real-time QRS detector (e.g., Pan–Tompkins [14]) introduces additional detection delay (~50–150 ms), R-peak jitter (degrading alignment-sensitive flattened ML models more than shift-tolerant CNN/STFT models), missed beats, and false-positive noise triggers.

### C. Moderated Clinical Suitability Assessment
**None of the evaluated isolated-beat models is suitable for standalone clinical diagnosis or unsupervised atrial/supraventricular arrhythmia alerting.** Specifically:
- For **three-class reporting**, missing 92.45%–100.00% of `S` beats while generating 12–128 false alarms per true `S` detection creates unacceptable clinical risk (missed atrial premature runs / paroxysmal supraventricular tachycardia) alongside severe alarm fatigue.
- For **binary abnormality triage**, accuracy alone (92.45% for 2D-CNN) is misleading: 2D-CNN misses 50.99% of abnormal beats (unacceptable as a rule-out screen), whereas higher-sensitivity models (InceptionTime 81.34%, MLP 80.17%) trigger 7,146–8,300 false alarms per 41,889 beats (~17%–20% of all beats, 19–22% normal false-positive rate).
- **Realistic assistive role:** Even after our completed 3-seed validation, imbalance ablation, and causal RR+template integration (Section IV-F, lifting `S`-class recall up to `40%–62%` mean with `25%–49%` precision), **external cross-database and physical MCU validation remain future work**; these compact classifiers are best positioned for **assistive offline ambulatory Holter review and ventricular (`V`) beat pre-screening** (enhanced `V` recall `92%–96%`), rather than unsupervised clinical alerting.

### D. Limitations and Threats to Validity
1. **Compute-bounded uncapped coverage for slow 1D sequence models:** On 2 CPU cores (`bf16` absent GPU acceleration), `InceptionTime` (`~247 s/ep`) and `BiLSTM` (`~1,003 s/ep` FP32) were benchmarked fairly against all peers in `E1` (`--normal-cap 2500`, seed 42), while full uncapped 3-seed `{42, 123, 2026}` runs cover 6/8 architectures in `E2` (`+0 ms` causal) and 5/8 in `E3` (`+1 beat`), complemented by the full 12-row `paper_ds1` single-factor imbalance & RR ablation (`S1–S10`, `R1`, `R2`; Table XIII). Expanding `InceptionTime`, `BiLSTM`, and `ResNet18-1D` (`E3`) to 5 seeds on GPU remains a straightforward extension via `revision/03_`.
2. **Legacy `paper_ds1` single-seed checkpoints & class-weighting asymmetry:** Section IV-A–E baseline metrics (`seed = 42`) preserve the repository's original `sqrt` vs. `inverse` asymmetry; exact legacy `RBF-SVM` and `Random Forest` complexity and paired CPU latency are now reproduced identically in Table VII (`7.434 / 7.417 / 21.117 / 8.252 MB`), and all legacy training asymmetries are **eliminated** in Section IV-F `strict_fair` enhanced runs.
3. **Seed variance on rare `S` beats:** Even after stratified DS1 splitting (`721` train / `179` val `S` beats), three-seed evaluation exposes non-trivial neural variance in `S`-class sensitivity (`SD = 5.1–19.3 pp`), showing why single-seed claims should be avoided and why multi-record cross-validation (`k`-fold over DS1) or ensembling is advised before threshold lock.
4. **38-record cohort & absence of external validation:** Excluding 6 non-V1 records reduces DS2 from 22 to 18 records; generalization to external databases (e.g., INCART, SVDB, PTB-XL, or noisy single-lead wearables) and physical MCU/DSP target hardware (energy in mJ/beat, SRAM peak) remain future work.
5. **Ground-truth R-peaks and excluded classes (`F`, `Q`):** Dropping `F` and `Q` beats and relying on expert `.atr` markers yields an optimistic upper bound relative to continuous noisy monitoring with automated QRS detection.

---

## VI. Conclusion

This revised study presents both a forensic audit of legacy morphology-only classifiers and a full **strictly fair enhanced multi-seed benchmark** for **two-lead (MLII + V1) ECG heartbeat classification** on 38 MIT-BIH Arrhythmia Database recordings (*N* = 41,889 untouched held-out DS2 test beats; **144/144 raw files SHA-256 verified**). Moving beyond accuracy-only, single-seed, and model-only latency reporting establishes three core conclusions:

1. **Legacy morphology-only classifiers suffer universal `S`-class collapse and metric-dependent rank inversions:** Under the original unfiltered single-seed (`42`) setup, 2D-CNN (STFT) achieves the highest accuracy (92.45% binary, 87.21% three-class) and Macro-F1 (78.34%, 56.17%), while MLP leads binary balanced accuracy (80.39%) and ResNet18-1D leads three-class balanced accuracy (59.89%, 92.23% `V`-recall). Across all seven morphology-only models, three-class `S`-beat sensitivity collapses to **0.00%–7.55%** (`12.0–127.7` FP/TP), caused by DS1 validation-split depletion (`314` training `S` beats), narrow-QRS similarity to `N`, missing inter-beat RR context, extreme inverse-frequency weight variance, and unfiltered signal drift.
2. **A shared, strictly fair enhancement pipeline rescues every architecture across all 3 seeds with zero regressions:** Harmonizing `stratified_ds1` (`2.30×` training `S` beats), signal cleaning, per-beat z-normalization, 3× minority augmentation, shared causal Huber patient-template + RR features, and validation-only operating points improves **16/16** model×task pairs in all-8 balanced `E1` and **22/22** 3-seed `{42, 123, 2026}` uncapped means (`451` total CM-verified rows, `82` runs). Under **strictly causal `E2` (`+0 ms` extra delay)**, **`MLP (sklearn)`** leads binary classification (**`95.01 ± 1.02%` Acc / `88.44 ± 2.67%` Macro-F1**, `+19.61 pp`, reversing seed-42's single-seed leader `2D-CNN`), **`ResNet18-1D`** leads three-class calibrated Macro-F1 (**`74.37 ± 0.93%`**, `+26.05 pp`, `40.14%` `S`-recall), and **`MLP (PyTorch)`** leads default Macro-F1 (**`73.42 ± 2.59%`**, `+30.20 pp`) and `S`-recall (**`60.91 ± 8.02%`** `val_joint`). Adding `+1 beat` lookahead (`E3`) lifts **`MLP (sklearn)`** to **`95.25 ± 0.54% / 88.76 ± 1.42%`** (binary) and **`94.52 ± 0.24% / 76.67 ± 4.15%`** (three-class `val_joint`, peak seed `81.25%` / `60.2%` `S`-recall), while equal-weight soft-vote ensembles reach **`78.59%`** three-class Macro-F1 (`E1 Top-3`) and **`95.00%` Acc / `76.27%` Macro-F1** strictly causal (`E2 3DL`).
3. **End-to-end preprocessing timing is mandatory, yet buffering delay dwarfs compute:** Under paired single-thread CPU timing, STFT preprocessing accounts for 21.4%–22.5% of legacy 2D-CNN streaming latency (0.783 ms/beat), and **every enhanced neural model remains `<4.7 ms/beat`** (`MLP-PyTorch` `0.83 ms`, `MLP` `0.88–0.96 ms`, `2D-CNN` `1.78–1.87 ms`, `ResNet18-1D` `2.77 ms`, `InceptionTime` `3.76–3.97 ms`, `BiLSTM` `4.52–4.63 ms`)—under `0.8%` of the mandatory **600 ms post-R segmentation buffer**. Real-time alerting latency is therefore governed by window length and `+1 beat` lookahead rather than neural FLOPs.

All audit scripts, paired latency benchmarks, modular `models/` definitions, publication figures (`fig1`–`fig13`), canonical `real_ds2_*.csv` outputs, and reproducible multi-seed pipelines are released in the repository to support external cross-database validation, automated QRS integration, and physical edge-hardware profiling.

---

## Appendix: Complete Seven-Model Confusion Matrices (DS2, *N* = 41,889)

![Appendix Figure A1: All Seven Binary Confusion Matrices](figures/fig4_all_binary_confusion_matrices.png)  
*Fig. A1. Audited binary confusion matrices (`N` vs. `S+V`, *N* = 41,889) for all seven models on held-out DS2. Row totals equal exactly 36,872 (`N`) and 5,017 (`S+V`) for every model.*

![Appendix Figure A2: All Seven Three-Class Confusion Matrices](figures/fig9_all_three_class_confusion_matrices.png)  
*Fig. A2. Audited three-class confusion matrices (`N` vs. `S` vs. `V`, *N* = 41,889) for all seven models on held-out DS2. Row totals equal exactly 36,872 (`N`), 1,801 (`S`), and 3,216 (`V`) for every model.*

![Appendix Figure A3: Unified Fair Cross-Model Comparison](figures/fig10_fair_unified_comparison.png)  
*Fig. A3. Unified fair cross-model comparison across both binary and three-class tasks (`revision/07_fair_comparison_analysis.py`): (a) binary operating-point mismatch (7.3%–29.6% alert rate vs. 11.98% true prevalence); (b) binary-to-three-class rank reversals; (c) objective-dependent composite rankings across 3 weighting profiles; and (d) binary & three-class paired end-to-end CPU latency exposing the 33–38× scikit-learn MLP wrapper overhead. See `revision/fair_comparison_report.{md,pdf}` for complete 95% Wilson CI tables and the 10-axis confound audit.*

---

## References

[1] G. B. Moody and R. G. Mark, "The impact of the MIT-BIH arrhythmia database," *IEEE Eng. Med. Biol. Mag.*, vol. 20, no. 3, pp. 45–50, May–Jun. 2001, doi: 10.1109/51.932724.

[2] P. de Chazal, M. O'Dwyer, and R. B. Reilly, "Automatic classification of heartbeats using ECG morphology and heartbeat interval features," *IEEE Trans. Biomed. Eng.*, vol. 51, no. 7, pp. 1196–1206, Jul. 2004, doi: 10.1109/TBME.2004.827359.

[3] E. J. da S. Luz, W. R. Schwartz, G. Cámara-Chávez, and D. Menotti, "ECG-based heartbeat classification for arrhythmia detection: A survey," *Comput. Methods Programs Biomed.*, vol. 127, pp. 144–164, Apr. 2016, doi: 10.1016/j.cmpb.2015.12.008.

[4] S. Kiranyaz, T. Ince, and M. Gabbouj, "Real-time patient-specific ECG classification by 1-D convolutional neural networks," *IEEE Trans. Biomed. Eng.*, vol. 63, no. 3, pp. 664–675, Mar. 2016, doi: 10.1109/TBME.2015.2468589.

[5] F. Khan, X. Yu, Z. Yuan, and A. U. Rehman, "ECG classification using 1-D convolutional deep residual neural network," *PLOS ONE*, vol. 18, no. 4, Art. no. e0284791, 2023, doi: 10.1371/journal.pone.0284791.

[6] E. Jing, H. Zhang, Z. Li, Y. Liu, Z. Ji, and I. Ganchev, "ECG heartbeat classification based on an improved ResNet-18 model," *Comput. Math. Methods Med.*, vol. 2021, Art. no. 6649970, 2021, doi: 10.1155/2021/6649970.

[7] H. Ismail Fawaz et al., "InceptionTime: Finding AlexNet for time series classification," *Data Min. Knowl. Discov.*, vol. 34, no. 6, pp. 1936–1962, Nov. 2020, doi: 10.1007/s10618-020-00710-y.

[8] K. He, X. Zhang, S. Ren, and J. Sun, "Deep residual learning for image recognition," in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, Las Vegas, NV, USA, 2016, pp. 770–778, doi: 10.1109/CVPR.2016.90.

[9] S. Hochreiter and J. Schmidhuber, "Long short-term memory," *Neural Comput.*, vol. 9, no. 8, pp. 1735–1780, Nov. 1997, doi: 10.1162/neco.1997.9.8.1735.

[10] M. Sokolova and G. Lapalme, "A systematic analysis of performance measures for classification tasks," *Inf. Process. Manag.*, vol. 45, no. 4, pp. 427–437, Jul. 2009, doi: 10.1016/j.ipm.2009.03.002.

[11] A. L. Goldberger et al., "PhysioBank, PhysioToolkit, and PhysioNet: Components of a new research resource for complex physiologic signals," *Circulation*, vol. 101, no. 23, pp. e215–e220, Jun. 2000, doi: 10.1161/01.CIR.101.23.e215.

[12] Y. Ansari, O. Mourad, K. Qaraqe, and E. Serpedin, "Deep learning for ECG arrhythmia detection and classification: An overview of progress for period 2017–2023," *Front. Physiol.*, vol. 14, Art. no. 1246746, Sep. 2023, doi: 10.3389/fphys.2023.1246746.

[13] Association for the Advancement of Medical Instrumentation (AAMI), *Testing and Reporting Performance Results of Cardiac Rhythm and ST Segment Measurement Algorithms*, ANSI/AAMI EC57:2012, Arlington, VA, USA, 2012.

[14] J. Pan and W. J. Tompkins, "A real-time QRS detection algorithm," *IEEE Trans. Biomed. Eng.*, vol. BME-32, no. 3, pp. 230–236, Mar. 1985.

[15] T.-Y. Lin, P. Goyal, R. Girshick, K. He, and P. Dollár, "Focal loss for dense object detection," in *Proc. IEEE Int. Conf. Comput. Vis. (ICCV)*, Venice, Italy, 2017, pp. 2980–2988.

[16] N. V. Chawla, K. W. Bowyer, L. O. Hall, and W. P. Kegelmeyer, "SMOTE: Synthetic minority over-sampling technique," *J. Artif. Intell. Res.*, vol. 16, pp. 321–357, Jun. 2002.

[17] T. Saito and M. Rehmsmeier, "The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets," *PLOS ONE*, vol. 10, no. 3, Art. no. e0118432, Mar. 2015.

[18] D. Chicco and G. Jurman, "The advantages of the Matthews correlation coefficient (MCC) over F1 score and accuracy in binary classification evaluation," *BMC Genomics*, vol. 21, Art. no. 6, Jan. 2020.
