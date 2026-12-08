# NCCI 2026 — Point-by-Point Response to Reviewers

- **Manuscript:** *Balancing Clinical Performance and Computational Efficiency in Isolated Two-Lead ECG Heartbeat Classification*
- **Submission ID:** `02J41Q8G`
- **Decision:** Marginally Accept (Revision Deadline: December 10, 2026)
- **Length & Format:** 7 pages, A4 IEEE two-column, double-blind (matching original submission)
- **Addressed to:** Dr. Gajendra Sharma (`gajendra.sharma@ku.edu.np`) & NCCI 2026 Program Committee

Dear Dr. Gajendra Sharma and Reviewers,

Thank you for the thorough, constructive review of our submission. We have carefully **revised** (rather than rewritten) our original 7-page manuscript to address every Reviewer Comment (1–5) and editorial bullet point (1–4) with new multi-seed float32 baselines, complete per-class metrics, quantitative morphological-overlap evidence, exact paired single-thread CPU latency measurements, verified 2021–2026 references, and strictly moderated clinical and hardware claims.

---

## Comment 1: Supraventricular (S) Class Collapse, Per-Class Metrics & Clinical Claims

> **Reviewer request:** Address the severe failure in S-class detection (0–7.55% recall), report complete per-class Precision, Recall, and F1 in the main text, explain technically why S-class detection collapses under isolated morphology and class weighting, and moderate clinical readiness claims.

• **Complete per-class metrics added to main text:** Table III (3-seed float32 morphology-only baseline) and Table VI (3-seed causal 16-feature pipeline) now report full per-class **Precision, Recall, and F1** for all three AAMI classes (N, S, and V), alongside Accuracy, Balanced Accuracy, Macro-F1 (mean ± SD), and hourly false S alerts.
• **Measured technical explanation (not assertion):** Table IV and Fig. 2(a) measure same-record QRS Pearson correlation across all 41,889 DS2 beats: median MLII correlation is **0.995** (IQR 0.988–0.997) for N versus **0.993** (0.988–0.996) for S—a single-feature ROC-AUC of only **0.562** (near chance)—contrasted with **0.620** (ROC-AUC **0.988**) for aberrant V beats. Meanwhile, causal pre-RR ratio (RR_pre/loc_20) reaches ROC-AUC **0.690** and 1-beat pause ratio reaches **0.742**. This directly explains why inverse-frequency class weighting fails (dedicated 12-run float32 ablation shifted 2D-CNN S recall from 12.38% unweighted down to 1.50% inverse-weighted due to gradient variance without separating features), compounded by the original unstratified DS1 split putting 65.1% (586/900) of DS1 S beats in validation.
• **Moderated title & clinical framing:** Kept the manuscript's original balanced title (*“Balancing Clinical Performance and Computational Efficiency in Isolated Two-Lead ECG Heartbeat Classification”*). Removed all overclaiming adjectives and explicitly state in Abstract, Table VI, and Limitation (4) that modest S precision (31.1%–47.9%), record-232 dominance (76.7% of DS2 S beats), and elevated false S alerts (15.1–226.1/h across 3-seed Table VI models; up to 503.3/h on a seed-42 late-fusion diagnostic run) make these models suitable only for retrospective triage or clinician-reviewed screening—*not* autonomous clinical alerting.

**Revised location:** `Abstract; Sec. IV-A & IV-C; Tables III, IV, VI; Figs. 2–3; Sec. V (Lim. 4)`

## Comment 2: End-to-End Efficiency, Paired Latency Breakdown & Edge Hardware Claims

> **Reviewer request:** Report complete end-to-end latency splitting preprocessing (including STFT and QRS detection) from model inference with explicit batch size, warm-up passes, repetitions, and hardware/software specs; include FLOPs/MACs and memory; avoid unverified edge-device latency claims.

• **Exact paired single-thread timing (true 16-d inputs):** Re-ran all nine architectures on an Intel Xeon @ 2.60 GHz (2 vCPUs, 1 core/socket, 3.8 GiB RAM; Python 3.11.2, PyTorch 2.15.0, scikit-learn 1.9.1, SciPy 1.17.1, NumPy 2.4.6), pinned to 1 thread (OMP/MKL/OpenBLAS/PyTorch = 1), using **50 warm-up + 300 timed repeats** at B = 1 and 5 warm-up + 20 repeats at B = 128. Every row feeds exact 16-d causal inputs and satisfies **t_pre + t_mod = t_e2e identically** (Table VII, Fig. 5a).
• **Preprocessing & STFT share + QRS overhead:** Preprocessing accounts for **90.3%** of early-concat PyTorch MLP (0.769 + 0.083 = 0.852 ± 0.055 ms/beat), **78.4%** of scikit-learn MLP (1.350 ms/beat), and **60.9%** of 2D-CNN including STFT (1.233 + 0.792 = 2.025 ms/beat). Full-record Pan-Tompkins QRS detection adds **0.013 ms/beat** amortized.
• **MACs, FLOPs, peak activation RAM & unified model size:** Table VII reports exact MACs/FLOPs (93.4k MACs for MLP vs. 3.25M for 2D-CNN vs. 14.63M for ResNet18-1D), analytical peak FP32 activation buffers (3.3 KB for MLP vs. 104.0 KB for 2D-CNN), and three distinct size definitions: raw FP32 tensor bytes, serialized disk size, and analytical INT8 weight bytes.
• **Honest removal of unverified edge claims:** Removed “edge” from the title and keywords. Simulated per-channel symmetric INT8 quantization on DS2 confirms negligible drift (MLP: 71.49% → 71.51% macro-F1, mean Δ = +0.02 pp; 91.4 KB weights), and standalone C headers were exported for future ESP32 profiling, while explicitly stating in Abstract, Sec. III-D, Sec. IV-E, Table VIII, and Limitation (7) that *no physical microcontroller execution or power draw has been measured yet*.

**Revised location:** `Abstract; Sec. III-D & IV-E; Tables VII–VIII; Fig. 5; Sec. V (Lim. 7)`

## Comment 3: Multi-Seed Variance, Full Hyperparameters & Reproducibility

> **Reviewer request:** Replace single-seed runs with multi-seed mean ± SD results across both baseline and proposed regimes; provide complete architecture and hyperparameter tables, preprocessing/augmentation specs, and clear separation of pre-declared vs. exploratory choices.

• **3-seed baselines AND 3-seed enhanced models:** Newly executed 3-seed {42, 123, 2026} **float32** unstratified morphology-only reruns across RBF-SVM, Random Forest, MLP, and 2D-CNN (binary + 3-class; 24 fits, Table III), reconciling the original single-seed float16 2D-CNN result (56.17% MF1, 7.55% S recall) against float32 (50.89% ± 2.41% MF1, 3.61% ± 0.29% S recall). All enhanced causal (E2) and lookahead (E3) models also report 3-seed mean ± SD (Tables V–VI), explicitly noting that < 1 SD differences (e.g., ResNet18-1D 73.13 ± 0.53% vs. MLP 71.04 ± 2.24%) overlap statistically.
• **Complete main-text architecture & hyperparameter table:** Table II specifies layer dimensions, kernels, STFT settings (Hann window, n_fft=64, hop=16, 48-sample overlap, 2×32×32), exact SVM support vectors (4,093), RF nodes (177,870), neural parameter counts (61,347–965,091), optimizers, learning rates, weight decay, loss functions (logit-adjusted CE, τ = 0.6), batch sizes, patience, and exact compute-budget scope for InceptionTime (247 s/ep) and BiLSTM (1,003 s/ep).
• **Exact causality, template, and protocol rules:** Sec. III-B–D document filter order/cutoff (4th-order Butterworth 0.5–40 Hz + 60 Hz notch, noting zero-phase intra-window vs. live causal IIR), rolling past medians (loc_5/20/100), cold start (i = 0), post-scoring Huber template updates (α = 0.20/0.04, clip ±1.25), shared 3× augmentation bounds, pre-declared DS1 5-fold CV selection (default argmax selected 5/5 times), and exploratory single-seed labels for Fig. 2(b) and Fig. 4.

**Revised location:** `Sec. III-B, III-C & III-D; Tables II, III, V, VI; Figs. 2–4`

## Comment 4: Isolated-Beat Assumption, Oracle R-Peaks & Exact Buffering Delay

> **Reviewer request:** Explicitly disclose ground-truth (oracle) R-peak usage, assess automated R-peak detection sensitivity, clarify how RR intervals handle excluded F/Q beats, and quantify the exact buffering delay of post-beat features.

• **Oracle R-peaks stated up front:** Explicitly disclosed in the Abstract, Sec. III-A, and Limitation (2).
• **Automated Pan-Tompkins sensitivity check:** Sec. IV-D reports matching 40,555 / 41,889 DS2 beats (±150 ms tolerance; Se = 96.82%, +P = 99.85%, median |Δr| = 0.0 ms; 1,334 missed beats: 1,216 N, 20 S, 98 V), yielding modest macro-F1 shifts on matched beats (MLP 70.90% → 68.87%; 2D-CNN 61.93% → 62.18%; SVM+RF 69.58% → 67.72%).
• **Exact all-beat vs. retained N/S/V RR audit:** Checked all 41,889 DS2 beats against full PhysioNet annotation files (413 excluded F/Q beats): only **391 beats (0.93%)** exhibit a previous-RR discrepancy > 1 ms (and 0.93% for next-RR). Reported transparently in Sec. III-A.
• **Exact delay formula (Eq. 1):** Because the 324-sample window already buffers 600 ms post-R ([r−108, r+216)) and loc_20 is strictly past, causal regime E2 adds **0 ms** extra delay, while offline lookahead E3 adds exactly Δ_extra(i) = max(600 ms, RR_next,i) − 600 ms: median **122.2 ms** (IQR 25.0–272.2 ms; mean 186.3 ms; P95 536.1 ms; 21.32% zero extra wait).

**Revised location:** `Abstract; Sec. III-A, III-B (Eq. 1) & IV-D; Sec. V (Lim. 2)`

## Comment 5: Recent Inter-Patient Literature (2021–2026) & Verified Citations

> **Reviewer request:** Strengthen the Related Work with recent (2021–2026) lightweight and inter-patient ECG studies, clearly situate the paper's contribution relative to prior work, and ensure every citation is accurately attributed.

• **Expanded Related Work & Table I (2004–2026):** Added verified 2021–2026 references alongside classic DS2 benchmarks [1], [5]–[8]: Menon *et al.* (ICLR 2021) [9], Jing *et al.* (2021) [10], Dekimpe & Bol (*IEEE TBCAS* 2022, Cortex-M4 SoC SVM) [11], Farag (*Sensors* 2023, 15 KB matched-filter CNN) [12], Khan *et al.* (*PLoS ONE* 2023) [13], Ansari *et al.* (*Front. Physiol.* 2023) [14], and **Park *et al.* (*Med. Eng. Phys.*, Oct. 2026) [15]** (controlled ESP32 DS-CNN benchmark under corrected subject-disjoint MIT-BIH split).
• **Record 201/202 shared-subject transparency:** Following [15], we explicitly disclose that while keeping de Chazal's DS1/DS2 split for direct comparability, record 201 (DS1) and record 202 (DS2) originate from the same subject (Sec. III-A & Limitation 3).
• **Citation audit:** Every entry [1]–[18] was independently verified; previously misattributed references were removed, and Table I flags protocol caveats (3C vs. 4C, post-RR usage, lead subsets).

**Revised location:** `Sec. II; Table I; Sec. III-A; Sec. V (Lim. 3); References [1]–[18]`

## Bullet 1: Clarifying Confusion Matrices & Consistent Sample Counts

> **Reviewer request:** Ensure all confusion matrices, cohort splits, excluded records, and per-class counts reconcile cleanly.

Exact beat accounting is now reconciled throughout: 38 MLII+V1 records = 88,974 beats (DS1 = 20 records, 47,085 beats: unstratified 36,557/10,528 vs. stratified 37,634/9,451; DS2 = 18 records, 41,889 beats = 36,872 N + 1,801 S + 3,216 V over 9.0278 h). All 6 excluded non-V1 records are enumerated with exact N/S/V counts (DS1: 114, 124 = 3,488 beats; DS2: 100, 103, 117, 123 = 7,405 beats). Both confusion matrices in Fig. 3(b–c) display row percentages and raw counts summing identically to **41,889**.

**Revised location:** `Sec. III-A; Fig. 3(b–c); Tables III–VI`

## Bullet 2: Class-Imbalance Mitigation & Validation-Based Threshold Tuning

> **Reviewer request:** Provide experimental evidence on imbalance handling techniques and investigate threshold tuning strictly on validation data.

Evaluated and reported: (i) 12-run float32 imbalance ablation on unstratified DS1 (unweighted vs. inverse/sqrt class weighting vs. balanced sampler, Sec. IV-A); (ii) shared 3× physics-constrained minority augmentation + logit-adjusted cross-entropy (τ = 0.6) [9] in E2, ablated individually in Fig. 2(b); (iii) **strictly DS1-internal 5-fold record-wise CV** comparing default argmax against validation-tuned probability multipliers—all 5/5 models selected default argmax because single-split threshold multipliers overfit record-level S prevalence (Sec. IV-D).

**Revised location:** `Sec. III-C, IV-A & IV-D; Fig. 2(b)`

## Bullet 3: Binary Balanced Accuracy, PR-AUC & Per-Record Generalization

> **Reviewer request:** Include balanced accuracy and PR-AUC for binary screening alongside per-record generalization analysis on DS2.

• **Binary Balanced Accuracy & PR-AUC:** Included in both Table III (legacy: BalAcc 69.2%–76.6%, PR-AUC 0.582–0.599) and Table V (causal E2: BalAcc **81.50%–89.61%**, PR-AUC **0.755–0.886**; MLP leads at 89.61% BalAcc, 0.980 ROC-AUC, 0.886 PR-AUC).
• **Per-record generalization & cluster bootstrap:** Sec. IV-D and Fig. 4 quantify record-232 dominance (1,382/1,801 = 76.7% of S beats), contrast S recall on record 232 versus the remaining 17 records (419 S beats), and provide 18-record cluster-bootstrap 95% CIs (2,000 resamples): 5/6 causal models beat legacy 2D-CNN (p ≤ 0.029), whereas late-fusion MLP-PT is non-significant (p = 0.866). Fresh 3-seed early-concat PyTorch MLPs resolve the late- vs. early-fusion contradiction (Tables V–VI).

**Revised location:** `Sec. IV-B & IV-D; Tables III, V, VI; Fig. 4`

## Bullet 4: Exact Parameter Counts, Unified Model Size, Training Time & Trade-Off Analysis

> **Reviewer request:** Report exact parameter counts (including SVM support vectors and RF nodes), unified model-size definition, training times, and formal performance vs. latency/size trade-off analysis.

• **Exact complexity & training time:** Table II lists exact SVM support vectors (**4,093 SVs**), RF tree nodes (**177,870 nodes** across 200 trees), and exact neural parameter counts (61,347–965,091). Mean training times (seconds) are reported directly in Tables III, V, and VI (e.g., MLP 14.0 s vs. RBF-SVM 52.9 s vs. 2D-CNN 414.5 s vs. ResNet18-1D 823.0 s).
• **Unified model sizes & formal trade-off:** Table VII separates raw FP32 tensor bytes, serialized disk size, and analytical INT8 weight bytes. Fig. 5(b) plots the Pareto efficiency frontier and Table VIII presents the formal model-selection matrix across operating targets.

**Revised location:** `Tables II, III, V, VI, VII, VIII; Fig. 5(b)`

---

### Companion Files Included
- `revision/conference_paper_revised.pdf` — Revised 7-page double-blind A4 IEEE PDF (metadata stripped)
- `revision/conference_paper_revised.docx` — Editable Word manuscript with live tables and embedded figures
- `revision/conference_paper_revised.tex` — Compile-ready `IEEEtran` LaTeX source
- `revision/conference_paper_supplement.pdf` — Supporting diagnostic material (R-peak jitter curves, capped InceptionTime/BiLSTM reference, fusion sensitivity)
- `revision/ncci2026_response_to_reviewers.pdf` / `.md` — This point-by-point response letter
- `revision/esp32_export/` — Standalone ANSI C INT8 MLP weight headers (`91.4 KB`) and Arduino/PlatformIO timing sketch (clearly noted as unmeasured on physical hardware)

Respectfully submitted,
*The Authors (Double-Blind Submission 02J41Q8G)*