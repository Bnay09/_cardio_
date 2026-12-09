# Point-by-Point Response to Reviewers
**Manuscript Title (unchanged):** *Balancing Clinical Performance and Computational Efficiency in Electrocardiogram Arrhythmia Classification*

We thank the reviewers for their constructive feedback. We conducted a **targeted, surgical revision** keeping the exact original title, paper structure, voice, seven-model benchmark, and references `[1]`–`[12]`, while adding every requested metric, analysis, protocol detail, clarification, and audit fix.

## Comment 1 — S-Class Collapse, Per-Class Metrics & Clinical Claims
> **Reviewer:** Report per-class precision, recall, and F1-score more prominently in the main results; provide a clearer technical explanation of why class weighting failed to resolve S-class collapse; moderate clinical suitability claims.

**Response:** Done (without rewriting the paper). (a) Complete per-class Precision, Recall (Sensitivity), and F1-score are now reported prominently inside the main results tables: Table IV (binary: N and S+V P/R/F1) and Table V (three-class: N, S, and V P/R/F1 plus exact routing of all 1,801 true S beats), accompanied by the readable per-class heatmap in Fig. 6(b) and S-beat error breakdown in Fig. 7(b). (b) Section IV-B now gives a quantitative three-part technical explanation of why inverse-frequency / sqrt weighting failed: (1) training scarcity (586/900 = 65.11% of DS1 S beats lie in the four validation records, leaving only 314 training S beats, 0.86%, N:S = 107.2:1 vs. 1,801 in DS2); (2) physiological QRS overlap without RR intervals (direct DS2 measurement: same-record MLII QRS Pearson correlation median 0.995 for N vs. 0.993 for S, ROC-AUC = 0.562 near chance, compared with V median 0.620 / AUC = 0.988; whereas pre-RR ratio AUC = 0.690 and pause ratio = 0.742); and (3) gradient amplification without separability (38.8× / 6.2× loss weights produce 894–4,762 false S alarms across the six models predicting S, 12.0–127.7 FP/TP, with 64.5%–97.9% of true S beats absorbed into N). (c) All clinical claims in the Abstract, Section IV-D, and Conclusion have been explicitly moderated to state that none of the evaluated isolated-beat models is suitable for standalone clinical deployment.

*Location in revised manuscript:* Abstract; Sec. IV-A–B, IV-D; Tables IV–V; Figs. 6–7; Sec. V.

## Comment 2 — Fair End-to-End Latency, Timing Protocol, Environment & Edge Claims
> **Reviewer:** Measure and report preprocessing overhead (especially STFT) and total end-to-end latency per beat; specify batch size, warm-up passes, repetitions, and complete hardware/software specs; temper edge-device readiness claims.

**Response:** Done. (a) Table VIII (upgraded original Table VI) and Fig. 9 now report controlled single-thread desktop CPU preprocessing, model forward, and end-to-end (median & P95) latency per beat for all seven models at both streaming (B = 1) and batched (B = 128), plus the isolated 5-stage STFT preprocessing profile. At B = 1 (3-class), 2D-CNN STFT preprocessing adds 0.168 ms median (21.4% of 0.783 ms E2E; binary: 0.165 ms / 22.5% of 0.734 ms), MLP imputation/scaling adds 0.346 ms (59.0% of 0.586 ms E2E; pure NumPy FP32: 0.015 ms), RBF-SVM takes 1.795 ms (16.7% pre), and RF drops from 7.916 ms (B = 1) to 0.082 ms (B = 128). (b) Section III-D lists the exact protocol (1 thread; B = 1 and B = 128; exact warm-up & repetition counts for neural, STFT, and classical models) and full hardware/software stack (Linux 6.1.158+ x86_64, Intel Xeon @ 2.60 GHz, 2 logical CPUs, 3.85 GB RAM, CPU-only, Python 3.11.2, PyTorch 2.15.0, scikit-learn 1.9.1, NumPy 2.4.6, SciPy 1.17.1, joblib 1.6.0). (c) Edge-deployment readiness claims were removed/tempered throughout: desktop Xeon profiling characterizes analytical efficiency only, and on-device MCU/wearable benchmarking (RAM heap, quantization, power) is explicitly noted as unmeasured future work.

*Location in revised manuscript:* Abstract; Sec. III-D, IV-C; Table VIII; Fig. 9; Sec. V.

## Comment 3 — Multi-Seed Repeatability & Complete Implementation Details
> **Reviewer:** Repeat experiments across multiple random seeds and report mean ± SD; provide full implementation details (signal filtering, segmentation, layer dimensions, training hyperparameters).

**Response:** Done. (a) Table VI reports a 3-seed repeatability check (fixed seeds {42, 123, 2026}, float32, mean ± SD) across both binary and three-class tasks for the four tractable architectures (RBF-SVM, RF, MLP, 2D-CNN [STFT]), transparently noting why InceptionTime (~247 s/ep), ResNet18-1D, and BiLSTM (~1,003 s/ep) exceeded our 2-vCPU compute budget and explaining the small float16-cache vs. float32 difference for 2D-CNN. Low S recall (0.00%–4.89%) persists across every seed. (b) Full implementation details were added: explicit statement that no external bandpass/notch filter was applied to raw calibrated PhysioNet voltages (mV); exact segmentation window [ni − 108, ni + 216); 6 excluded non-V1 records (DS1: 114, 124; DS2: 100, 103, 117, 123) + same-subject 201/202 caveat; complete layer dimensions in Section III-B and Table III (correcting InceptionTime from “three” to its actual two residual blocks × three modules = six modules); and exact AdamW hyperparameters, dropout rates, scheduler, noise σ = 0.01, and numerical class-weight vectors.

*Location in revised manuscript:* Sec. III-A–C, IV-B; Tables I, III, VI.

## Comment 4 — Isolated Heartbeat Scope & 600 ms Buffering Delay
> **Reviewer:** Clearly state the study performs isolated heartbeat classification relying on ground-truth R-peak annotations (not standalone end-to-end arrhythmia detection); discuss the post-R window length and buffering delay for real-time monitoring.

**Response:** Done. Abstract, Introduction, Section III-A (“Isolated Classification Scope and Buffering Delay”), Table I, Fig. 1, Fig. 3, Section IV-D, and Conclusion now explicitly state that classification operates on isolated heartbeats segmented around ground-truth PhysioNet .atr R-peak annotations (not a standalone system with automated QRS detection). Section III-A explicitly notes the 216-sample post-R window at 360 Hz introduces a mandatory 600 ms algorithmic buffering delay (tstream = 600 ms + tpre + tmod), dominating total real-time reporting latency relative to sub-10 ms compute time.

*Location in revised manuscript:* Abstract; Sec. I, III-A, IV-D, V; Table I; Figs. 1, 3.

## Comment 5 — Related Work Contribution & Table/Confusion-Matrix Audit
> **Reviewer:** Clarify what this controlled comparison contributes beyond existing inter-patient MIT-BIH studies; audit all tables and confusion matrices carefully for consistency of class counts, sensitivities, and accuracies.

**Response:** Done. (a) Section II-B was expanded with a focused paragraph clearly defining the three specific contributions beyond prior inter-patient studies (unified 7-model ML + 4-DL-paradigm comparison on identical raw 2-lead segments without RR features; quantitative S-class failure diagnostics; and paired preprocessing + model E2E latency with post-R buffering analysis). (b) All 14 confusion matrices (7 binary summing to [36,872 N, 5,017 S+V] = 41,889; 7 three-class summing to [36,872 N, 1,801 S, 3,216 V] = 41,889) were programmatically audited against Tables IV and V: every metric matches to two decimal places (< 10−6% discrepancy). One prose discrepancy from the original submission was corrected: three-class S-beat sensitivity spans 0.00%–7.55% (previously written “0.39%–7.55%”, omitting RF’s 0.00%).

*Location in revised manuscript:* Sec. II-B, IV (intro), IV-B; Tables II, IV, V; Figs. 4, 7.

## Additional Suggestion 1 — Imbalance Experiments & Threshold Tuning
> **Reviewer:** Evaluate focal loss, oversampling, data augmentation, or threshold tuning and report their effect on S-class performance.

**Response:** Done. Table VII and Fig. 8(b) present a controlled 10-strategy ablation on 2D-CNN (STFT) using the exact same DS1/DS2 split (seed 42, float32): unweighted CE, sqrt/inverse CE, focal loss (γ = 1, 2) [14], class-balanced focal loss [15], logit-adjusted CE [16], balanced mini-batch oversampling, ECG waveform augmentation, and focal+augmentation—evaluated under both default argmax and validation-tuned probability thresholds. Pure loss reweighting yields 0.11%–8.57% S F1 (argmax); balanced oversampling + threshold tuning achieves the highest macro-F1 (62.80%, S F1 18.94%, S recall 14.05%), and unweighted CE + tuning peaks at 19.48% S F1 (S recall 17.38%).

*Location in revised manuscript:* Sec. III-C, IV-B; Table VII; Fig. 8(b); Refs. [14]–[16].

## Additional Suggestion 2 — Balanced Accuracy, PR-AUC & Per-Record Generalization
> **Reviewer:** Add balanced accuracy, PR-AUC for binary classification, and per-record DS2 performance.

**Response:** Done. Balanced accuracy is now reported for all 7 models in both Table IV (binary; MLP leads at 80.39%, InceptionTime 79.42%, 2D-CNN 73.69%) and Table V (3-class; ResNet18-1D leads at 59.89%). Binary ROC-AUC and PR-AUC are added in Table IV (RBF-SVM 0.865/0.582, RF 0.848/0.575, MLP 0.798/0.553, 2D-CNN 0.892/0.677; honestly marked “—” where original checkpoints lacked saved continuous scores) and in 3-seed Table VI. Per-record DS2 performance across all 18 test records is reported in Section IV-B and Fig. 8(a) (median Acc 95.7%, range 22.5%–99.9%; ≥1 S beat detected on only 2/13 S-bearing records; record 232 holds 1,382/1,801 = 76.74% of DS2 S beats, where 2D-CNN accuracy falls to 22.5% and MLP to 0.3%).

*Location in revised manuscript:* Sec. III-C, IV-A–B; Tables IV–VI; Fig. 8(a).

## Additional Suggestion 3 — Parameter Counts, Defined Model Sizes & Training Time
> **Reviewer:** Include complete parameter counts and clearly defined model-size measurements for all 7 models, plus training time.

**Response:** Done. Table III lists exact parameter counts (neural: 60,674–964,483), support vectors (RBF-SVM: 1,494 / 4,238), and tree nodes (RF: 95,964 / 97,174). Table VIII separates raw FP32 parameter/weight memory (MB) from serialized disk artifact size (MB, .pt/.joblib) alongside MACs/ops per beat and training wall-clock times (exact fit times for RBF-SVM, RF, MLP, and 3-seed 2D-CNN; measured CPU per-epoch rates / N/L noted transparently where original run wall-clock totals were unlogged).

*Location in revised manuscript:* Sec. III-B, III-D, IV-C; Tables III, VI, VII, VIII.

## Additional Suggestion 4 — Formal Trade-Off, Readability, Grammar & Reference Fixes
> **Reviewer:** Discuss performance vs. model size and latency trade-off more formally (not accuracy alone); improve readability and fix minor terminology, grammar, and reference formatting issues.

**Response:** Done. (a) Section IV-D and Fig. 10 provide a formal Pareto frontier analysis across all 7 models for macro-F1 vs. size, binary balanced accuracy vs. size, and 3-class macro-F1 vs. B = 1 end-to-end latency (contrasting hollow model-only vs. solid end-to-end markers). (b) All figures were replaced with high-DPI (300 DPI) legible versions matching monochrome IEEE A4 formatting. (c) All detected minor errors were fixed: missing period (Sec. II-A), wrong DS1/DS2 citation [3]→[2], missing ANSI/AAMI EC57 reference [13], Fig. 1 typos (“Arrythmia”→“Arrhythmia”, “VI”→“V1”, “N vs, S vs. V”), “RF,MLP”→“RF, and MLP”, “Hanning”→“Hann”, “Fourier Fast Transform”→“Fast Fourier Transform”, draft bracket “[from a single run]”, unclosed parenthesis in Sec. III-D, “A. . Binary”, “failed to S beats”, duplicate “[N] [N]” brackets across all references, and stray space in [11] DOI.

*Location in revised manuscript:* Entire manuscript; Sec. IV-D; Figs. 1–10; References [1]–[16].
