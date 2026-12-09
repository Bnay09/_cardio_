# Point-by-Point Response to Reviewers

**Revised manuscript title:** *Balancing Classification Performance and Computational Efficiency in ECG Arrhythmia Classification*

We thank the reviewers for their constructive feedback. The first submitted manuscript was revised surgically in a new versioned folder: its structure, scientific voice, seven-model benchmark, equations, figures, and unaffected prose were preserved. Only required corrections, clarifications, and evidence-backed additions were made. The analytical revisions are complete. The requested physical ESP32-S3/COM6 measurement is **not yet complete**: this preparation environment has no USB serial device, physical board, or COM6 toolchain, so every on-device entry remains `[PENDING: COM6 capture]` rather than inferred or fabricated.

## Comment 1 — S-Class Collapse, Per-Class Metrics, and Clinical Claims

> **Reviewer:** Report per-class precision, recall, and F1-score more prominently; explain why class weighting did not resolve S-class collapse; moderate clinical suitability claims.

**Response:** Addressed without rewriting the paper. Tables IV–V retain complete per-class precision, recall (sensitivity), and F1-score, with exact routing of all 1,801 true S beats; Figs. 6–7 provide the per-class heatmap and error breakdown. Section IV-B gives the quantitative three-part explanation: (1) DS1 scarcity after record-wise validation separation (314 training S beats, 0.86%; N:S = 107.2:1); (2) physiological N/S morphology overlap without RR context (same-record MLII QRS Pearson medians 0.995 N and 0.993 S; ROC-AUC 0.562, versus V AUC 0.988); and (3) loss amplification without separability (38.8×/6.2× inverse/sqrt weights, 894–4,762 false S alarms across six models predicting S, and 64.5%–97.9% of true S beats absorbed into N). Abstract, limitations, and conclusion state that none of the evaluated isolated-beat models is suitable for standalone clinical screening or autonomous alarming.

*Location:* Abstract; Sections IV-A, IV-B, IV-D, and V; Tables IV–V; Figs. 6–7.

## Comment 2 — Fair End-to-End Latency, Timing Protocol, and Edge Claims

> **Reviewer:** Report preprocessing and total end-to-end latency per beat, batch size, warm-up/repetition counts, and hardware/software details; temper edge-readiness claims.

**Response:** Table VIII and Fig. 9 report controlled single-thread x86 CPU preprocessing, model-only, and end-to-end median/P95 latency at B = 1 and B = 128, including the isolated STFT profile. At three-class B = 1, 2D-CNN preprocessing is 0.168 ms median (21.4% of 0.783 ms E2E); MLP preprocessing is 0.346 ms (59.0% of 0.586 ms). Section III-D gives the exact warm-up/repetition counts and environment: Linux 6.1.158+ x86_64 cloud VM, Intel Xeon @ 2.60 GHz, 2 logical CPUs, 3.85 GB RAM, CPU only, Python 3.11.2, PyTorch 2.15.0, scikit-learn 1.9.1, NumPy 2.4.6, SciPy 1.17.1, and joblib 1.6.0. The text now consistently calls this a **single-thread x86 cloud-VM CPU**, not a local workstation CPU, and limits the inference to x86 analytical efficiency. Section IV-E and Table IX specify the physical ESP32-S3 protocol (240 MHz, PlatformIO/Arduino, `-O3`, 2D-CNN first then MLP, FP32 and INT8, separately timed STFT/preprocessing and inference). No RAM, latency, quantization, power, edge-ready, or real-time claim is made before raw COM6 evidence.

*Location:* Abstract; Sections III-D, IV-C, IV-E, and V; Tables VIII–IX; Fig. 9.

## Comment 3 — Multi-Seed Repeatability and Complete Implementation Details

> **Reviewer:** Repeat experiments across random seeds with mean ± SD; provide complete filtering, segmentation, architecture, and training details.

**Response:** Table VI reports seeds {42, 123, 2026} in float32 as mean ± sample SD for RBF-SVM, RF, MLP, and 2D-CNN in both tasks. Heavy-model repeats were not invented: InceptionTime (~247 s/epoch) and BiLSTM (~1,003 s/epoch) are explicitly per-epoch profiling rates, while unavailable total fit times are `N/L`. Section III now documents no external bandpass/notch filtering, `[n_i − 108, n_i + 216)` segmentation, six non-V1 exclusions, the 201/202 same-subject caveat, all layer dimensions, dropout, AdamW, scheduler, noise, and class-weight vectors. Checkpoint provenance is explicit: the primary seed-42 model is FP32 with FP16-cached STFT inputs (30-epoch cap/patience 6); Table VI is the distinct legacy float32 STFT schedule (15 epochs/patience 4); AUC columns use score-logged float32 runs. The primary 56.17% macro-F1 and 7.55% S recall are quantified as +2.19 and +13.41 sample-SD units above their legacy three-seed means, preventing an atypical primary checkpoint from being presented as a typical repeat.

*Location:* Sections III-A–III-C and IV-B; Tables I, III, and VI.

## Comment 4 — Isolated-Beat Scope and 600 ms Buffering Delay

> **Reviewer:** Clarify that the study performs isolated heartbeat classification with ground-truth R peaks and discuss post-R buffering for real-time monitoring.

**Response:** Abstract, Introduction, Section III-A, limitations, and conclusion distinguish isolated beat classification from a standalone end-to-end detector with automated QRS detection. The 216-sample post-R window at 360 Hz imposes a mandatory 600 ms buffering delay, `t_stream = 600 ms + t_pre + t_mod`; it is not hidden by sub-millisecond/millisecond x86 compute. No automated QRS detector, external validation, or clinical deployment claim has been added.

*Location:* Abstract; Sections I, III-A, IV-D, and V; Table I; Figs. 1 and 3.

## Comment 5 — Contribution, Related Work, and Numerical/Confusion-Matrix Audit

> **Reviewer:** Clarify the controlled comparison's contribution and audit tables and confusion matrices for class-count, sensitivity, and accuracy consistency.

**Response:** Section II-B states three bounded contributions: a unified seven-model head-to-head comparison on identical raw two-lead segments without RR features; quantitative S-class failure diagnostics; and paired preprocessing/model-only/end-to-end x86 latency with parameter, MAC, size, and buffering analyses. All 14 binary/three-class confusion matrices were programmatically audited against Tables IV–V and the fixed DS2 supports (36,872 N, 1,801 S, 3,216 V; binary 36,872 N and 5,017 S+V), totaling 41,889 beats. Three-class S sensitivity is consistently 0.00%–7.55%, including RF's 0.00%. Numerical audit also corrected Table VIII timing definitions, raw-FP32 Pareto values, abstract length, table/figure order, and text/CSV discrepancies without replacing headline checkpoint metrics.

*Location:* Sections II-B and IV; Tables II, IV–V, and VI–IX; Figs. 4 and 7.

## Additional Suggestion 1 — Imbalance Experiments and Threshold Tuning

> **Reviewer:** Evaluate focal loss, oversampling, augmentation, or threshold tuning and report effects on S-class performance.

**Response:** Table VII and Fig. 8(b) retain the controlled ten-strategy ablation: unweighted/sqrt/inverse CE, focal (γ = 1, 2), class-balanced focal, logit-adjusted CE, balanced oversampling, ECG augmentation, and focal+augmentation, each under default argmax and validation-tuned thresholds. The argmax extrema were rechecked against the source CSV. For focal/CB-focal/logit-adjusted/augmentation, the range is **S recall 0.06%–5.94% and S F1 0.11%–6.24%**; inverse-frequency CE separately reaches **6.11% recall / 8.57% F1**. Thus the former 6.11%/8.57% upper bounds are no longer misassigned. Balanced oversampling plus tuning gives macro-F1 62.80%, S F1 18.94%, and S recall 14.05%; unweighted CE plus tuning gives S F1 19.48% and S recall 17.38%. These remain modest, threshold-dependent improvements rather than a solution to S collapse.

*Location:* Sections III-C and IV-B; Table VII; Fig. 8(b); Refs. [14]–[16].

## Additional Suggestion 2 — Balanced Accuracy, PR-AUC, and Per-Record Generalization

> **Reviewer:** Add balanced accuracy, binary PR-AUC, and per-record DS2 results.

**Response:** Tables IV–VI report balanced accuracy, and Table IV adds binary ROC-AUC/PR-AUC only where continuous score logs exist (RBF-SVM 0.865/0.582, RF 0.848/0.575, MLP 0.798/0.553, 2D-CNN 0.892/0.677); unavailable scores remain marked rather than imputed. Binary balanced accuracy is MLP 80.39%, InceptionTime 79.42%, and 2D-CNN 73.69%. Section IV-B and Fig. 8(a) report all 18 DS2 records: median record accuracy 95.7% (22.5%–99.9%), at least one S detection in only 2/13 S-bearing records, and record 232 containing 1,382/1,801 (76.74%) of S beats with 22.5% accuracy (MLP 0.3%).

*Location:* Sections III-C and IV-A–IV-B; Tables IV–VI; Fig. 8(a).

## Additional Suggestion 3 — Parameter Counts, Defined Sizes, and Training Time

> **Reviewer:** Include complete parameter counts, clearly defined model sizes, and training time.

**Response:** Table III lists exact neural parameters, support vectors, and tree nodes. Table VIII separates raw FP32 weight memory from serialized disk size and reports MACs/ops and fit+DS2-prediction time. Tables VI and VIII now use the same three-seed elapsed definition (setup + fitting + DS2 prediction, excluding metric computation): binary/three-class means are RBF-SVM 81.1/258.4 s, RF 90.0/93.5 s, MLP 18.4/20.2 s, and 2D-CNN 123.6/187.5 s. Heavy-model unavailable totals are `N/L / N/L`; per-epoch profiles are not substituted. Inference latency remains a separate measurement.

*Location:* Sections III-B, III-D, and IV-C; Tables III, VI, and VIII.

## Additional Suggestion 4 — Formal Trade-Off, Readability, and Reference Fixes

> **Reviewer:** Formalize performance–size–latency trade-offs and improve readability, terminology, grammar, and references.

**Response:** Section IV-D and Fig. 10 define the frontier using **serialized disk size**. In that plane, 2D-CNN is the only evaluated model on the macro-F1 frontier in both tasks; binary balanced-accuracy frontier members are 2D-CNN (0.24 MB, 73.69%), InceptionTime (0.49 MB, 79.42%), and MLP (1.42 MB, 80.39%). Under raw FP32 memory, however, MLP (0.349 MB) dominates InceptionTime (0.458 MB), so “uniquely Pareto-optimal” is not used as a size-independent claim. Grammar, captions, citations, and references [1]–[16] were audited; revision-history prose was removed from Methods; novelty language is bounded to the evaluated protocol.

*Location:* Section IV-D; Fig. 10; references [1]–[16].

## Step 5(a) Hardware Gate and Final Editorial/Integrity Audit

- **Hardware (a): pending, not marked complete.** The Windows/COM6 kit is prepared to export the exact 648-D MLP and 2D-CNN weights/preprocessing, embed a fixed stratified DS2 subset (20 beats/class, selection seed 20261210), run FP32/INT8 on ESP32-S3 at 240 MHz with `-O3`, capture raw serial CSV, and recompute median/P95 latency, RAM/flash, agreement, and subset recalls. At least three reset runs per model are required. The prior 664-D causal-RR headers are explicitly excluded. Host checks completed here are limited to kernel/firmware syntax and numerical tests (`HOST TEST PASS`, `INT8 KERNEL TEST PASS`, STFT max absolute error 3.99e-6, and exact random-weight INT8 logits for both architectures).
- **Title/abstract (c–d):** “Clinical Performance” was changed to “Classification Performance”; the abstract is 226 words and states the pending hardware status.
- **Numerical/layout audit (e–n):** corrected imbalance extrema and training-time consistency; `N/L` and per-epoch labels; checkpoint/cache/schedule distinctions; serialized-versus-raw Pareto definitions; single-thread x86 cloud-VM wording; and moderated novelty/clinical claims. PDF/DOCX/TEX are synchronized, with 16 references, sequential Tables I–IX and Figs. 1–10, blank double-blind author metadata, and A4 monochrome layout.

The revision is ready for analytical review, but **hardware completion requires the user's genuine COM6 logs**. Once supplied, every pending Table IX cell and related abstract/conclusion sentence must be regenerated from those logs and the complete audit rerun.
