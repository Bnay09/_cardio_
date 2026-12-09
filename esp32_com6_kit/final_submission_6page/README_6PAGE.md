# Six-page condensed manuscript

**Verified fixed-layout deliverable:** `conference_paper_6page.pdf` — **exactly 6 A4 pages**.

This is a separately named, surgical condensation of the **first submitted paper** (`02J41Q8G (1).pdf`) through the audited 10-page revision. It is not the later causal-RR rewrite. The existing 10-page PDF/DOCX/TeX and reviewer-response files in `esp32_com6_kit/final_submission/` were not modified.

## Deliverables

- `conference_paper_6page.pdf` — authoritative fixed six-page A4 rendering.
- `conference_paper_6page.docx` — editable Word version with six page sections (Word may repaginate on open).
- `conference_paper_6page.tex` — synchronized editable IEEEtran source (no LaTeX engine was available in this sandbox; the verified PDF was rendered by `build_6page.py`).
- `content_6.py` — condensed manuscript text, kept separate from the original builder.
- `build_6page.py` — builds PDF/DOCX/TeX without writing any 10-page artifact.
- `audit_6page.py` / `audit_report_6page.txt` — 156-check content, provenance, pending-state, and layout audit.

## What was preserved

- Original title, scientific voice, seven-model benchmark, record-wise protocol, results, and limitations.
- All nine tables (I–IX), all three equations, all sixteen references, and original table/equation/reference numbering.
- Eight original figures: 2, 3, 5, 6, 7, 8, 9, and 10. Figures 1 (workflow) and 4 (binary confusion matrix) were omitted as redundant with the methods text and Table IV; the remaining captions retain their original numbers.
- Complete per-class Precision/Recall/F1 and exact S-beat routing, the 600 ms post-R buffering qualification, preprocessing-inclusive latency protocol, three-seed mean ± SD, imbalance/threshold ablations, per-record analysis, parameter/model-size/training-time distinctions, Pareto qualifications, corrected numerical ranges, and moderated clinical claims.

## Edge-validation state

Every ESP32-S3-WROOM-1 physical result remains **`[PENDING: COM6 capture]`**. No latency, RAM, flash, agreement, accuracy, recall, power, FP32/INT8, “real-time,” or “edge-ready” result has been imputed. The 60-beat embedded subset is a deployment check, not a full-DS2 substitute. The 600 ms post-R acquisition buffer is explicitly separated from inference latency.

## Rebuild and verify

```bash
cd esp32_com6_kit/final_submission_6page
/tmp/venv/bin/python build_6page.py
/tmp/venv/bin/python audit_6page.py
```

The builder refuses to report success unless the fixed-layout PDF has exactly six pages. The audit also verifies that the protected 10-page and response artifacts still match `HEAD`.
