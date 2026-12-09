#!/usr/bin/env python3
"""
Analyze raw ESP32-S3 COM6 serial logs (./logs/*.csv) into summary tables.

Computes, per model x mode (fp32/int8):
  - median & P95 of t_pre, t_inf, t_e2e (ms/beat) from esp_timer_get_time()
  - flash bytes, working-RAM arena bytes, free/min-free heap, CPU MHz (SUMMARY)
  - FP32 vs INT8 on-device agreement; on-device vs PC FP32 agreement
  - embedded-subset accuracy + per-class recall (small stratified sample;
    explicitly NOT a replacement for full DS2 n=41,889)
  - comparison with single-thread x86 cloud-VM CPU latencies
    (revision/results/controlled_cpu_latency.csv)

Usage:
    python analysis/analyze_logs.py --logs logs --out analysis/summary
Outputs: summary_tables.csv, summary.md
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

META_RE = re.compile(r"^META,(.*)$")
SUM_RE = re.compile(r"^SUMMARY,(.*)$")
ROW_RE = re.compile(r"^(fp32|int8),(\d+),(\d+),(\d+),(\d+),(\d+)\s*$")


def _kv(s: str) -> dict:
    d = {}
    for part in s.split(","):
        if "=" in part:
            k, v = part.split("=", 1)
            d[k.strip()] = v.strip()
    return d


def parse_log(path: Path) -> dict:
    meta, summaries, rows = {}, [], []
    for line in path.read_text(errors="replace").splitlines():
        line = line.strip()
        m = META_RE.match(line)
        if m:
            meta = _kv(m.group(1))
            continue
        m = SUM_RE.match(line)
        if m:
            summaries.append(_kv(m.group(1)))
            continue
        m = ROW_RE.match(line)
        if m:
            mode, bid, true, pred, tpre, tinf = m.groups()
            rows.append(dict(mode=mode, beat_id=int(bid), true=int(true),
                             pred=int(pred), t_pre_us=int(tpre), t_inf_us=int(tinf)))
    df = pd.DataFrame(rows)
    if not df.empty:
        df["t_e2e_us"] = df["t_pre_us"] + df["t_inf_us"]
    return dict(meta=meta, summaries=summaries, rows=df, source=str(path))


def summarize(parsed: dict) -> list[dict]:
    out = []
    df = parsed["rows"]
    meta = parsed["meta"]
    fp_int8_agree = float("nan")
    if not df.empty:
        last_all = df.sort_values("beat_id").groupby(["mode", "beat_id"]).tail(1)
        both = last_all.pivot_table(index="beat_id", columns="mode",
                                    values="pred", aggfunc="last")
        if {"fp32", "int8"}.issubset(both.columns):
            fp_int8_agree = float((both["fp32"] == both["int8"]).mean() * 100.0)
    for s in parsed["summaries"]:
        mode = s.get("mode", "?")
        model = s.get("model", meta.get("model", "?"))
        sub = df[df["mode"] == mode] if not df.empty else df
        rec = dict(
            source=Path(parsed["source"]).name, model=model, mode=mode,
            chip_model=meta.get("chip_model", ""), cpu_mhz=s.get("cpu_mhz", meta.get("cpu_mhz", "")),
            sdk=meta.get("sdk", ""), n_beats=meta.get("n_beats", ""),
            free_heap=s.get("free_heap", ""), min_free_heap=s.get("min_free_heap", ""),
            model_flash_bytes=s.get("model_flash_bytes", ""),
            arena_bytes=s.get("arena_bytes", ""),
            agree_pc=s.get("agree_pc", ""), subset_correct=s.get("subset_correct", ""),
        )
        rec["agree_pc_pct"] = _ratio_pct(s.get("agree_pc", ""))
        rec["subset_correct_pct_from_summary"] = _ratio_pct(s.get("subset_correct", ""))
        rec["fp32_int8_agreement_pct"] = fp_int8_agree
        if not sub.empty:
            for col in ["t_pre_us", "t_inf_us", "t_e2e_us"]:
                rec[f"{col}_median_ms"] = float(np.median(sub[col])) / 1000.0
                rec[f"{col}_p95_ms"] = float(np.percentile(sub[col], 95)) / 1000.0
            # One prediction per beat (last repeat) for agreement/accuracy.
            last = sub.sort_values(["beat_id"]).groupby("beat_id").tail(1)
            rec["subset_accuracy_pct"] = float((last["pred"] == last["true"]).mean() * 100.0)
            for c in sorted(last["true"].unique()):
                m = last["true"] == c
                rec[f"recall_class_{int(c)}_pct"] = float((last.loc[m, "pred"] == c).mean() * 100.0)
        out.append(rec)
    return out


def _ratio_pct(text: str) -> float:
    """Parse 'a/b' into 100*a/b; return NaN if absent/malformed."""
    try:
        a, b = str(text).split("/", 1)
        return 100.0 * float(a) / float(b) if float(b) else float("nan")
    except (ValueError, TypeError):
        return float("nan")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--logs", type=Path, default=Path("logs"))
    ap.add_argument("--out", type=Path, default=Path("analysis/summary"))
    ap.add_argument("--pc-latency", type=Path,
                    default=Path("../revision/results/controlled_cpu_latency.csv"))
    args = ap.parse_args()

    logs = sorted(args.logs.glob("*.csv"))
    if not logs:
        print(f"No .csv logs in {args.logs}. Flash firmware and capture COM6 first.")
        return 1
    all_rows = []
    timed_frames = []
    for p in logs:
        parsed = parse_log(p)
        if not parsed["summaries"]:
            print(f"  [skip] {p.name}: no SUMMARY line (incomplete capture?)")
            continue
        sums = summarize(parsed)
        all_rows.extend(sums)
        model_by_mode = {s.get("mode", "?"): s.get("model", "?") for s in parsed["summaries"]}
        if not parsed["rows"].empty:
            rdf = parsed["rows"].copy()
            rdf["source"] = p.name
            rdf["model"] = rdf["mode"].map(model_by_mode).fillna("?")
            timed_frames.append(rdf)
        print(f"  [ok] {p.name}: {len(parsed['rows'])} timed rows, "
              f"{len(parsed['summaries'])} summaries")
    if not all_rows:
        print("No complete logs found.")
        return 1

    df = pd.DataFrame(all_rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(str(args.out) + "_tables.csv", index=False)

    # Aggregate all raw timed rows per model/mode, retaining reset-run spread.
    agg_rows = []
    if timed_frames:
        timed = pd.concat(timed_frames, ignore_index=True)
        for (model, mode), sub in timed.groupby(["model", "mode"], sort=True):
            rec = dict(model=model, mode=mode,
                       n_runs=int(sub["source"].nunique()),
                       n_timed_rows=int(len(sub)))
            for col in ["t_pre_us", "t_inf_us", "t_e2e_us"]:
                rec[f"{col}_median_ms"] = float(np.median(sub[col])) / 1000.0
                rec[f"{col}_p95_ms"] = float(np.percentile(sub[col], 95)) / 1000.0
            per_run = sub.groupby("source")["t_e2e_us"].median() / 1000.0
            rec["run_e2e_median_mean_ms"] = float(per_run.mean())
            rec["run_e2e_median_sd_ms"] = float(per_run.std(ddof=1)) if len(per_run) > 1 else 0.0
            rec["run_e2e_median_min_ms"] = float(per_run.min())
            rec["run_e2e_median_max_ms"] = float(per_run.max())
            rr = df[(df["model"] == model) & (df["mode"] == mode)]
            for col in ["model_flash_bytes", "arena_bytes", "free_heap", "min_free_heap",
                        "agree_pc_pct", "subset_accuracy_pct", "fp32_int8_agreement_pct",
                        "recall_class_0_pct", "recall_class_1_pct", "recall_class_2_pct"]:
                if col in rr:
                    vals = pd.to_numeric(rr[col], errors="coerce").dropna()
                    if not vals.empty:
                        rec[col + "_mean"] = float(vals.mean())
            agg_rows.append(rec)
    agg = pd.DataFrame(agg_rows)
    agg_path = str(args.out) + "_aggregate.csv"
    agg.to_csv(agg_path, index=False)

    lines = ["# ESP32-S3 On-Device Summary (from raw COM6 logs)", "",
             "All values below are computed ONLY from raw serial logs in `./logs/`.",
             "Embedded-subset accuracy/recall describe a small stratified sample",
             "and do NOT replace full DS2 (n=41,889) evaluation.", "",
             "## Aggregate across reset runs", ""]
    lines.append(agg.to_markdown(index=False) if not agg.empty else "No timed rows.")
    lines.extend(["", "## Per-run details", ""])
    lines.append(df.to_markdown(index=False))
    lines.append("")
    if args.pc_latency.exists():
        pc = pd.read_csv(args.pc_latency)
        pc3 = pc[(pc["task"] == "three_class") & (pc["batch_size"] == 1)]
        lines.append("## PC reference (single-thread x86 cloud-VM CPU, 3-class B=1)")
        lines.append("")
        for model in ["MLP (sklearn)", "2D-CNN (STFT)"]:
            vals = pc3.loc[pc3["model"] == model, "end_to_end_median_ms"]
            if not vals.empty:
                lines.append(f"- {model}: median of recorded end-to-end medians "
                             f"{float(vals.median()):.3f} ms/beat")
        lines.append("Source: `revision/results/controlled_cpu_latency.csv`.")
    (args.out.parent / (args.out.name + ".md")).write_text("\n".join(lines))
    print(f"Wrote {args.out}_tables.csv, {agg_path}, and {args.out}.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
