#!/usr/bin/env python3
"""Export trained checkpoints to firmware headers, run host kernel evaluation.

Steps per task:
  1. export_weights.py -> exports/<task>/include/*.h + manifest + selection
  2. gcc eval_host.c with those headers -> host_eval/eval_host_<task>.exe
  3. run on the full 41,889-beat DS2 test set -> exports/<task>/eval/*

Then analyze_results.py builds results.json + figures.

Usage:
  python esp32_deploy/run_all.py --task three_class
  python esp32_deploy/run_all.py --task binary
  python esp32_deploy/run_all.py --analyze-only
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

DEPLOY = Path(__file__).resolve().parent
REPO = DEPLOY.parent
KIT = REPO / "esp32_com6_kit"
DATA = REPO / "outputs" / "datasets" / "resnet18_mlii_v1"
PY = sys.executable


def run(cmd: list[str], cwd: Path | None = None) -> None:
    print("\n>>>", " ".join(str(c) for c in cmd))
    subprocess.run(cmd, check=True, cwd=str(cwd) if cwd else None)


def export_task(task: str) -> None:
    art = DEPLOY / "artifacts" / task
    exp = DEPLOY / "exports" / task
    inc = exp / "include"
    inc.mkdir(parents=True, exist_ok=True)
    (exp / "logs").mkdir(parents=True, exist_ok=True)
    run([
        PY, str(KIT / "export_weights.py"),
        "--data-dir", str(DATA),
        "--cnn-checkpoint", str(art / "cnn.pt"),
        "--mlp-checkpoint", str(art / "mlp.joblib"),
        "--task", task,
        "--seed", "42",
        "--n-per-class", "20",
        "--select-seed", "20261210",
        "--out-mlp-include", str(inc),
        "--out-cnn-include", str(inc),
        "--manifest", str(exp / "logs" / "export_manifest.json"),
    ])


def build_and_run_host_eval(task: str) -> None:
    inc = DEPLOY / "exports" / task / "include"
    ev = DEPLOY / "exports" / task / "eval"
    ev.mkdir(parents=True, exist_ok=True)
    exe = DEPLOY / "host_eval" / f"eval_host_{task}.exe"
    run([
        "gcc", "-O3", "-std=c11", "-Wall", "-Wextra",
        f"-I{inc}", f"-I{KIT / 'firmware' / 'common'}",
        str(DEPLOY / "host_eval" / "eval_host.c"),
        "-o", str(exe), "-lm",
    ])
    run([
        str(exe),
        str(DEPLOY / "artifacts" / "test_data" / "X_test.bin"),
        str(DEPLOY / "artifacts" / "test_data" / "y_test_multiclass.bin"),
        str(ev),
    ])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task", choices=["three_class", "binary", "both"], default="both")
    ap.add_argument("--analyze-only", action="store_true")
    ap.add_argument("--device-json", type=Path, default=None)
    args = ap.parse_args()

    tasks = ["three_class", "binary"] if args.task == "both" else [args.task]
    if not args.analyze_only:
        for task in tasks:
            art = DEPLOY / "artifacts" / task
            if not (art / "cnn.pt").exists() or not (art / "mlp.joblib").exists():
                raise SystemExit(f"Missing artifacts in {art}; run train_models.py --task {task} first.")
            export_task(task)
            build_and_run_host_eval(task)

    cmd = [PY, str(DEPLOY / "analyze_results.py")]
    if not args.analyze_only:
        cmd += ["--tasks", *tasks]
    if args.device_json:
        cmd += ["--device-json", str(args.device_json)]
    run(cmd)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
