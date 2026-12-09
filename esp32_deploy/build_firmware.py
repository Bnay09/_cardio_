#!/usr/bin/env python3
"""Build ESP32-S3-N16R8 firmware images for the exported task headers.

For each task/model:
  1. copy exports/<task>/include/*.h into firmware/<model>/include/
  2. run PlatformIO (Arduino, -O3, 240 MHz, 16 MB flash, huge_app)
  3. save the .bin to binaries/<model>_<task>.bin
  4. record flash/RAM usage parsed from the PIO build output

Optionally flash with --upload-port COMx after a successful build.

Usage:
  python esp32_deploy/build_firmware.py --task both
  python esp32_deploy/build_firmware.py --task three_class --model cnn2d
  python esp32_deploy/build_firmware.py --task binary --upload-port COM5
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

DEPLOY = Path(__file__).resolve().parent
REPO = DEPLOY.parent
PIO = REPO / ".venv" / "Scripts" / "pio.exe"
FW = DEPLOY / "firmware"
BIN = DEPLOY / "binaries"
MODELS = {"cnn2d": "cnn2d_esp32s3", "mlp": "mlp_esp32s3"}
TASKS = ["three_class", "binary"]

SIZE_RE = re.compile(r"(RAM|Flash):\s*\[[^\]]*\]\s*([\d.]+)%\s*\(used\s*(\d+)\s*bytes.*?\)")


def copy_headers(task: str, model: str) -> None:
    src = DEPLOY / "exports" / task / "include"
    dst = FW / MODELS[model] / "include"
    dst.mkdir(parents=True, exist_ok=True)
    needed = ["ds2_embedded_beats.h"]
    needed += (["cnn2d_weights_fp32.h", "cnn2d_weights_int8.h"] if model == "cnn2d"
               else ["mlp_weights_fp32.h", "mlp_weights_int8.h"])
    missing = [n for n in needed if not (src / n).is_file()]
    if missing:
        raise SystemExit(f"ERROR: missing exported headers in {src}: {missing}")
    for n in needed:
        shutil.copy2(src / n, dst / n)
    print(f"  copied {len(needed)} headers -> {dst}")


def build(task: str, model: str, upload_port: str | None) -> dict:
    proj = FW / MODELS[model]
    print(f"\n=== Building {model} / {task} ===")
    copy_headers(task, model)
    cmd = [str(PIO), "run"]
    if upload_port:
        cmd += ["-t", "upload", "--upload-port", upload_port]
    proc = subprocess.run(cmd, cwd=str(proj), text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    print(proc.stdout)
    if proc.returncode != 0:
        raise SystemExit(f"Build failed for {model}/{task} (exit {proc.returncode})")
    src = proj / ".pio" / "build" / "esp32-s3-devkitc-1" / "firmware.bin"
    if not src.is_file():
        raise SystemExit(f"firmware.bin not found at {src}")
    BIN.mkdir(parents=True, exist_ok=True)
    dst = BIN / f"{model}_{task}.bin"
    shutil.copy2(src, dst)
    rec = {
        "model": model, "task": task, "binary": str(dst),
        "binary_bytes": dst.stat().st_size,
        "built_utc": datetime.now(timezone.utc).isoformat(),
        "uploaded_port": upload_port,
        "sizes": [{"kind": m.group(1), "percent": float(m.group(2)),
                   "bytes": int(m.group(3))} for m in SIZE_RE.finditer(proc.stdout)],
    }
    print(f"  saved {dst} ({dst.stat().st_size} bytes)")
    return rec


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task", choices=["three_class", "binary", "both"], default="both")
    ap.add_argument("--model", choices=["cnn2d", "mlp", "both"], default="both")
    ap.add_argument("--upload-port", default=None)
    args = ap.parse_args()

    tasks = TASKS if args.task == "both" else [args.task]
    models = list(MODELS) if args.model == "both" else [args.model]
    records = []
    for task in tasks:
        for model in models:
            records.append(build(task, model, args.upload_port))
    out = DEPLOY / "results" / "firmware_build_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"builds": records}, indent=2))
    print(f"\nWrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
