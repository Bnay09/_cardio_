#!/usr/bin/env python3
"""Copy authentic exported model headers into self-contained Arduino sketches.

Run this only after export_weights.py has written the FP32/INT8 headers and
fixed DS2 subset. It never creates or substitutes weights.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

ARDUINO_ROOT = Path(__file__).resolve().parent
KIT_ROOT = ARDUINO_ROOT.parent

MODELS = {
    "cnn2d": {
        "label": "2D-CNN (STFT)",
        "source": KIT_ROOT / "firmware" / "cnn2d_esp32s3" / "include",
        "sketch": ARDUINO_ROOT / "cnn2d_esp32s3",
        "headers": ["cnn2d_weights_fp32.h", "cnn2d_weights_int8.h", "ds2_embedded_beats.h"],
        "markers": {
            "cnn2d_weights_fp32.h": "CNN_NUM_CLASSES",
            "cnn2d_weights_int8.h": "CNN_W1_I8",
            "ds2_embedded_beats.h": "DS2_NUM_BEATS",
        },
    },
    "mlp": {
        "label": "648-D MLP",
        "source": KIT_ROOT / "firmware" / "mlp_esp32s3" / "include",
        "sketch": ARDUINO_ROOT / "mlp_esp32s3",
        "headers": ["mlp_weights_fp32.h", "mlp_weights_int8.h", "ds2_embedded_beats.h"],
        "markers": {
            "mlp_weights_fp32.h": "MLP_NUM_CLASSES",
            "mlp_weights_int8.h": "MLP_W1_I8",
            "ds2_embedded_beats.h": "DS2_NUM_BEATS",
        },
    },
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", choices=["all", "cnn2d", "mlp"], default="all")
    ap.add_argument("--cnn-include", type=Path, default=None,
                    help="Override the source folder for CNN exported headers")
    ap.add_argument("--mlp-include", type=Path, default=None,
                    help="Override the source folder for MLP exported headers")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    selected = ["cnn2d", "mlp"] if args.model == "all" else [args.model]
    for key in selected:
        cfg = MODELS[key]
        if key == "cnn2d" and args.cnn_include:
            cfg["source"] = args.cnn_include
        if key == "mlp" and args.mlp_include:
            cfg["source"] = args.mlp_include
        src = cfg["source"]
        dst = cfg["sketch"]
        missing = [name for name in cfg["headers"] if not (src / name).is_file()]
        if missing:
            print(f"ERROR: {cfg['label']} exported headers are missing from {src}:", file=sys.stderr)
            for name in missing:
                print(f"  - {name}", file=sys.stderr)
            print("Run export_weights.py with authentic data/checkpoints first; "
                  "do not use revision/esp32_export legacy 664-D headers.", file=sys.stderr)
            return 1
        for name in cfg["headers"]:
            text = (src / name).read_text(encoding="utf-8", errors="replace")
            marker = cfg["markers"][name]
            if marker not in text:
                print(f"ERROR: {src / name} does not contain {marker}; refusing to copy.",
                      file=sys.stderr)
                return 1
        print(f"{cfg['label']}: {src} -> {dst}")
        manifest = {
            "model": key,
            "label": cfg["label"],
            "prepared_utc": datetime.now(timezone.utc).isoformat(),
            "source_directory": str(src),
            "files": {},
        }
        for name in cfg["headers"]:
            s = src / name
            d = dst / name
            print(f"  {name}: {s.stat().st_size} bytes")
            manifest["files"][name] = {"bytes": s.stat().st_size, "sha256": sha256(s)}
            if not args.dry_run:
                dst.mkdir(parents=True, exist_ok=True)
                shutil.copy2(s, d)
        common = KIT_ROOT / "firmware" / "common" / "ecg_kernels.h"
        print(f"  ecg_kernels.h: {common.stat().st_size} bytes")
        if not args.dry_run:
            shutil.copy2(common, dst / "ecg_kernels.h")
            (dst / "export_headers_manifest.json").write_text(
                json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("DONE. Open the matching .ino in Arduino IDE; no on-device result has been claimed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
