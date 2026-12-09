#!/usr/bin/env python3
"""
Capture raw ESP32-S3 serial output from COM6 to a timestamped log file.

Usage (Windows, after flashing):
    python capture_com6.py --port COM6 --out logs/cnn2d_run1.csv
    python capture_com6.py --port COM6 --out logs/mlp_run1.csv --timeout 300

The firmware prints BENCHMARK_START ... BENCHMARK_DONE. This script saves
every byte verbatim (no filtering, no parsing) so Hard Rule 1 is satisfied:
every on-device number in the manuscript must trace to one of these files.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", default="COM6")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--timeout", type=float, default=600.0,
                    help="Seconds to wait for BENCHMARK_DONE.")
    args = ap.parse_args()

    try:
        import serial  # pyserial
    except ImportError:
        print("ERROR: pyserial not installed. Run: pip install pyserial", file=sys.stderr)
        return 2

    args.out.parent.mkdir(parents=True, exist_ok=True)
    print(f"Opening {args.port} @ {args.baud} baud -> {args.out}")
    print("Reset the ESP32-S3 (EN button) if BENCHMARK_START does not appear.")
    buf = bytearray()
    t0 = time.time()
    done = False
    with serial.Serial(args.port, args.baud, timeout=1.0) as ser:
        ser.reset_input_buffer()
        while time.time() - t0 < args.timeout:
            chunk = ser.read(4096)
            if chunk:
                buf.extend(chunk)
                sys.stdout.buffer.write(chunk)
                sys.stdout.buffer.flush()
                if b"BENCHMARK_DONE" in buf:
                    done = True
                    break
    args.out.write_bytes(bytes(buf))
    print(f"\nSaved {len(buf)} bytes to {args.out} (done={done})")
    if not done:
        print("WARNING: BENCHMARK_DONE not seen before timeout. "
              "Check baud/port and re-run.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
