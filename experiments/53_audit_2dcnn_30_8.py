
from pathlib import Path

import wfdb

from config import (
    MITBIH_DIR,
    DS1_RECORDS,
    DS2_RECORDS,
    EXCLUDED_RECORDS,
)

REQUIRED_LEADS = {"MLII", "V1"}

records = list(dict.fromkeys(DS1_RECORDS + DS2_RECORDS))
eligible = []
ineligible = []

print("Two-lead record audit")
print("=" * 70)

for record in records:
    if record in EXCLUDED_RECORDS:
        continue

    record_path = MITBIH_DIR / record

    try:
        header = wfdb.rdheader(str(record_path))
        lead_names = {
            name.strip().upper()
            for name in header.sig_name
        }

        # Match common lead-name formatting variations.
        has_mlii = any("MLII" in name for name in lead_names)
        has_v1 = any(
            name == "V1" or name.startswith("V1 ")
            for name in lead_names
        )

        if has_mlii and has_v1:
            eligible.append(record)
            status = "ELIGIBLE"
        else:
            ineligible.append(record)
            status = "MISSING REQUIRED LEAD"

        print(
            f"{record}: {status} | "
            f"Available leads: {header.sig_name}"
        )

    except Exception as exc:
        ineligible.append(record)
        print(f"{record}: ERROR | {exc}")

print("\n" + "=" * 70)
print(f"Eligible records: {len(eligible)}")
print("Eligible IDs:", ", ".join(eligible))
print(f"Ineligible records: {len(ineligible)}")
print("Ineligible IDs:", ", ".join(ineligible))

if len(eligible) < 38:
    print(
        "\nWARNING: Fewer than 38 eligible records. "
        "The requested 30-development/8-test design "
        "cannot be formed without revisiting eligibility."
    )
