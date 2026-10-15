
import json
from pathlib import Path

import numpy as np

from config import (
    PROJECT_ROOT,
    DS1_RECORDS,
    DS2_RECORDS,
    EXCLUDED_RECORDS,
    SEED,
)

OUT_DIR = PROJECT_ROOT / "outputs" / "2dcnn_30_8_experiment"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Verified eligible records from the two-lead audit.
DS1_ELIGIBLE = [
    "101", "106", "108", "109", "112", "115", "116",
    "118", "119", "122", "201", "203", "205", "207",
    "208", "209", "215", "220", "223", "230",
]

DS2_ELIGIBLE = [
    "105", "111", "113", "121", "200", "202", "210",
    "212", "213", "214", "219", "221", "222", "228",
    "231", "232", "233", "234",
]

VALIDATION_RECORDS = ["201", "203", "209", "223"]

# Keep the existing validation records separate from training.
TRAIN_DS1 = sorted(
    set(DS1_ELIGIBLE) - set(VALIDATION_RECORDS)
)

# Seeded, reproducible selection of 8 held-out DS2 records.
rng = np.random.default_rng(SEED)
test_records = sorted(
    rng.choice(DS2_ELIGIBLE, size=8, replace=False).tolist()
)

# The remaining 10 DS2 records join the development pool.
development_ds2 = sorted(
    set(DS2_ELIGIBLE) - set(test_records)
)

train_records = sorted(TRAIN_DS1 + development_ds2)
val_records = sorted(VALIDATION_RECORDS)
development_records = sorted(train_records + val_records)

assert len(train_records) == 26
assert len(val_records) == 4
assert len(development_records) == 30
assert len(test_records) == 8
assert not set(development_records) & set(test_records)
assert not set(train_records) & set(val_records)
assert not set(EXCLUDED_RECORDS) & (
    set(development_records) | set(test_records)
)

split = {
    "experiment": "2dcnn_30_8",
    "seed": SEED,
    "required_leads": ["MLII", "V1"],
    "classes": ["N", "S", "V"],
    "train_records": train_records,
    "validation_records": val_records,
    "development_records": development_records,
    "test_records": test_records,
}

split_path = OUT_DIR / "record_split.json"
split_path.write_text(json.dumps(split, indent=2), encoding="utf-8")

print("Separate 2D-CNN record split")
print("=" * 55)
print(f"Training ({len(train_records)}): {train_records}")
print(f"Validation ({len(val_records)}): {val_records}")
print(f"Development total ({len(development_records)}): "
      f"{len(development_records)} records")
print(f"Held-out test ({len(test_records)}): {test_records}")
print(f"\nSaved to: {split_path}")
