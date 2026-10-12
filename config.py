
"""
CARDIO: ECG Arrhythmia Classification Research
Central configuration for reproducible experiments.
"""

from pathlib import Path
import random
import numpy as np
import torch

# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
INTERIM_DATA_DIR = DATA_DIR / "interim"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

OUTPUT_DIR = PROJECT_ROOT / "outputs"
AUDIT_DIR = OUTPUT_DIR / "audit"
DATASET_OUTPUT_DIR = OUTPUT_DIR / "datasets"
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"
RESULTS_DIR = OUTPUT_DIR / "results"
FIGURES_DIR = OUTPUT_DIR / "figures"

LOG_DIR = PROJECT_ROOT / "logs"

# Expected MIT-BIH directory inside data/raw.
MITBIH_DIR = RAW_DATA_DIR / "mit-bih-arrhythmia-database-1.0.0"

# ============================================================
# 2. COMPUTING CONFIGURATION
# ============================================================

DEVICE = torch.device("cpu")
NUM_WORKERS = 0
PIN_MEMORY = False

# Keep CPU execution reproducible.
SEED = 42
EXPERIMENT_SEEDS = [42, 123, 2026]

# ============================================================
# 3. ECG DATA CONFIGURATION
# ============================================================

SAMPLING_RATE = 360

LEAD_NAME = "MLII"

PRE_SAMPLES = 108
POST_SAMPLES = 216
WINDOW_SIZE = PRE_SAMPLES + POST_SAMPLES  # 324 samples

EXCLUDED_RECORDS = {"102", "104", "107", "217"}

DS1_RECORDS = [
    "101", "106", "108", "109", "112", "114",
    "115", "116", "118", "119", "122", "124",
    "201", "203", "205", "207", "208", "209",
    "215", "220", "223", "230",
]

DS2_RECORDS = [
    "100", "103", "105", "111", "113", "117",
    "121", "123", "200", "202", "210", "212",
    "213", "214", "219", "221", "222", "228",
    "231", "232", "233", "234",
]

# ============================================================
# 4. CLASS MAPPING
# ============================================================

# AAMI beat classes:
# N: normal and specified normal-conduction beats
# S: supraventricular ectopic beats
# V: ventricular ectopic beats
# F: fusion beats
# Q: unknown/unclassifiable and paced beats

AAMI_MAPPING = {
    "N": "N",
    "L": "N",
    "R": "N",
    "e": "N",
    "j": "N",

    "A": "S",
    "a": "S",
    "J": "S",
    "S": "S",

    "V": "V",
    "E": "V",

    "F": "F",

    "/": "Q",
    "f": "Q",
    "Q": "Q",
}

MAIN_CLASSES = ["N", "S", "V"]
BINARY_CLASSES = ["N", "ABNORMAL"]
SECONDARY_CLASS = "F"

BINARY_MAPPING = {
    "N": "N",
    "S": "ABNORMAL",
    "V": "ABNORMAL",
}

# ============================================================
# 5. TRAINING IMBALANCE EXPERIMENT
# ============================================================

NORMAL_CLASS_CAPS = [500, 1000, 2000, None]
# None means no cap.
# The cap is applied to training data only.

# ============================================================
# 6. MODEL CONFIGURATION
# ============================================================

MLP_HIDDEN_DIMS = [1024, 1024]

RESNET_WIDTH_MULTIPLIERS = [1.0, 0.5]

BILSTM_PATCH_SIZES = [1, 3, 5]

# ============================================================
# 7. TRAINING CONFIGURATION
# ============================================================

BATCH_SIZE = 128
MAX_EPOCHS = 30
EARLY_STOPPING_PATIENCE = 6
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4

# ============================================================
# 8. REPRODUCIBILITY
# ============================================================

def set_seed(seed: int = SEED) -> None:
    """Set random seeds for reproducible experiments."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        # The research configuration remains CPU-only.
        torch.cuda.manual_seed_all(seed)


# ============================================================
# 9. DIRECTORY INITIALIZATION
# ============================================================

def create_output_directories() -> None:
    """Create required output directories if they do not exist."""
    directories = [
        INTERIM_DATA_DIR,
        PROCESSED_DATA_DIR,
        AUDIT_DIR,
        DATASET_OUTPUT_DIR,
        CHECKPOINT_DIR,
        RESULTS_DIR,
        FIGURES_DIR,
        LOG_DIR,
    ]

    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    create_output_directories()
    set_seed()

    print("CARDIO configuration loaded.")
    print(f"Project root : {PROJECT_ROOT}")
    print(f"Dataset path : {MITBIH_DIR}")
    print(f"Device       : {DEVICE}")
    print(f"Window size  : {WINDOW_SIZE}")
    print(f"Main classes : {MAIN_CLASSES}")
    print(f"DS1 records  : {len(DS1_RECORDS)}")
    print(f"DS2 records  : {len(DS2_RECORDS)}")

