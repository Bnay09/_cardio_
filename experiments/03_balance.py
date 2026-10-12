
"""Compare global and per-record K-sampling for N/S/V training."""

from collections import Counter

import numpy as np

from config import DATASET_OUTPUT_DIR

TRAIN_FILE = DATASET_OUTPUT_DIR / "train_raw.npz"
SEED = 42

GLOBAL_K_VALUES = [500, 1000, 2000,10000]
PER_RECORD_K_VALUES = [50, 100]
MAIN_CLASSES = {"N", "S", "V"}

"""Compare global and per-record K-sampling for N/S/V training."""

from collections import Counter

import numpy as np

from config import DATASET_OUTPUT_DIR

TRAIN_FILE = DATASET_OUTPUT_DIR / "train_raw.npz"
SEED = 42

GLOBAL_K_VALUES = [500, 1000, 2000, 10000]
PER_RECORD_K_VALUES = [50, 100]
MAIN_CLASSES = {"N", "S", "V"}


def load_training_data():
    if not TRAIN_FILE.exists():
        raise FileNotFoundError(f"Training file not found: {TRAIN_FILE}")

    with np.load(TRAIN_FILE, allow_pickle=True) as data:
        labels = data["y"].astype(str)
        keep = np.isin(labels, list(MAIN_CLASSES))

        return {
            "X": data["X"][keep],
            "y": labels[keep],
            "record_id": data["record_id"][keep].astype(str),
            "sample_index": data["sample_index"][keep],
            "rr_seconds": data["rr_seconds"][keep],
        }


def select_indices(data, strategy, k=None):
    """Select training examples and count selected N beats per record."""
    y = data["y"]
    records = data["record_id"]
    rng = np.random.default_rng(SEED)

    selected = []

    # Retain every S and V beat.
    for cls in ("S", "V"):
        selected.extend(np.flatnonzero(y == cls).tolist())

    normal_indices = np.flatnonzero(y == "N")

    if strategy == "global":
        if k is not None and len(normal_indices) > k:
            normal_indices = rng.choice(
                normal_indices, size=k, replace=False
            )
        selected.extend(normal_indices.tolist())

    elif strategy == "per_record":
        for record in sorted(np.unique(records)):
            record_normals = np.flatnonzero(
                (records == record) & (y == "N")
            )

            if k is not None and len(record_normals) > k:
                record_normals = rng.choice(
                    record_normals, size=k, replace=False
                )

            selected.extend(record_normals.tolist())

    elif strategy == "none":
        selected.extend(normal_indices.tolist())

    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    selected = np.asarray(selected, dtype=int)
    rng.shuffle(selected)

    normal_mask = y[selected] == "N"
    normal_counts = Counter(records[selected][normal_mask])

    return selected, normal_counts


def save_experiment(data, strategy, k=None):
    selected, normal_counts = select_indices(data, strategy, k)

    X = data["X"][selected]
    y = data["y"][selected]

    name = "no_cap" if strategy == "none" else f"{strategy}_k{k}"
    output_file = DATASET_OUTPUT_DIR / f"train_nsv_{name}.npz"

    np.savez_compressed(
        output_file,
        X=X,
        y=y,
        record_id=data["record_id"][selected],
        sample_index=data["sample_index"][selected],
        rr_seconds=data["rr_seconds"][selected],
    )

    counts = Counter(y.astype(str))

    print(f"\nExperiment: {name}")
    print(f"Shape: {X.shape}")
    print(f"Class counts: {dict(counts)}")
    print(f"Normal beats by record: {dict(sorted(normal_counts.items()))}")
    print(f"Saved: {output_file}")

    return output_file


def main():
    DATASET_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    data = load_training_data()

    print("Original N/S/V training counts:")
    print(dict(Counter(data["y"].astype(str))))
    print("Training records:", sorted(np.unique(data["record_id"])))

    for k in GLOBAL_K_VALUES:
        save_experiment(data, "global", k)

    for k in PER_RECORD_K_VALUES:
        save_experiment(data, "per_record", k)

    save_experiment(data, "none")

    # Confirm that the K=10,000 dataset exists and has expected counts.
    k10_file = DATASET_OUTPUT_DIR / "train_nsv_global_k10000.npz"

    with np.load(k10_file, allow_pickle=True) as result:
        final_counts = Counter(result["y"].astype(str))
        print("\nK=10,000 verification:")
        print("Shape:", result["X"].shape)
        print("Class counts:", dict(final_counts))

        expected = {"N": 10000, "S": 357, "V": 2672}
        if dict(final_counts) != expected:
            raise RuntimeError(
                f"Unexpected K=10,000 class counts: {dict(final_counts)}"
            )

    print("\nPASS: K=10,000 dataset verified.")
    print("Only training data was used; validation/test files were not modified.")


if __name__ == "__main__":
    main()

def load_training_data():
    data = np.load(TRAIN_FILE, allow_pickle=True)

    labels = data["y"].astype(str)
    keep = np.isin(labels, list(MAIN_CLASSES))

    return {
        "X": data["X"][keep],
        "y": labels[keep],
        "record_id": data["record_id"][keep].astype(str),
        "sample_index": data["sample_index"][keep],
        "rr_seconds": data["rr_seconds"][keep],
    }


def select_indices(data, strategy, k=None):
    """Return selected row indices and normal-beat counts per record."""
    y = data["y"]
    records = data["record_id"]
    rng = np.random.default_rng(SEED)

    selected = []

    # Keep all S and V examples.
    for cls in ["S", "V"]:
        selected.extend(np.flatnonzero(y == cls).tolist())

    normal_indices = np.flatnonzero(y == "N")

    if strategy == "global":
        if k is not None and len(normal_indices) > k:
            normal_indices = rng.choice(
                normal_indices, size=k, replace=False
            )
        selected.extend(normal_indices.tolist())

    elif strategy == "per_record":
        for record in sorted(np.unique(records)):
            record_normals = np.flatnonzero(
                (records == record) & (y == "N")
            )

            if k is not None and len(record_normals) > k:
                record_normals = rng.choice(
                    record_normals, size=k, replace=False
                )

            selected.extend(record_normals.tolist())

    elif strategy == "none":
        selected.extend(normal_indices.tolist())

    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    selected = np.asarray(selected, dtype=int)
    rng.shuffle(selected)

    selected_normal_counts = Counter(records[selected][y[selected] == "N"])
    return selected, selected_normal_counts


def save_experiment(data, strategy, k=None):
    selected, per_record_counts = select_indices(data, strategy, k)

    X = data["X"][selected]
    y = data["y"][selected]

    if strategy == "none":
        name = "no_cap"
    else:
        name = f"{strategy}_k{k}"

    output_file = DATASET_OUTPUT_DIR / f"train_nsv_{name}.npz"

    np.savez_compressed(
        output_file,
        X=X,
        y=y,
        record_id=data["record_id"][selected],
        sample_index=data["sample_index"][selected],
        rr_seconds=data["rr_seconds"][selected],
    )

    print(f"\nExperiment: {name}")
    print("Shape:", X.shape)
    print("Class counts:", dict(Counter(y)))
    print("Normal beats by record:", dict(sorted(per_record_counts.items())))
    print("Saved:", output_file)


def main():
    data = load_training_data()

    print("Original N/S/V training counts:")
    print(dict(Counter(data["y"])))
    print("Training records:", sorted(np.unique(data["record_id"])))

    for k in GLOBAL_K_VALUES:
        save_experiment(data, "global", k)

    for k in PER_RECORD_K_VALUES:
        save_experiment(data, "per_record", k)

    save_experiment(data, "none")

    print("\nPASS: all experiments use training records only.")
    print("Validation and test files were not modified.")


if __name__ == "__main__":
    main()