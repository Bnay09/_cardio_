from pathlib import Path
import json
import pandas as pd
import numpy as np

root = Path.cwd() / "outputs"

print("\n========== CLASSICAL TEST PREDICTIONS ==========")
folder = root / "classical_twolead_controlled_v1"

for p in sorted(folder.glob("*_predictions.csv")):
    df = pd.read_csv(p)
    print(f"\n{p.name}: rows={len(df)}, columns={list(df.columns)}")
    if "true_label" in df.columns and "predicted_label" in df.columns:
        print("True counts:", df["true_label"].value_counts().sort_index().to_dict())
        print("Pred counts:", df["predicted_label"].value_counts().sort_index().to_dict())

print("\n========== DEEP-LEARNING CHECKPOINTS ==========")
model_root = root / "models"

for name in [
    "binary_2dcnn_stft_v1",
    "binary_inceptiontime_2lead_v1",
    "binary_resnet18_2lead_v1",
    "binary_bilstm_2lead_v1",
    "cnn2d_stft_mlii_v1",
    "inceptiontime_mlii_v1",
    "resnet18_mlii_v1",
    "multiclass_bilstm_2lead_v1",
]:
    folder = model_root / name
    print(f"\n--- {name} ---")
    if not folder.exists():
        print("Folder not found")
        continue

    for p in sorted(folder.rglob("*")):
        if p.is_file():
            print(f"{p.relative_to(folder)} | {p.stat().st_size:,} bytes")
            if p.name == "test_metrics.json":
                try:
                    print(json.dumps(json.loads(p.read_text(encoding="utf-8")), indent=2))
                except Exception as e:
                    print("Could not parse metrics:", e)

print("\n========== AVAILABLE TEST DATASET SHAPES ==========")
for p in sorted((root / "datasets").rglob("*.npz")):
    if "test" not in p.name.lower():
        continue
    try:
        with np.load(p, allow_pickle=False) as data:
            print(f"\n{p.relative_to(root)}")
            for key in data.files:
                print(f"  {key}: {data[key].shape}, dtype={data[key].dtype}")
    except Exception as e:
        print(f"{p}: {e}")

print("\nInspection complete.")
