from pathlib import Path
import pandas as pd

results_dir = Path("outputs/results")
files = [
    "main_cnn_3class_validation.csv",
    "main_cnn_binary_validation.csv",
    "main_cnn_k10000_3class_validation.csv",
    "main_cnn_k10000_binary_validation.csv",
]

frames = []
for filename in files:
    path = results_dir / filename
    if not path.exists():
        print(f"MISSING: {path}")
        continue
    df = pd.read_csv(path)
    print(f"\n{filename}")
    print("Columns:", df.columns.tolist())
    frames.append(df)

if not frames:
    raise SystemExit("No result files were loaded.")

combined = pd.concat(frames, ignore_index=True)
output = results_dir / "combined_validation_results.csv"
combined.to_csv(output, index=False)

print(f"\nSaved combined results: {output}")
print("\nAll seed-level results:")
print(combined.to_string(index=False))
