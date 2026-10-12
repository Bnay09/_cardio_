from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
DATA = ROOT / "outputs" / "datasets"

required = [
    DATA / "train_binary_smote_gaussian_sigma001.npz",
    DATA / "validation_binary.npz",
]
for path in required:
    if not path.exists():
        raise FileNotFoundError(f"Missing dataset: {path}")

models = [
    ("29_binary_svm_rbf.py", {
        "train_binary_smote_final.npz": "train_binary_smote_gaussian_sigma001.npz",
        "binary_svm_rbf_validation.csv": "binary_svm_rbf_gaussian_validation.csv",
    }),
    ("30_binary_random_forest.py", {
        "train_binary_smote_final.npz": "train_binary_smote_gaussian_sigma001.npz",
        "binary_random_forest_final.joblib": "binary_random_forest_gaussian.joblib",
    }),
    ("27_binary_mlp.py", {
        "train_binary_smote_final.npz": "train_binary_smote_gaussian_sigma001.npz",
        "binary_mlp_best.pt": "binary_mlp_gaussian_best.pt",
        "binary_mlp_history.csv": "binary_mlp_gaussian_history.csv",
    }),
    ("28_binary_2dcnn.py", {
        "train_binary_smote_final.npz": "train_binary_smote_gaussian_sigma001.npz",
        "binary_2dcnn_best.pt": "binary_2dcnn_gaussian_best.pt",
        "binary_2dcnn_history.csv": "binary_2dcnn_gaussian_history.csv",
    }),
    ("22_binary_resnet18.py", {
        "train_binary_smote_final.npz": "train_binary_smote_gaussian_sigma001.npz",
        "binary_resnet18_1d_best.pt": "binary_resnet18_1d_gaussian_best.pt",
        "binary_resnet18_1d_history.csv": "binary_resnet18_1d_gaussian_history.csv",
    }),
    ("26_binary_inceptiontime.py", {
        "train_binary_smote_final.npz": "train_binary_smote_gaussian_sigma001.npz",
        "binary_inceptiontime_best.pt": "binary_inceptiontime_gaussian_best.pt",
        "binary_inceptiontime_history.csv": "binary_inceptiontime_gaussian_history.csv",
    }),
]

for filename, replacements in models:
    script = EXP / filename
    original = script.read_text(encoding="utf-8")
    try:
        modified = original
        for old, new in replacements.items():
            modified = modified.replace(old, new)

        if modified == original:
            print(f"WARNING: No paths changed in {filename}", flush=True)
        else:
            script.write_text(modified, encoding="utf-8")

        print(f"\n{'=' * 55}\nRUNNING {filename}\n{'=' * 55}", flush=True)
        result = subprocess.run(
            [sys.executable, "-u", str(script)],
            cwd=ROOT,
            check=False,
        )
        print(f"Finished {filename}: exit code {result.returncode}", flush=True)
        if result.returncode != 0:
            print("STOPPING because this model failed.", flush=True)
            sys.exit(result.returncode)
    finally:
        script.write_text(original, encoding="utf-8")

print("\nAll six Gaussian-noise experiments completed.")
