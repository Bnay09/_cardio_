
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "outputs" / "results"

files = {
    "ResNet18": "binary_resnet18_1d_history.csv",
    "ResNet18 Weighted": "binary_resnet18_weighted_history.csv",
    "InceptionTime": "binary_inceptiontime_history.csv",
    "MLP": "binary_mlp_history.csv",
    "2D CNN": "binary_2dcnn_history.csv",
    "RBF SVM": "binary_svm_rbf_validation.csv",
    "Random Forest": "binary_random_forest_validation.csv",
}

for model_name, filename in files.items():
    path = RESULTS / filename
    print(f"{model_name}: {'FOUND' if path.exists() else 'MISSING'} -> {filename}")

print("\nNote: neural-network history files may contain multiple epochs.")
print("We will select the correct best-validation rows in the next step.")
