from pathlib import Path
import json, time
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, f1_score, confusion_matrix,
    classification_report, ConfusionMatrixDisplay
)
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "outputs/datasets/binary_2lead_v1"
STFT_DIR = ROOT / "outputs/datasets/stft32_mlii_v1"
OUT_DIR = ROOT / "outputs/models/binary_2dcnn_stft_v1"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cpu")
BATCH_SIZE = 128
torch.set_num_threads(1)

# Same architecture as the trained binary 2D CNN
class CNN2D(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(2, 16, 3, padding=1, bias=False),
            nn.BatchNorm2d(16), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(0.4), nn.Linear(64, 2)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


# Load saved model
model = CNN2D().to(DEVICE)
checkpoint = torch.load(
    OUT_DIR / "best_model.pt", map_location=DEVICE, weights_only=True
)
model.load_state_dict(checkpoint)
model.eval()

# Load unchanged test STFT and labels
X = np.load(STFT_DIR / "test.npy")
with np.load(DATA_DIR / "test.npz") as d:
    y = d["y"].astype(np.int64)

assert len(X) == len(y), "Test samples and labels do not match"

loader = DataLoader(
    TensorDataset(torch.from_numpy(np.asarray(X, dtype=np.float32)),
                  torch.from_numpy(y)),
    batch_size=BATCH_SIZE, shuffle=False, num_workers=0
)

# Predictions and model-only CPU timing
truths, preds = [], []
batch_times = []

with torch.inference_mode():
    # Warm-up
    for xb, _ in list(loader)[:3]:
        model(xb)

    for xb, yb in loader:
        start = time.perf_counter()
        logits = model(xb)
        batch_times.append((time.perf_counter() - start) / len(xb))
        preds.extend(logits.argmax(1).numpy())
        truths.extend(yb.numpy())

truths = np.asarray(truths)
preds = np.asarray(preds)
cm = confusion_matrix(truths, preds, labels=[0, 1])
report_text = classification_report(
    truths, preds, labels=[0, 1],
    target_names=["Normal (N)", "Abnormal (S+V)"],
    zero_division=0
)
report = classification_report(
    truths, preds, labels=[0, 1],
    target_names=["Normal (N)", "Abnormal (S+V)"],
    output_dict=True, zero_division=0
)

# Inference latency; model-only, STFT preprocessing excluded
latency_ms = 1000 * np.mean(batch_times)
params = sum(p.numel() for p in model.parameters())
model_mb = (OUT_DIR / "best_model.pt").stat().st_size / (1024**2)

metrics = {
    "test_accuracy": float(accuracy_score(truths, preds)),
    "test_macro_f1": float(f1_score(
        truths, preds, average="macro", zero_division=0
    )),
    "normal_sensitivity": float(report["Normal (N)"]["recall"]),
    "abnormal_sensitivity": float(report["Abnormal (S+V)"]["recall"]),
    "test_confusion_matrix": cm.tolist(),
    "test_classification_report": report,
    "parameters": params,
    "checkpoint_size_mb": model_mb,
    "cpu_inference_ms_per_beat": float(latency_ms),
    "transform_included_in_latency": False,
    "device": "CPU"
}

(OUT_DIR / "test_metrics.json").write_text(
    json.dumps(metrics, indent=2), encoding="utf-8"
)
(OUT_DIR / "classification_report.txt").write_text(
    report_text, encoding="utf-8"
)

# 1. Confusion matrix image
fig, ax = plt.subplots(figsize=(6, 5))
ConfusionMatrixDisplay(
    cm, display_labels=["Normal (N)", "Abnormal (S+V)"]
).plot(ax=ax, cmap="Blues", values_format="d", colorbar=False)
ax.set_title("Binary 2D CNN — Test Confusion Matrix")
fig.tight_layout()
fig.savefig(OUT_DIR / "confusion_matrix.png", dpi=300)
plt.close(fig)

# 2. Classification report image
fig, ax = plt.subplots(figsize=(9, 3.5))
ax.axis("off")
ax.text(
    0.02, 0.98, report_text, va="top", ha="left",
    family="monospace", fontsize=10
)
ax.set_title("Binary 2D CNN — Classification Report", pad=12)
fig.tight_layout()
fig.savefig(OUT_DIR / "classification_report.png", dpi=300,
            bbox_inches="tight")
plt.close(fig)

# 3. CPU inference time image
fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(["CNN-only CPU inference"], [latency_ms])
ax.set_ylabel("Milliseconds per beat")
ax.set_title("Binary 2D CNN — CPU Inference Time")
ax.text(0, latency_ms, f"{latency_ms:.4f} ms/beat",
        ha="center", va="bottom")
fig.tight_layout()
fig.savefig(OUT_DIR / "cpu_inference_time.png", dpi=300)
plt.close(fig)

print("\nTEST RESULTS")
print(report_text)
print("Confusion matrix [[TN, FP], [FN, TP]]:\n", cm)
print(f"Accuracy: {metrics['test_accuracy']:.4f}")
print(f"Macro-F1: {metrics['test_macro_f1']:.4f}")
print(f"Abnormal sensitivity: {metrics['abnormal_sensitivity']:.4f}")
print(f"Parameters: {params:,}")
print(f"Model size: {model_mb:.3f} MB")
print(f"CPU inference: {latency_ms:.4f} ms/beat")
print("\nSaved plots and metrics to:", OUT_DIR)