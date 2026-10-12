import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, recall_score

SEED = 42
BATCH_SIZE = 128
DATA_DIR = Path("outputs/datasets/resnet18_mlii_v1")
MODEL_DIRS = {
    "ResNet18": Path("outputs/models/resnet18_mlii_v1/best_model.pt"),
    "SE_ResNet18": Path("outputs/models/se_resnet18_mlii_v1/best_model.pt"),
}
OUT_DIR = Path("outputs/reports")
OUT_DIR.mkdir(parents=True, exist_ok=True)

torch.manual_seed(SEED)
torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
DEVICE = torch.device("cpu")


class BasicBlock1D(nn.Module):
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1, use_se=False):
        super().__init__()
        self.conv1 = nn.Conv1d(
            in_channels, out_channels, kernel_size=3,
            stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv1d(
            out_channels, out_channels, kernel_size=3,
            padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm1d(out_channels)

        self.se = SEBlock1D(out_channels) if use_se else nn.Identity()

        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1,
                          stride=stride, bias=False),
                nn.BatchNorm1d(out_channels)
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        identity = self.shortcut(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        return self.relu(out + identity)


class SEBlock1D(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels),
            nn.Sigmoid(),
        )

    def forward(self, x):
        scale = self.pool(x).squeeze(-1)
        scale = self.fc(scale).unsqueeze(-1)
        return x * scale


class ResNet18_1D(nn.Module):
    def __init__(self, in_channels=2, num_classes=3, use_se=False):
        super().__init__()
        self.use_se = use_se
        self.in_channels = 32
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=7,
                      stride=2, padding=3, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1)
        )
        self.layer1 = self.make_layer(32, blocks=2, stride=1)
        self.layer2 = self.make_layer(64, blocks=2, stride=2)
        self.layer3 = self.make_layer(128, blocks=2, stride=2)
        self.layer4 = self.make_layer(256, blocks=2, stride=2)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(256, num_classes)

    def make_layer(self, channels, blocks, stride):
        layers = [
            BasicBlock1D(
                self.in_channels, channels, stride, use_se=self.use_se
            )
        ]
        self.in_channels = channels
        for _ in range(1, blocks):
            layers.append(
                BasicBlock1D(channels, channels, use_se=self.use_se)
            )
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.pool(x).squeeze(-1)
        return self.fc(x)


def load_npz(name):
    with np.load(DATA_DIR / f"{name}_raw.npz") as data:
        return {
            "X": data["X"].astype(np.float32, copy=True),
            "y": data["y"].astype(np.int64, copy=True),
            "record_id": data["record_id"].copy(),
        }


print("Loading dataset...")
train = load_npz("train")
test = load_npz("test")

# Reproduce the exact per-lead normalization from training.
mean = train["X"].mean(axis=(0, 2), dtype=np.float64).astype(np.float32)
std = train["X"].std(axis=(0, 2), dtype=np.float64).astype(np.float32)
std = np.maximum(std, 1e-6)

X_test = test["X"]
X_test -= mean[None, :, None]
X_test /= std[None, :, None]

y_true = test["y"]
record_ids = test["record_id"]
all_rows = []
prediction_columns = {
    "record_id": record_ids,
    "true_label": y_true,
}

print("Normalization means:", mean.tolist())
print("Normalization stds:", std.tolist())
print("Test beats:", len(y_true))

for model_name, checkpoint in MODEL_DIRS.items():
    print(f"\nEvaluating {model_name}...")

    model = ResNet18_1D(use_se=(model_name == "SE_ResNet18")).to(DEVICE)
    state = torch.load(checkpoint, map_location=DEVICE, weights_only=True)
    model.load_state_dict(state)
    model.eval()

    predictions = []
    with torch.inference_mode():
        for start in range(0, len(X_test), BATCH_SIZE):
            xb = torch.from_numpy(X_test[start:start + BATCH_SIZE])
            logits = model(xb)
            predictions.extend(logits.argmax(dim=1).numpy().tolist())

    y_pred = np.asarray(predictions, dtype=np.int64)
    prediction_columns[f"{model_name}_prediction"] = y_pred

    overall_macro_f1 = f1_score(
        y_true, y_pred, labels=[0, 1, 2],
        average="macro", zero_division=0
    )
    overall_s_recall = recall_score(
        y_true, y_pred, labels=[1], average=None, zero_division=0
    )[0]

    print(f"Overall test Macro-F1: {overall_macro_f1:.4f}")
    print(f"Overall S sensitivity: {overall_s_recall:.4f}")

    for record in sorted(np.unique(record_ids)):
        mask = record_ids == record
        yt = y_true[mask]
        yp = y_pred[mask]

        true_s = int(np.sum(yt == 1))
        s_to_n = int(np.sum((yt == 1) & (yp == 0)))
        s_to_s = int(np.sum((yt == 1) & (yp == 1)))
        s_to_v = int(np.sum((yt == 1) & (yp == 2)))
        predicted_s = int(np.sum(yp == 1))

        s_recall = s_to_s / true_s if true_s else float("nan")
        s_precision = (
            s_to_s / predicted_s if predicted_s else float("nan")
        )
        s_f1 = (
            2 * s_precision * s_recall / (s_precision + s_recall)
            if np.isfinite(s_precision) and np.isfinite(s_recall)
            and (s_precision + s_recall) > 0
            else 0.0 if true_s else float("nan")
        )

        all_rows.append({
            "model": model_name,
            "record_id": str(record),
            "total_beats": int(mask.sum()),
            "true_S": true_s,
            "S_predicted_correctly": s_to_s,
            "S_misclassified_as_N": s_to_n,
            "S_misclassified_as_V": s_to_v,
            "total_predicted_S": predicted_s,
            "S_precision": s_precision,
            "S_sensitivity": s_recall,
            "S_F1": s_f1,
            "overall_test_macro_f1": overall_macro_f1,
        })

# Save detailed per-record metrics.
csv_path = OUT_DIR / "s_class_errors_by_record.csv"
fieldnames = list(all_rows[0].keys())
with csv_path.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(all_rows)

# Also save per-beat predictions for later error inspection.
pred_path = OUT_DIR / "test_beat_predictions.csv"
with pred_path.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(prediction_columns.keys()))
    writer.writeheader()
    for i in range(len(y_true)):
        writer.writerow({
            key: str(value[i]) if key == "record_id" else int(value[i])
            for key, value in prediction_columns.items()
        })

print(f"\nSaved per-record report: {csv_path}")
print(f"Saved beat predictions:  {pred_path}")

print("\nPER-RECORD S-CLASS RESULTS")
print("Record | Model | True S | Correct S | S->N | S->V | S sensitivity | S F1")
for row in sorted(
    all_rows,
    key=lambda r: (r["record_id"], r["model"])
):
    recall = row["S_sensitivity"]
    f1 = row["S_F1"]
    recall_text = f"{recall:.3f}" if np.isfinite(recall) else "N/A"
    f1_text = f"{f1:.3f}" if np.isfinite(f1) else "N/A"
    print(
        f'{row["record_id"]:>6} | {row["model"]:<11} | '
        f'{row["true_S"]:>6} | {row["S_predicted_correctly"]:>9} | '
        f'{row["S_misclassified_as_N"]:>4} | '
        f'{row["S_misclassified_as_V"]:>4} | '
        f'{recall_text:>13} | {f1_text:>5}'
    )
