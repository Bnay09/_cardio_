
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    accuracy_score,
    classification_report,
)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "outputs" / "datasets"
CHECKPOINT = ROOT / "outputs" / "checkpoints" / "binary_inceptiontime_best.pt"

# Load the model classes from the training script without running training.
# We reproduce the architecture below to avoid executing its training loop.
import torch.nn as nn


class InceptionBlock(nn.Module):
    def __init__(self, in_channels, filters=32, bottleneck=16):
        super().__init__()
        self.bottleneck = (
            nn.Conv1d(in_channels, bottleneck, 1, bias=False)
            if in_channels > 1 else nn.Identity()
        )
        conv_in = bottleneck if in_channels > 1 else in_channels
        self.conv1 = nn.Conv1d(conv_in, filters, 9, padding=4, bias=False)
        self.conv2 = nn.Conv1d(conv_in, filters, 19, padding=9, bias=False)
        self.conv3 = nn.Conv1d(conv_in, filters, 39, padding=19, bias=False)
        self.pool = nn.MaxPool1d(3, stride=1, padding=1)
        self.pool_conv = nn.Conv1d(in_channels, filters, 1, bias=False)
        self.bn = nn.BatchNorm1d(filters * 4)
        self.relu = nn.ReLU()

    def forward(self, x):
        z = self.bottleneck(x)
        out = torch.cat([
            self.conv1(z),
            self.conv2(z),
            self.conv3(z),
            self.pool_conv(self.pool(x)),
        ], dim=1)
        return self.relu(self.bn(out))


class InceptionTime(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        self.block1 = InceptionBlock(1)
        self.block2 = InceptionBlock(128)
        self.block3 = InceptionBlock(128)
        self.shortcut = nn.Sequential(
            nn.Conv1d(1, 128, 1, bias=False),
            nn.BatchNorm1d(128),
        )
        self.relu = nn.ReLU()
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x):
        residual = self.shortcut(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.relu(x + residual)
        x = self.global_pool(x).squeeze(-1)
        return self.classifier(x)


torch.set_num_threads(4)
device = torch.device("cpu")

data = np.load(DATA_DIR / "validation_binary.npz")
X = data["X"].astype(np.float32)
y = data["y"].astype(np.int64)

ckpt = torch.load(CHECKPOINT, map_location=device, weights_only=True)
X = (X - float(ckpt["mean"])) / float(ckpt["std"])
X = torch.from_numpy(X[:, None, :])

model = InceptionTime().to(device)
model.load_state_dict(ckpt["model_state_dict"])
model.eval()

with torch.no_grad():
    logits = model(X)
    probabilities = torch.softmax(logits, dim=1)[:, 1].numpy()

print("Threshold | Accuracy | Macro-F1 | Abnormal Recall | Normal Specificity | FP | FN")
best = None

for threshold in np.arange(0.20, 0.81, 0.05):
    pred = (probabilities >= threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    accuracy = accuracy_score(y, pred)
    macro_f1 = f1_score(y, pred, average="macro")
    sensitivity = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0

    print(
        f"{threshold:8.2f} | {accuracy:8.4f} | {macro_f1:8.4f} | "
        f"{sensitivity:15.4f} | {specificity:18.4f} | {fp:4d} | {fn:4d}"
    )

    # Track the best macro-F1 only as one candidate selection criterion.
    if best is None or macro_f1 > best[0]:
        best = (macro_f1, threshold, tn, fp, fn, tp)

print("\nBest validation macro-F1 threshold:", best[1])
print("Confusion matrix counts TN, FP, FN, TP:", best[2:])
print("Test dataset was not loaded or used.")
