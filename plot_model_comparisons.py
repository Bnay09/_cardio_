from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("Final_Results/figures")
OUT.mkdir(parents=True, exist_ok=True)

models = [
    "RBF-SVM", "Random Forest", "MLP", "2D-CNN\n(STFT)",
    "InceptionTime", "ResNet18-1D", "BiLSTM"
]
x = np.arange(len(models))

def savefig(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)

# FIGURE 1: Binary performance
binary = {
    "Accuracy (%)": [88.77, 85.67, 80.57, 92.45, 77.95, 78.46, 73.67],
    "Macro-F1 (%)": [70.92, 69.94, 68.83, 78.34, 66.50, 61.53, 57.47],
    "Abnormal sensitivity (%)": [43.51, 55.67, 80.17, 49.01, 81.34, 50.59, 49.91]
}
fig, axes = plt.subplots(1, 3, figsize=(17, 5), sharey=True)
for ax, (title, values) in zip(axes, binary.items()):
    bars = ax.bar(x, values)
    ax.set_title(title)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=45, ha="right")
    ax.set_ylim(0, 105)
    ax.grid(axis="y", alpha=0.25)
    ax.bar_label(bars, fmt="%.1f", fontsize=7, padding=2)
savefig(fig, "fig1_binary_performance")

# FIGURE 2: Three-class performance
accuracy = [83.05, 85.26, 78.71, 87.21, 66.40, 78.47, 80.95]
macro_f1 = [49.46, 48.83, 43.21, 56.17, 38.81, 48.31, 45.49]
fig, ax = plt.subplots(figsize=(12, 6))
w = 0.36
b1 = ax.bar(x-w/2, accuracy, w, label="Accuracy")
b2 = ax.bar(x+w/2, macro_f1, w, label="Macro-F1")
ax.set_title("Three-Class Classification: N vs S vs V")
ax.set_ylabel("Score (%)")
ax.set_xticks(x)
ax.set_xticklabels(models, rotation=35, ha="right")
ax.set_ylim(0, 105)
ax.legend()
ax.grid(axis="y", alpha=0.25)
ax.bar_label(b1, fmt="%.1f", fontsize=8, padding=2)
ax.bar_label(b2, fmt="%.1f", fontsize=8, padding=2)
savefig(fig, "fig2_three_class_performance")

# FIGURE 3: Per-class sensitivity
sens = {
    "N": [88.01, 89.55, 84.30, 92.27, 68.82, 80.78, 85.43],
    "S": [4.89, 0.00, 4.28, 7.55, 2.61, 6.66, 0.39],
    "V": [69.90, 83.80, 56.31, 73.76, 74.35, 92.23, 74.75]
}
fig, ax = plt.subplots(figsize=(13, 6))
w = 0.25
for offset, (label, values) in zip([-w, 0, w], sens.items()):
    bars = ax.bar(x+offset, values, w, label=f"{label} sensitivity")
    if label == "S":
        ax.bar_label(bars, fmt="%.1f", fontsize=8, padding=2)
ax.set_title("Three-Class Sensitivity by ECG Class")
ax.set_ylabel("Sensitivity (%)")
ax.set_xticks(x)
ax.set_xticklabels(models, rotation=35, ha="right")
ax.set_ylim(0, 105)
ax.legend()
ax.grid(axis="y", alpha=0.25)
savefig(fig, "fig3_class_sensitivity")

# FIGURE 4: Three-class model efficiency
size_mb = [21.117, 8.252, 1.424, 0.242, 0.494, 3.735, 0.519]
latency = [1.9780, 0.0107, 0.0019, 0.159, 2.090, 0.204, 0.7328]
fig, axes = plt.subplots(2, 1, figsize=(12, 9))

bars = axes[0].bar(x, size_mb)
axes[0].set_title("Model / Checkpoint Size")
axes[0].set_ylabel("Size (MB)")
axes[0].set_xticks(x)
axes[0].set_xticklabels(models, rotation=30, ha="right")
axes[0].grid(axis="y", alpha=0.25)
axes[0].bar_label(bars, fmt="%.3f", fontsize=8, padding=2)

bars = axes[1].bar(x, latency)
axes[1].set_title("Reported CPU Inference Latency")
axes[1].set_ylabel("Milliseconds per beat (log scale)")
axes[1].set_xticks(x)
axes[1].set_xticklabels(models, rotation=30, ha="right")
axes[1].set_yscale("log")
axes[1].grid(axis="y", alpha=0.25, which="both")
axes[1].bar_label(bars, fmt="%.4g", fontsize=8, padding=3)

fig.suptitle("Three-Class Model Efficiency Comparison")
savefig(fig, "fig4_model_efficiency")

print("\nSUCCESS: Figures saved to", OUT.resolve())
for p in sorted(OUT.glob("fig*")):
    print(p.name)
