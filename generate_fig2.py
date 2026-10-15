from pathlib import Path
import numpy as np
import wfdb
import matplotlib.pyplot as plt

# ==================================================
# CONFIGURATION
# ==================================================
DATA_DIR = Path("data/raw/mit-bih-arrhythmia-database-1.0.0")
OUT_DIR = Path("outputs/paper_figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)

FS = 360
PRE = 108
POST = 216

plt.rcParams.update({
    "font.family": "Times New Roman",
    "font.size": 10,
    "axes.labelsize": 10,
    "axes.titlesize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 0.8,
})

# ==================================================
# FIND RECORD WITH MLII AND V1
# ==================================================
if not DATA_DIR.exists():
    raise FileNotFoundError(
        f"MIT-BIH folder not found: {DATA_DIR.resolve()}"
    )

selected = None

for header in sorted(DATA_DIR.glob("*.hea")):
    record_path = header.with_suffix("")
    annotation_path = record_path.with_suffix(".atr")

    if not annotation_path.exists():
        continue

    try:
        record = wfdb.rdrecord(str(record_path))
        lead_names = [s.strip().upper() for s in record.sig_name]

        if record.fs != FS:
            continue
        if "MLII" not in lead_names or "V1" not in lead_names:
            continue

        ann = wfdb.rdann(str(record_path), "atr")

        idx_mlii = lead_names.index("MLII")
        idx_v1 = lead_names.index("V1")

        # Prefer a normal beat with a complete window.
        for sample, symbol in zip(ann.sample, ann.symbol):
            sample = int(sample)
            start = sample - PRE
            end = sample + POST

            if (
                symbol in {"N", "L", "R", "e", "j"}
                and start >= 0
                and end <= record.p_signal.shape[0]
            ):
                selected = (
                    record_path.name, record, sample,
                    idx_mlii, idx_v1, symbol
                )
                break

        if selected:
            break

    except Exception as exc:
        print(f"Skipping {record_path.name}: {exc}")

if selected is None:
    raise RuntimeError(
        "No suitable record containing both MLII and V1 "
        "with a complete annotated beat was found."
    )

record_id, record, beat_sample, idx_mlii, idx_v1, symbol = selected

# ==================================================
# EXTRACT REAL MIT-BIH ECG WAVEFORMS
# ==================================================
start = beat_sample - PRE
end = beat_sample + POST

x = np.arange(-PRE, POST)
mlii = record.p_signal[start:end, idx_mlii]
v1 = record.p_signal[start:end, idx_v1]

if len(x) != 324 or len(mlii) != 324 or len(v1) != 324:
    raise RuntimeError("Expected exactly 324 samples per lead.")

# ==================================================
# CREATE FIGURE
# ==================================================
fig, axes = plt.subplots(
    2, 1,
    figsize=(7.0, 3.8),
    sharex=True,
    gridspec_kw={"hspace": 0.23}
)

for ax, signal, lead in zip(
    axes, [mlii, v1], ["MLII", "V1"]
):
    ax.axvspan(-108, 0, color="0.90", zorder=0)
    ax.axvspan(0, 216, color="0.97", zorder=0)

    ax.plot(x, signal, color="black", linewidth=0.9, zorder=2)

    ax.axvline(
        -108, color="0.4", linestyle=":", linewidth=0.8
    )
    ax.axvline(
        0, color="black", linestyle="--", linewidth=0.9
    )
    ax.axvline(
        215, color="0.4", linestyle=":", linewidth=0.8
    )

    ymin = float(np.min(signal))
    ymax = float(np.max(signal))
    span = max(ymax - ymin, 0.1)

    # Add clear headroom for labels in the first panel.
    if lead == "MLII":
        ax.set_ylim(ymin - 0.12 * span, ymax + 1.00 * span)
    else:
        ax.set_ylim(ymin - 0.12 * span, ymax + 0.18 * span)

    ax.set_ylabel(f"{lead}\nAmplitude (mV)", labelpad=5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out", length=3, width=0.7)

# ==================================================
# NON-OVERLAPPING LABELS
# ==================================================
# Left label occupies the upper-left area.
axes[0].text(
    0.25, 0.91,
    "108 samples before\nannotation",
    transform=axes[0].transAxes,
    ha="center",
    va="top",
    fontsize=10,
    linespacing=1.2,
    bbox=dict(facecolor="white", edgecolor="none", pad=2),
    zorder=5
)

# Right label occupies the upper-right area.
axes[0].text(
    0.79, 0.91,
    "216 samples from\nannotation",
    transform=axes[0].transAxes,
    ha="center",
    va="top",
    fontsize=10,
    linespacing=1.2,
    bbox=dict(facecolor="white", edgecolor="none", pad=2),
    zorder=5
)

# Keep the annotation label above the R peak and away from both labels.
axes[0].annotate(
    r"Annotated position $n_i$",
    xy=(0, mlii[PRE]),
    xycoords="data",
    xytext=(0.51, 0.66),
    textcoords="axes fraction",
    ha="left",
    va="center",
    fontsize=10,
    arrowprops=dict(
        arrowstyle="->",
        linewidth=0.8,
        shrinkA=3,
        shrinkB=3
    ),
    bbox=dict(facecolor="white", edgecolor="none", pad=1.5),
    zorder=6
)

axes[1].set_xlabel(
    "Sample index relative to annotation (samples)",
    labelpad=5
)
axes[1].set_xticks(
    [-108, -72, -36, 0, 36, 72, 108, 144, 180, 215]
)
axes[1].set_xlim(-108, 215)

fig.suptitle(
    "Two-Lead ECG Beat Segmentation",
    fontsize=10,
    fontweight="normal",
    y=0.99
)

fig.subplots_adjust(
    left=0.15,
    right=0.98,
    top=0.85,
    bottom=0.16
)

# ==================================================
# SAVE PNG AND PDF
# ==================================================
png_path = OUT_DIR / "Fig2_two_lead_beat_segmentation.png"
pdf_path = OUT_DIR / "Fig2_two_lead_beat_segmentation.pdf"

fig.savefig(png_path, dpi=600, bbox_inches="tight")
fig.savefig(pdf_path, bbox_inches="tight")
plt.close(fig)

print("\nFigure 2 generated successfully.")
print(f"MIT-BIH record: {record_id}")
print(f"Annotation sample: {beat_sample}")
print(f"Beat symbol: {symbol}")
print(f"Window indices: [{start}, {end})")
print("Samples per lead: 324")
print("Font: Times New Roman, 10 pt")
print(f"PNG: {png_path.resolve()}")
print(f"PDF: {pdf_path.resolve()}")
