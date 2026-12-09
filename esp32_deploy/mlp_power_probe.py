"""Quick MLP-only class-weight comparison (CPU sklearn; no torch import)."""
import sys
from pathlib import Path
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import f1_score, confusion_matrix

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "esp32_com6_kit"))
import export_weights as ew


def weights(y, nc, power):
    c = np.bincount(y, minlength=nc).astype(float)
    w = (c.sum() / (nc * c)) ** power
    return (w / w.mean()).astype(np.float32)


def forward(X, clf):
    W1 = clf.coefs_[0].T; b1 = clf.intercepts_[0]
    W2 = clf.coefs_[1].T; b2 = clf.intercepts_[1]
    W3 = clf.coefs_[2].T; b3 = clf.intercepts_[2]
    h1 = np.maximum(X @ W1.T + b1, 0)
    h2 = np.maximum(h1 @ W2.T + b2, 0)
    return h2 @ W3.T + b3


def tune(logits, y, nc):
    off = np.zeros(nc, np.float32)
    best = f1_score(y, (logits + off).argmax(1), average="macro")
    for _ in range(3):
        improved = False
        for c in range(nc):
            base = off[c]
            for g in np.arange(-4, 4.01, 0.25):
                off[c] = g
                f = f1_score(y, (logits + off).argmax(1), average="macro")
                if f > best + 1e-6:
                    best, base, improved = f, g, True
            off[c] = base
        if not improved:
            break
    return off, best


tr, va, te = ew.load_npz_splits(ROOT / "outputs/datasets/resnet18_mlii_v1")
Ftr = tr["X"].reshape(len(tr["X"]), -1)
Fva = va["X"].reshape(len(va["X"]), -1)
Fte = te["X"].reshape(len(te["X"]), -1)
med, mean, inv = ew.fit_mlp_preprocess(Ftr)
Str = ew.mlp_preprocess(Ftr, med, mean, inv)
Sva = ew.mlp_preprocess(Fva, med, mean, inv)
Ste = ew.mlp_preprocess(Fte, med, mean, inv)

for power in [0.75, 1.0]:
    cw = weights(tr["y"], 3, power)
    clf = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=200, batch_size=256,
                        alpha=1e-4, learning_rate_init=1e-3, random_state=42,
                        early_stopping=True, n_iter_no_change=12, validation_fraction=0.1)
    clf.fit(Str, tr["y"], sample_weight=cw[tr["y"]])
    off, vmf = tune(forward(Sva, clf), va["y"], 3)
    clf.intercepts_[-1] = (clf.intercepts_[-1] + off).astype(np.float64)
    p = clf.predict(Ste)
    y = te["y"]
    cm = confusion_matrix(y, p, labels=[0, 1, 2])
    rec = [100 * cm[i, i] / cm[i].sum() for i in range(3)]
    print(f"power={power} weights={cw.tolist()} valMF1={vmf*100:.2f} "
          f"testAcc={100*(p==y).mean():.2f} testMF1={100*f1_score(y,p,average='macro'):.2f} "
          f"recall={[round(r,2) for r in rec]} off={off.tolist()}")
