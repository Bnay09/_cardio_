"""Synthetic split generator strictly for CI/smoke-testing without MIT-BIH."""

from __future__ import annotations

import numpy as np


def get_splits(seed: int = 42) -> dict[str, dict]:
    rng = np.random.default_rng(seed)

    def _mk(n: int, recs: list[str], probs: list[float]) -> dict:
        y = rng.choice([0, 1, 2], size=n, p=probs).astype(np.int64)
        y[:3] = [0, 1, 2]
        X = rng.standard_normal((n, 2, 324)).astype(np.float32) * 0.25
        t = np.linspace(0, 1, 324, dtype=np.float32)
        qrs_n = np.exp(-((t - 0.33) / 0.025) ** 2)
        qrs_v = np.exp(-((t - 0.33) / 0.075) ** 2)
        for i in range(n):
            if y[i] == 0:
                X[i, 0] += qrs_n
            elif y[i] == 1:
                X[i, 0] += qrs_n - 0.3 * np.exp(-((t - 0.18) / 0.03) ** 2)
            else:
                X[i, 0] += 1.3 * qrs_v
                X[i, 1] += 0.7 * qrs_v
        rids = rng.choice(recs, size=n).astype("U3")
        samples = np.arange(n, dtype=np.int64) * 280 + 400
        return {"X": X, "y": y, "record_id": rids, "sample_index": samples}

    return {
        "train": _mk(140, ["101", "106", "108"], [0.80, 0.07, 0.13]),
        "validation": _mk(70, ["201", "209"], [0.78, 0.09, 0.13]),
        "test": _mk(90, ["105", "200", "232"], [0.80, 0.08, 0.12]),
    }
