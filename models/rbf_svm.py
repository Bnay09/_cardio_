"""Classical RBF-SVM builder matching `experiments/50_classical_twolead_controlled.py`."""

from sklearn.svm import SVC


def build_rbf_svm(
    weighted: bool = False, cache_size: int = 1000, seed: int = 42
) -> SVC:
    return SVC(
        kernel="rbf",
        C=1.0,
        gamma="scale",
        class_weight="balanced" if weighted else None,
        cache_size=cache_size,
        random_state=seed,
    )
