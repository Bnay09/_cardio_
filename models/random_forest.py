"""Classical Random Forest builder matching `experiments/50_classical_twolead_controlled.py`."""

from sklearn.ensemble import RandomForestClassifier


def build_random_forest(
    weighted: bool = False, seed: int = 42, n_jobs: int = -1
) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=200,
        max_features="sqrt",
        min_samples_leaf=2,
        class_weight="balanced_subsample" if weighted else None,
        random_state=seed,
        n_jobs=n_jobs,
    )
