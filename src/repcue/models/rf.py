"""Classical, interpretable BASELINE: Random Forest on the hand-crafted features."""
from sklearn.ensemble import RandomForestClassifier


def make_rf(seed: int = 0) -> RandomForestClassifier:
    return RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                  random_state=seed, n_jobs=-1)
