"""End-to-end inference used by the demo: recording -> reps -> CNN verdict -> coaching.

Train the deployable models on ALL processed subjects with
    python -m repcue.pipeline --root data --models models
"""
from __future__ import annotations

import argparse
import json
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .dataset import CONDITIONS, EXERCISES, QUALITY_EXERCISE, analyse_signal, load_processed
from .features import FEATURES
from .io import load_recording
from .models.cnn import CNNClassifier
from .recourse import RecourseEngine, reference


@dataclass
class Artifacts:
    cnn_exercise: CNNClassifier
    cnn_quality: CNNClassifier
    engines: dict
    info: dict

    def save(self, d: Path):
        d = Path(d)
        d.mkdir(parents=True, exist_ok=True)
        self.cnn_exercise.save(d / "cnn_exercise.pt")
        self.cnn_quality.save(d / "cnn_quality.pt")
        with open(d / "recourse.pkl", "wb") as f:
            pickle.dump(self.engines, f)
        (d / "info.json").write_text(json.dumps(self.info, indent=2))

    @classmethod
    def load(cls, d: Path) -> "Artifacts":
        d = Path(d)
        with open(d / "recourse.pkl", "rb") as f:
            engines = pickle.load(f)
        return cls(CNNClassifier.load(d / "cnn_exercise.pt"), CNNClassifier.load(d / "cnn_quality.pt"),
                   engines, json.loads((d / "info.json").read_text()))


def train_artifacts(root: Path, seed: int = 0, fast: bool = False) -> Artifacts:
    df, X = load_processed(root)
    kw = dict(epochs=25, patience=5) if fast else {}
    ex = (df["condition"] != "calibration").to_numpy()
    q = (df["condition"].isin(CONDITIONS) & (df["exercise"] == QUALITY_EXERCISE)).to_numpy()
    cnn_ex = CNNClassifier(seed=seed, **kw).fit(X[ex], df.loc[ex, "exercise"].to_numpy())
    cnn_q = CNNClassifier(seed=seed, **kw).fit(X[q], df.loc[q, "condition"].to_numpy())
    engines = {}
    for e in EXERCISES:   # recourse needs flawed examples, so only exercises that have them
        try:
            engines[e] = RecourseEngine(df, e, seed)
        except ValueError:
            pass
    info = dict(synthetic=(Path(root) / "SYNTHETIC").is_file(), subjects=int(df["subject"].nunique()),
                reps=int(len(df)), root=str(root))
    return Artifacts(cnn_ex, cnn_q, engines, info)


def calibration_reference(src):
    t, X = load_recording(src)
    _, _, feats, _ = analyse_signal(t, X, "squat")
    if len(feats) < 3:
        raise ValueError(f"Only {len(feats)} calibration reps detected (need >= 3).")
    return reference(feats)


def analyse(src, art: Artifacts, exercise: str | None = None, calib=None, method: str = "dice"):
    """Returns (proc, reps, table, exercise_used)."""
    t, X = load_recording(src)
    guess = exercise or "squat"
    proc, reps, feats, W = analyse_signal(t, X, guess)
    if exercise is None and len(reps):
        votes = art.cnn_exercise.predict(W)
        vals, cnt = np.unique(votes, return_counts=True)
        guess = str(vals[cnt.argmax()])
        if guess != "squat":
            proc, reps, feats, W = analyse_signal(t, X, guess)
    if not len(reps):
        return proc, reps, pd.DataFrame(), guess
    if guess != QUALITY_EXERCISE:   # the quality model is trained on squats only
        rows = [{"rep": i + 1, "start_s": round(proc.t[r.start], 2), "end_s": round(proc.t[r.end], 2),
                 "verdict": "not assessed", "confidence": 1.0,
                 **{k: float(feats.iloc[i][k]) for k in FEATURES}, "advice": "",
                 "note": f"rep quality is only assessed for {QUALITY_EXERCISE}s"}
                for i, r in enumerate(reps)]
        return proc, reps, pd.DataFrame(rows), guess
    proba = art.cnn_quality.predict_proba(W)
    verdict = art.cnn_quality.classes_[proba.argmax(1)]
    eng = art.engines.get(guess)
    exm, rng = (calib if (calib is not None and guess == "squat") else (None, None))
    rows = []
    for i, (r, v, p) in enumerate(zip(reps, verdict, proba)):
        f = feats.iloc[i]
        advice, note = "", ""
        if v != "clean" and eng is not None:
            a = eng.explain(f, exm, rng, method)
            advice = " ".join(a.sentences)
            if a.method == "fallback":
                note = "CNN flagged, feature model disagreed — advice from largest gap to exemplar"
        rows.append({"rep": i + 1, "start_s": round(proc.t[r.start], 2), "end_s": round(proc.t[r.end], 2),
                     "verdict": v, "confidence": float(p.max()),
                     **{k: float(f[k]) for k in FEATURES}, "advice": advice, "note": note})
    return proc, reps, pd.DataFrame(rows), guess


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Train deployable demo models on all subjects")
    ap.add_argument("--root", default="data")
    ap.add_argument("--models", default="models")
    ap.add_argument("--fast", action="store_true")
    a = ap.parse_args()
    art = train_artifacts(Path(a.root), fast=a.fast)
    art.save(Path(a.models))
    print(f"Saved models to {a.models}: {art.info}")
