"""Build the rep-level feature table and the fixed-length raw windows.

Outputs (in ``<root>/processed``):
  reps.csv     one row per rep: subject, exercise, condition, set, rep_idx, indices, features
  windows.npy  float32 (n_reps, 6, T), row-aligned with reps.csv (NOT normalised —
               z-scoring happens inside each training fold)
  counts.csv   detected vs manual rep count per recording
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .features import FEATURES, rep_features
from .io import find_recording, load_recording
from .preprocess import Processed, preprocess, rest_referenced
from .segment import Rep, segment

EXERCISES = ["squat", "lunge", "jumping_jack"]
CONDITIONS = ["clean", "shallow", "rushed"]   # quality labels; "calibration" = extra clean squats
QUALITY_CODE = {c: i for i, c in enumerate(CONDITIONS)}
T = 128
# Only squats are recorded under all three conditions; lunge and jumping_jack are clean-only
# (used for exercise recognition and rep counting).
QUALITY_EXERCISE = "squat"


def rep_windows(proc: Processed, reps: list[Rep], T: int = T) -> np.ndarray:
    six = proc.six
    out = np.zeros((len(reps), 6, T), np.float32)
    dst = np.linspace(0.0, 1.0, T)
    for i, r in enumerate(reps):
        seg = six[r.start: r.end + 1]
        src = np.linspace(0.0, 1.0, len(seg))
        out[i] = np.stack([np.interp(dst, src, seg[:, c]) for c in range(6)])
    return out


def analyse_signal(t, X, exercise: str):
    proc = preprocess(t, X)
    reps = segment(proc, exercise)
    if exercise in ("squat", "lunge"):   # jumping-jack reps are landing-to-landing, not rest-to-rest
        proc = rest_referenced(proc, reps)
    feats = pd.DataFrame([rep_features(proc, r) for r in reps], columns=FEATURES)
    return proc, reps, feats, rep_windows(proc, reps)


def build_dataset(root: Path, verbose: bool = True):
    root = Path(root)
    meta = pd.read_csv(root / "meta" / "recordings.csv", skipinitialspace=True)
    meta["subject"] = meta["subject"].astype(str).str.strip()
    for c in ("exercise", "condition"):   # tolerate typos like "clean " by hand-editing
        meta[c] = meta[c].astype(str).str.strip().str.lower()
    rows, windows, counts = [], [], []
    for m in meta.itertuples(index=False):
        rec = m._asdict()
        path = None
        if isinstance(rec.get("file"), str) and rec["file"].strip():
            path = root / "raw" / rec["file"]
        if path is None or not path.exists():
            path = find_recording(root / "raw", rec["subject"], rec["exercise"], rec["condition"], rec["set"])
        if path is None:
            print(f"  [missing] {rec['subject']} {rec['exercise']} {rec['condition']} set {rec['set']}")
            continue
        try:
            t, X = load_recording(path)
            seg_ex = "squat" if rec["condition"] == "calibration" else rec["exercise"]
            _, reps, feats, W = analyse_signal(t, X, seg_ex)
        except Exception as e:  # keep going; report the bad file
            print(f"  [error] {path}: {e}")
            continue
        manual = rec.get("manual_rep_count")
        counts.append(dict(subject=rec["subject"], exercise=rec["exercise"], condition=rec["condition"],
                           set=rec["set"], manual=manual, detected=len(reps), file=str(path),
                           notes=rec.get("notes")))
        for i, (r, f) in enumerate(zip(reps, feats.to_dict("records"))):
            rows.append(dict(subject=str(rec["subject"]), exercise=rec["exercise"],
                             condition=rec["condition"], set=rec["set"], rep_idx=i,
                             start=r.start, bottom=r.bottom, end=r.end, **f))
        windows.append(W)
        if verbose:
            print(f"  {path.relative_to(root)}: {len(reps)} reps (manual {manual})")
    df = pd.DataFrame(rows)
    X = np.concatenate(windows) if windows else np.zeros((0, 6, T), np.float32)
    out = root / "processed"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "reps.csv", index=False)
    np.save(out / "windows.npy", X)
    pd.DataFrame(counts).to_csv(out / "counts.csv", index=False)
    print(f"Saved {len(df)} reps from {len(counts)} recordings to {out}")
    return df, X


def load_processed(root: Path):
    root = Path(root)
    df = pd.read_csv(root / "processed" / "reps.csv", dtype={"subject": str})
    X = np.load(root / "processed" / "windows.npy")
    assert len(df) == len(X), "reps.csv and windows.npy are out of sync - rebuild the dataset"
    return df, X


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Build processed rep tables from data/raw + data/meta")
    ap.add_argument("--root", default="data")
    build_dataset(Path(ap.parse_args().root))
