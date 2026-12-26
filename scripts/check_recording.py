"""Run this RIGHT AFTER each recording session to catch bad files the same day.

    python scripts/check_recording.py data/raw/P01/squat_clean_1.csv --exercise squat --expected 10

Prints duration / detected reps / mean ROM and saves a PNG of the thigh angle with reps marked.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from repcue.dataset import analyse_signal  # noqa: E402
from repcue.io import load_recording  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("files", nargs="+")
ap.add_argument("--exercise", default="squat", choices=["squat", "lunge", "jumping_jack"])
ap.add_argument("--expected", type=int)
a = ap.parse_args()
for f in a.files:
    try:
        t, X = load_recording(f)
        proc, reps, feats, _ = analyse_signal(t, X, a.exercise)
    except Exception as e:
        print(f"[FAIL] {f}: {e}")
        continue
    flag = "" if a.expected is None or a.expected == len(reps) else f"   <-- expected {a.expected}!"
    rom = feats["range_of_motion"].mean() if len(feats) else float("nan")
    print(f"[ok] {f}: {t[-1]:.1f} s, {len(reps)} reps, mean ROM {rom:.0f} deg{flag}")
    fig, ax = plt.subplots(figsize=(9, 2.6))
    ax.plot(proc.t, proc.angle, lw=1)
    for i, r in enumerate(reps):
        ax.axvspan(proc.t[r.start], proc.t[r.end], alpha=0.15, color="C1")
        ax.text(proc.t[r.bottom], proc.angle[r.bottom], str(i + 1), ha="center", va="bottom", fontsize=8)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("thigh angle (deg)")
    ax.set_title(Path(f).name)
    fig.tight_layout()
    out_dir = Path(__file__).resolve().parents[1] / "results" / "checks"   # never write into data/raw
    out_dir.mkdir(parents=True, exist_ok=True)
    png = out_dir / f"{Path(f).resolve().parent.name}_{Path(f).stem}.png"
    fig.savefig(png, dpi=120)
    plt.close(fig)

