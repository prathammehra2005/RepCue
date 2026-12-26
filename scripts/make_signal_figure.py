"""Figure for the report: the thigh-angle trace of REAL squats (one person) under the three conditions."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from repcue.dataset import analyse_signal  # noqa: E402
from repcue.io import load_recording  # noqa: E402

subject = sys.argv[1] if len(sys.argv) > 1 else "P03"
meta = pd.read_csv(ROOT / "data" / "meta" / "recordings.csv", skipinitialspace=True)
meta = meta[(meta.subject == subject) & (meta.exercise == "squat")]
fig, axs = plt.subplots(3, 1, figsize=(6.2, 4.2), sharey=True)
for ax, cond in zip(axs, ("clean", "shallow", "rushed")):
    row = meta[meta.condition == cond].iloc[0]
    t, X = load_recording(ROOT / "data" / "raw" / row.file)
    proc, reps, feats, _ = analyse_signal(t, X, "squat")
    ax.plot(proc.t, proc.angle, lw=1.1, color="#37474f")
    for r in reps:
        ax.axvspan(proc.t[r.start], proc.t[r.end], color="#ef6c00", alpha=0.15)
    ax.set_ylabel("angle (deg)", fontsize=8)
    ax.set_title(f"{cond}: {len(reps)} reps detected, mean range of motion "
                 f"{feats['range_of_motion'].mean():.0f} deg", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.spines[["top", "right"]].set_visible(False)
axs[-1].set_xlabel("time (s)", fontsize=8)
fig.tight_layout()
out = ROOT / "report" / "figures" / "signal_example.png"
fig.savefig(out, dpi=200)
print("wrote", out)
