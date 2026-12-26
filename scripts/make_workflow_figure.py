"""Workflow diagram for the report (report/figures/workflow.png)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "report" / "figures" / "workflow.png"
fig, ax = plt.subplots(figsize=(7.2, 2.5))
ax.set_xlim(0, 15.2)
ax.set_ylim(0, 4.3)
ax.axis("off")

W, H = 4.4, 1.5
cols = [0.2, 5.4, 10.6]
y_top, y_bot = 2.6, 0.2


def box(x, y, title, body, color):
    ax.add_patch(FancyBboxPatch((x, y), W, H, boxstyle="round,pad=0.05,rounding_size=0.15",
                                fc=color, ec="#37474f", lw=1.0))
    ax.text(x + W / 2, y + H - 0.32, title, ha="center", va="center", fontsize=7.6, fontweight="bold")
    ax.text(x + W / 2, y + H / 2 - 0.28, body, ha="center", va="center", fontsize=6.6, linespacing=1.25)


def arrow(x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color="#37474f", lw=1.2))


box(cols[0], y_top, "1  Recording", "phyphox: accelerometer +\ngyroscope, 50 Hz, pocket phone", "#e3f2fd")
box(cols[1], y_top, "2  Preprocessing", "resample, 5 Hz low-pass,\ngravity direction $\\rightarrow$ thigh angle", "#e3f2fd")
box(cols[2], y_top, "3  Segmentation", "find_peaks on thigh angle\n(jumping jack: landing pairs)", "#e3f2fd")
box(cols[2], y_bot, "4  Classification", "CNN on 6x128 window (primary)\nRF on 8 features (baseline)\n$\\rightarrow$ clean / shallow / rushed", "#fff3e0")
box(cols[1], y_bot, "5  Counterfactual search", "DiCE on 6 controllable features,\nwithin feasible range\n(global or user calibration)", "#e8f5e9")
box(cols[0], y_bot, "6  Coaching sentence", "feature change + direction\n$\\rightarrow$ \"increase your range\nof motion\"", "#e8f5e9")

arrow(cols[0] + W + 0.05, y_top + H / 2, cols[1] - 0.05, y_top + H / 2)
arrow(cols[1] + W + 0.05, y_top + H / 2, cols[2] - 0.05, y_top + H / 2)
arrow(cols[2] + W / 2, y_top - 0.05, cols[2] + W / 2, y_bot + H + 0.05)
arrow(cols[2] - 0.05, y_bot + H / 2, cols[1] + W + 0.05, y_bot + H / 2)
arrow(cols[1] - 0.05, y_bot + H / 2, cols[0] + W + 0.05, y_bot + H / 2)
ax.text(cols[2] + W / 2 + 0.15, (y_top + y_bot + H) / 2, "per repetition", fontsize=6.4, va="center", style="italic")
ax.text(cols[1] + W + 0.38, y_bot + H / 2 + 0.22, "flawed", fontsize=6.0, ha="left", style="italic")
fig.savefig(OUT, dpi=220, bbox_inches="tight")
print("wrote", OUT)
