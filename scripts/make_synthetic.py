"""Generate a SYNTHETIC dataset in exactly the real layout, for PIPELINE VALIDATION ONLY.

    python scripts/make_synthetic.py --out data/synthetic --subjects 6

Writes <out>/SYNTHETIC (a marker every downstream script checks and warns about),
<out>/raw/<subject>/<exercise>_<condition>_<set>.csv in phyphox's layout, and
<out>/meta/recordings.csv. NEVER put these files in data/raw and never report their numbers.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from repcue.io import write_phyphox_csv  # noqa: E402

G = 9.81
NATIVE_FS = 100.0
BASE_ROM = {"squat": 95.0, "lunge": 80.0, "jumping_jack": 20.0}


def rep_params(rng, ex, cond, subj):
    rom = BASE_ROM[ex] * subj["rom"]
    if ex == "jumping_jack":
        d = dict(clean=(0.35, 0.05, 0.35, 0.15), shallow=(0.33, 0.04, 0.33, 0.15),
                 rushed=(0.2, 0.0, 0.2, 0.05))[cond]
        f = dict(clean=1.0, shallow=0.5, rushed=0.9)[cond]
    else:
        d = dict(clean=(1.2, 0.35, 0.95, 0.6), shallow=(0.9, 0.25, 0.75, 0.6),
                 rushed=(0.45, 0.0, 0.45, 0.15))[cond]
        f = dict(clean=1.0, shallow=0.5, rushed=0.9)[cond]
    jit = lambda v: max(0.0, v * subj["tempo"] * rng.uniform(0.85, 1.15))  # noqa: E731
    return dict(rom=rom * f * rng.uniform(0.92, 1.08), descent=jit(d[0]), pause=jit(d[1]),
                ascent=jit(d[2]), rest=jit(d[3]), bounce=(cond == "rushed"))


def angle_trace(rng, ex, cond, subj, n_reps, fs):
    """``cond`` may be one condition or a list with one condition per rep."""
    conds = cond if isinstance(cond, list) else [cond] * n_reps
    parts = [np.zeros(int(2.5 * fs))]             # stand still at the start (protocol)
    for c in conds:
        p = rep_params(rng, ex, c, subj)
        u = lambda s: np.linspace(0, 1, max(2, int(s * fs)), endpoint=False)  # noqa: E731
        down = p["rom"] * (1 - np.cos(np.pi * u(p["descent"]))) / 2
        hold = np.full(int(p["pause"] * fs), p["rom"])
        if p["bounce"]:
            tb = np.arange(int(0.35 * fs)) / fs
            hold = p["rom"] - 0.08 * p["rom"] * np.sin(2 * np.pi * 3 * tb) * np.exp(-tb / 0.15)
        up = p["rom"] * (1 + np.cos(np.pi * u(p["ascent"]))) / 2
        parts += [down, hold, up, np.zeros(int(p["rest"] * fs))]
    parts.append(np.zeros(int(2.5 * fs)))
    return np.concatenate(parts)


def rot(axis, ang):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K


def imu(rng, theta_deg, ex, subj, fs):
    th = np.radians(theta_deg)
    dth = np.gradient(th, 1 / fs)
    ddth = np.gradient(dth, 1 / fs)
    axis = np.array([0, 0, 1.0]) if ex == "jumping_jack" else np.array([1.0, 0, 0])
    g0 = np.array([0, -G, 0])  # phone top pointing down
    acc = np.stack([rot(axis, -a) @ g0 for a in th])   # phone turns +theta -> gravity turns -theta
    if ex != "jumping_jack":                                       # (jacks: landings dominate instead)
        acc[:, 2] += 0.45 * ddth                                   # thigh tangential accel
    gyro = np.outer(dth, axis)
    if ex == "jumping_jack":                                       # landing impacts
        from scipy.signal import find_peaks
        active = np.nonzero(theta_deg > 1.0)[0]
        land = np.concatenate([find_peaks(theta_deg, prominence=3)[0],      # legs out
                               find_peaks(-theta_deg, prominence=3)[0],      # legs in (between reps)
                               [active[0], active[-1]]])                     # first push-off, last landing
        for k in land:
            acc[max(0, k - 2): k + 3, 1] += rng.normal(-6, 1)
    R = subj["R"]
    acc, gyro = acc @ R.T, gyro @ R.T
    acc += rng.normal(0, 0.15, acc.shape)
    gyro += rng.normal(0, 0.03, gyro.shape) + subj["gyro_bias"]
    return acc, gyro


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--subjects", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--plan", choices=["squat_conditions", "full"], default="squat_conditions",
                    help="squat_conditions mirrors the real recording protocol")
    a = ap.parse_args()
    out = Path(a.out)
    if out.resolve() == (Path(__file__).resolve().parents[1] / "data").resolve():
        sys.exit("Refusing to write synthetic data into data/ itself.")
    rng = np.random.default_rng(a.seed)
    (out / "meta").mkdir(parents=True, exist_ok=True)
    (out / "SYNTHETIC").write_text("Synthetic data for pipeline validation only. Do not report.\n")
    meta = []
    for si in range(a.subjects):
        sid = f"SYN{si + 1:02d}"
        subj = dict(rom=rng.uniform(0.85, 1.1), tempo=rng.uniform(0.85, 1.2),
                    R=rot(rng.normal(size=3), np.radians(rng.uniform(0, 12))),
                    gyro_bias=rng.normal(0, 0.01, 3))
        plan = [("squat", "calibration", 1, 5)]
        if a.plan == "full":
            plan += [(e, c, s, 10) for e in ("squat", "lunge", "jumping_jack")
                     for c in ("clean", "shallow", "rushed") for s in (1, 2)]
        else:   # the real protocol: squat under 3 conditions, lunge + jumping jack clean only, 1 set each
            plan += [("squat", c, 1, 10) for c in ("clean", "shallow", "rushed")]
            plan += [("lunge", "clean", 1, 10), ("jumping_jack", "clean", 1, 10)]
        for ex, cond, set_no, n in plan:
            c = "clean" if cond == "calibration" else cond
            theta = angle_trace(rng, ex, c, subj, n, NATIVE_FS)
            acc, gyro = imu(rng, theta, ex, subj, NATIVE_FS)
            t = np.arange(len(theta)) / NATIVE_FS
            tg = t + rng.uniform(0, 0.004)                         # sensors not perfectly aligned
            write_phyphox_csv(out / "raw" / sid / f"{ex}_{cond}_{set_no}.csv", t, acc, tg, gyro)
            meta.append(dict(subject=sid, exercise=ex, condition=cond, set=set_no,
                             manual_rep_count=n, notes="synthetic"))
        print(f"  {sid}: {len(plan)} recordings")
    pd.DataFrame(meta).to_csv(out / "meta" / "recordings.csv", index=False)

    # a mixed demo set (clean, shallow, clean, shallow, clean) from an unseen "subject"
    subj = dict(rom=1.0, tempo=1.0, R=rot([1, 1, 0], np.radians(5)), gyro_bias=np.zeros(3))
    theta = angle_trace(rng, "squat", ["clean", "shallow", "clean", "shallow", "clean"], subj, 5, NATIVE_FS)
    acc, gyro = imu(rng, theta, "squat", subj, NATIVE_FS)
    t = np.arange(len(theta)) / NATIVE_FS
    demo = Path(__file__).resolve().parents[1] / "data" / "demo" / "SYNTHETIC_demo_5_squats.csv"
    write_phyphox_csv(demo, t, acc, t, gyro)
    print(f"Synthetic dataset written to {out} (PIPELINE VALIDATION ONLY); demo file {demo.name}")


if __name__ == "__main__":
    main()
