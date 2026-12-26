"""Interpretable per-rep features. Every one of these can be explained out loud.

| feature            | definition                                                        |
|--------------------|-------------------------------------------------------------------|
| range_of_motion    | bottom thigh angle minus the lower neighbouring baseline (deg)    |
| descent_duration   | start -> bottom (s)                                               |
| ascent_duration    | bottom -> end (s)                                                 |
| tempo_ratio        | descent / ascent                                                  |
| peak_velocity      | max rate of thigh-angle change while descending (deg/s)           |
| mean_jerk          | mean |d acc / dt| over the rep (m/s^3) - high when bouncing          |
| bottom_pause       | time spent within 5 % of range of motion of the bottom (s)        |
| rep_duration       | start -> end (s), context only                                    |
"""
from __future__ import annotations

import numpy as np

from .preprocess import Processed
from .segment import Rep

FEATURES = ["range_of_motion", "descent_duration", "ascent_duration", "tempo_ratio",
            "peak_velocity", "mean_jerk", "bottom_pause", "rep_duration"]

# Features the recourse model works in. tempo_ratio and rep_duration are *derived* from
# descent/ascent, so letting DiCE change them independently would produce impossible
# counterfactuals; they are left out of the recourse space (still used by the RF baseline).
RECOURSE_FEATURES = ["range_of_motion", "descent_duration", "ascent_duration",
                     "peak_velocity", "mean_jerk", "bottom_pause"]


def rep_features(proc: Processed, rep: Rep) -> dict[str, float]:
    fs = proc.fs
    a = proc.angle
    base = float(np.min(a[rep.lo: rep.hi + 1]))
    rom = float(a[rep.bottom] - base)
    descent = (rep.bottom - rep.start) / fs
    ascent = (rep.end - rep.bottom) / fs
    vel = np.gradient(a, 1.0 / fs)[rep.start: rep.bottom + 1]
    acc = proc.acc[rep.start: rep.end + 1]
    jerk = np.linalg.norm(np.diff(acc, axis=0), axis=1) * fs

    w = a[rep.start: rep.end + 1]
    b = rep.bottom - rep.start
    near = w >= w[b] - 0.05 * max(rom, 1e-6)
    l = r = b
    while l > 0 and near[l - 1]:
        l -= 1
    while r < len(w) - 1 and near[r + 1]:
        r += 1
    return {
        "range_of_motion": rom,
        "descent_duration": descent,
        "ascent_duration": ascent,
        "tempo_ratio": descent / max(ascent, 1.0 / fs),
        "peak_velocity": float(np.max(vel)) if len(vel) else 0.0,
        "mean_jerk": float(np.mean(jerk)) if len(jerk) else 0.0,
        "bottom_pause": (r - l) / fs,
        "rep_duration": (rep.end - rep.start) / fs,
    }
