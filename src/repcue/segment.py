"""Rep segmentation on the thigh-angle signal with ``scipy.signal.find_peaks``.

A rep's *bottom* is a peak of the thigh angle (thigh furthest from vertical).
Its start/end are where the angle crosses 10 % of the way from the standing baseline
to that peak, so standing rests between reps are not counted as descent/ascent time.

The parameters in ``PARAMS`` are tuned on a few subjects and then FROZEN for the
whole evaluation (record any change in the report).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import find_peaks

from .preprocess import Processed


@dataclass(frozen=True)
class SegParams:
    signal: str = "angle"          # attribute of Processed to segment on
    min_spacing_s: float = 0.8     # minimum time between two bottoms
    rel_prominence: float = 0.3    # fraction of the recording's 5-95 % span
    min_prominence: float = 8.0    # absolute floor (degrees for "angle")
    max_rep_s: float = 6.0         # longest plausible rep
    edge_frac: float = 0.10        # start/end threshold between baseline and bottom
    min_return: float = 0.5        # descent and ascent must each cover >= 50 % of the other


# Jumping jacks: the thigh *abducts* (moves sideways) ~15-25 degrees, one cycle per rep,
# which is cleaner than |acc| (that has two landings per rep). Verify on real data.
PARAMS = {
    "squat": SegParams(),
    "lunge": SegParams(),
    "jumping_jack": SegParams(min_spacing_s=0.4, min_prominence=4.0, max_rep_s=3.0),
}


@dataclass(frozen=True)
class Rep:
    start: int    # first sample of the rep
    bottom: int   # deepest point
    end: int      # last sample
    lo: int       # previous baseline (local minimum) used for range of motion
    hi: int       # next baseline


def segment_jumping_jack(proc: Processed, rel_prominence: float = 0.25,
                         min_landing_gap_s: float = 0.25) -> list[Rep]:
    """Jumping jacks: ONE rep = TWO landings (legs out, legs in).

    The thigh-angle trace has no clean single peak per rep (it is double-humped and its
    shape changes with speed), but the landing impacts in |movement acceleration| are
    regular. We estimate the landing rate from the spectrum, detect landings with
    ``find_peaks`` and group them in pairs: a rep spans landing 2k -> landing 2k+2.
    """
    fs = proc.fs
    s = np.asarray(proc.acc_mag, float)
    span = np.percentile(s, 95) - np.percentile(s, 5)
    # Two landings cannot be closer than ~0.25 s even in the fastest jacks (a rep is >= ~0.5 s).
    # A fixed spacing is more reliable than one estimated from the spectrum, which locked onto
    # the wrong harmonic for fast sets. Values 0.22-0.28 s gave identical counts on our files.
    pk, _ = find_peaks(s, distance=max(1, int(min_landing_gap_s * fs)), prominence=rel_prominence * span)
    reps = []
    for k in range(0, len(pk) - 2, 2):
        st, en = int(pk[k]), int(pk[k + 2])
        if (en - st) / fs > 3.0:           # a long gap = a pause, not a rep
            continue
        w = proc.angle[st: en + 1]
        reps.append(Rep(st, st + int(np.argmax(w)), en, st, en))
    return reps


def segment(proc: Processed, exercise: str, params: SegParams | None = None) -> list[Rep]:
    if exercise == "jumping_jack" and params is None:
        return segment_jumping_jack(proc)
    p = params or PARAMS[exercise]
    s = np.asarray(getattr(proc, p.signal), float)
    fs = proc.fs
    span = np.percentile(s, 95) - np.percentile(s, 5)
    prom = max(p.rel_prominence * span, p.min_prominence)
    peaks, _ = find_peaks(s, distance=max(1, int(p.min_spacing_s * fs)), prominence=prom)
    if len(peaks) == 0:
        return []
    half = int(p.max_rep_s * fs / 2)
    bounds = [max(0, peaks[0] - half) + int(np.argmin(s[max(0, peaks[0] - half): peaks[0] + 1]))]
    for a, b in zip(peaks[:-1], peaks[1:]):
        bounds.append(a + int(np.argmin(s[a: b + 1])))
    bounds.append(peaks[-1] + int(np.argmin(s[peaks[-1]: min(len(s), peaks[-1] + half + 1)])))

    reps = []
    for i, pk in enumerate(peaks):
        lo, hi = bounds[i], bounds[i + 1]
        top = s[pk]
        rise, fall = top - s[lo], top - s[hi]
        # rep cut off by the start/end of the recording
        if rise < 0.5 * prom or fall < 0.5 * prom:
            continue
        # a real rep goes down AND comes back up: each side must cover at least half of the
        # other. Rejects e.g. taking the phone out of the pocket at the end of a set.
        if min(rise, fall) < p.min_return * max(rise, fall):
            continue
        thr_l = s[lo] + p.edge_frac * (top - s[lo])
        thr_r = s[hi] + p.edge_frac * (top - s[hi])
        st = lo + int(np.nonzero(s[lo: pk + 1] <= thr_l)[0][-1])
        en = pk + int(np.nonzero(s[pk: hi + 1] <= thr_r)[0][0])
        if pk - st >= 2 and en - pk >= 2:
            reps.append(Rep(st, int(pk), en, lo, hi))
    return reps
