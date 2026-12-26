"""Filtering, gravity/movement split and the thigh-angle signal.

Thigh angle
-----------
With the phone in the front trouser pocket the phone rotates with the thigh, so the
direction of gravity *in the phone's frame* tells us how far the thigh has rotated away
from standing. We measure the angle between the current gravity direction and the
gravity direction while standing. This is independent of exactly how the phone sits in
the pocket (no assumption about which phone axis is "along the thigh").

Note on cut-offs: a 0.3 Hz low-pass (used for the gravity/movement split) is too slow to
follow a 2-3 s squat, so the angle's gravity direction comes from a gyro + accelerometer
complementary filter instead (``use_gyro_tilt=False`` falls back to a 2 Hz low-pass of
the accelerometer, which is corrupted by jumping-jack landings).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, filtfilt

from .io import FS


def lowpass(x: np.ndarray, cutoff: float, fs: float = FS, order: int = 4) -> np.ndarray:
    b, a = butter(order, cutoff / (fs / 2.0))
    return filtfilt(b, a, x, axis=0)


@dataclass
class Processed:
    fs: float
    t: np.ndarray
    acc: np.ndarray       # (N, 3) low-passed acceleration incl. gravity, m/s^2
    gyro: np.ndarray      # (N, 3) low-passed angular velocity, rad/s
    gravity: np.ndarray   # (N, 3) very-low-passed acceleration
    movement: np.ndarray  # (N, 3) acc - gravity
    angle: np.ndarray     # (N,) thigh angle relative to standing, degrees
    acc_mag: np.ndarray   # (N,) |movement|, m/s^2
    gyro_mag: np.ndarray  # (N,) |gyro|, deg/s
    tilt: np.ndarray | None = None  # (N, 3) unit gravity direction in the phone frame

    @property
    def six(self) -> np.ndarray:
        """(N, 6) filtered acc + gyro — the CNN's input channels."""
        return np.hstack([self.acc, self.gyro])


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def longest_still_direction(u: np.ndarray, gyro: np.ndarray, fs: float,
                            min_len_s: float = 1.0, thr: float = 0.15) -> np.ndarray | None:
    """Gravity direction during the longest stretch where the thigh is not rotating.

    Protocol: stand still ~2 s before and after the set. This is far more reliable than
    "the first second", which is often the phone still being pocketed. Returns None if
    no still stretch of at least ``min_len_s`` exists.
    """
    still = lowpass(np.linalg.norm(gyro, axis=1), 1.0, fs) < thr
    best, i = (0, 0), 0
    while i < len(still):
        if still[i]:
            j = i
            while j < len(still) and still[j]:
                j += 1
            if j - i > best[1] - best[0]:
                best = (i, j)
            i = j
        else:
            i += 1
    a, b = best
    if (b - a) < min_len_s * fs:
        return None
    pad = int(0.2 * fs)
    return _unit(np.median(u[a + pad: b - pad], axis=0))


def standing_direction(u: np.ndarray, fs: float, standing_s: float = 1.0,
                       gyro: np.ndarray | None = None) -> np.ndarray:
    """Gravity direction while standing.

    Preferred: the longest still stretch (see ``longest_still_direction``).
    Fallback: median over the first ``standing_s`` seconds, then refined with the 10 % of
    frames closest to that direction.
    """
    if gyro is not None:
        d = longest_still_direction(u, gyro, fs)
        if d is not None:
            return d
    ref = _unit(np.median(u[: max(1, int(standing_s * fs))], axis=0))
    ang = np.arccos(np.clip(u @ ref, -1, 1))
    close = ang <= np.percentile(ang, 10)
    return _unit(np.median(u[close], axis=0))


def complementary_tilt(acc: np.ndarray, gyro: np.ndarray, fs: float, tau: float = 1.0,
                       gyro_sign: float = 1.0) -> np.ndarray:
    """Gravity direction in the phone frame from a complementary filter.

    A world-fixed vector seen from a rotating phone obeys dg/dt = -omega x g, so the gyro
    predicts how gravity moves; the accelerometer direction slowly corrects drift
    (time constant ``tau``). Short spikes such as jumping-jack landings barely affect it.
    """
    dt = 1.0 / fs
    u = _unit(acc)
    # Android and iOS report gyro and accelerometer in the same right-handed device frame,
    # so the sign is fixed by physics. (A data-driven sign test is NOT reliable: in fast reps
    # the tangential acceleration is correlated with the motion and biases it.)
    sign = gyro_sign
    alpha = dt / (tau + dt)
    g = np.empty_like(u)
    g[0] = u[0]
    for i in range(1, len(u)):
        pred = g[i - 1] - dt * sign * np.cross(gyro[i - 1], g[i - 1])
        v = (1 - alpha) * pred + alpha * u[i]
        g[i] = v / np.linalg.norm(v)
    return g


def preprocess(t: np.ndarray, X: np.ndarray, fs: float = FS, trim_s: float = 1.0,
               cutoff: float = 5.0, gravity_cutoff: float = 0.3, tilt_cutoff: float = 2.0,
               standing_s: float = 1.0, use_gyro_tilt: bool = True,
               angle_mode: str = "axis") -> Processed:
    n_trim = int(round(trim_s * fs))
    if len(X) < 2 * n_trim + int(3 * fs):
        raise ValueError("Recording is too short (need a few seconds after trimming).")
    acc_raw, gyro_raw = X[:, :3], X[:, 3:6]
    # filter the full recording first, then trim, so filter edge effects are cut away
    acc = lowpass(acc_raw, cutoff, fs)
    gyro = lowpass(gyro_raw, cutoff, fs)
    gravity = lowpass(acc_raw, gravity_cutoff, fs, order=2)
    tilt = (complementary_tilt(acc, gyro, fs) if use_gyro_tilt
            else lowpass(acc_raw, tilt_cutoff, fs))
    sl = slice(n_trim, len(X) - n_trim)
    acc, gyro, gravity, tilt, t = acc[sl], gyro[sl], gravity[sl], tilt[sl], t[sl] - t[sl][0]

    u = _unit(tilt)
    if angle_mode == "axis":
        # Protocol: phone top pointing down, so when standing, gravity lies along the phone's
        # long axis. Thigh angle = angle between gravity and that axis (the axis most aligned
        # with gravity over the recording). No "standing" reference has to be estimated, so
        # pocketing / unpocketing at the edges cannot corrupt it.
        med = np.median(u, axis=0)
        k = int(np.argmax(np.abs(med)))
        angle = np.degrees(np.arccos(np.clip(np.sign(med[k]) * u[:, k], -1, 1)))
    else:
        ref = standing_direction(u, fs, standing_s, gyro)
        angle = np.degrees(np.arccos(np.clip(u @ ref, -1, 1)))
    movement = acc - gravity
    return Processed(fs=fs, t=t, acc=acc, gyro=gyro, gravity=gravity, movement=movement,
                     angle=angle, acc_mag=np.linalg.norm(movement, axis=1),
                     gyro_mag=np.degrees(np.linalg.norm(gyro, axis=1)), tilt=u)


def rest_referenced(proc: Processed, reps) -> Processed:
    """Thigh angle measured from the rest posture BETWEEN reps (the baselines found by segmentation).

    The long-axis angle used for segmentation is robust, but it under-reads range of motion when
    the phone sits tilted in the pocket, and the tilt changes from recording to recording. The
    angle between gravity directions in the phone frame is the true thigh rotation, so features
    (range of motion, velocities) are computed from it. Segmentation itself is unchanged.
    """
    import dataclasses
    if proc.tilt is None or not reps:
        return proc
    base = np.array([i for r in reps for i in (r.lo, r.hi)])
    ref = _unit(np.median(proc.tilt[base], axis=0))
    ang = np.degrees(np.arccos(np.clip(proc.tilt @ ref, -1, 1)))
    return dataclasses.replace(proc, angle=ang)
