"""Load phyphox exports into one evenly sampled 6-channel array.

Accepted inputs (path or a file-like object such as a Streamlit upload):
  * a single CSV in which every sensor has its own time column
    (``Time (s), Acceleration x ..., Time (s), Gyroscope x ...``),
  * a phyphox ``.zip`` export (one CSV per sensor, e.g. Accelerometer.csv + Gyroscope.csv),
  * a folder containing those CSVs.

All three phyphox CSV dialects are handled (comma / tab / semicolon with decimal comma).
"""
from __future__ import annotations

import io as _stdio
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

FS = 50.0
CHANNELS = ["acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z"]


def _zip_members(z: zipfile.ZipFile) -> list[bytes]:
    return [z.read(n) for n in z.namelist()
            if n.lower().endswith(".csv") and "__macosx" not in n.lower()]


def _read_raw(src) -> list[bytes]:
    if hasattr(src, "read"):
        if hasattr(src, "seek"):
            src.seek(0)  # Streamlit re-runs re-use the same upload object
        data = src.read()
        if isinstance(data, str):
            data = data.encode("utf-8")
        if data[:2] == b"PK":
            return _zip_members(zipfile.ZipFile(_stdio.BytesIO(data)))
        return [data]
    p = Path(src)
    if p.is_dir():
        return [f.read_bytes() for f in sorted(p.rglob("*.csv"))]
    if p.suffix.lower() == ".zip":
        with zipfile.ZipFile(p) as z:
            return _zip_members(z)
    return [p.read_bytes()]


def _parse(raw: bytes) -> pd.DataFrame:
    text = raw.decode("utf-8-sig", errors="replace")
    first = text.splitlines()[0] if text.strip() else ""
    if "\t" in first:
        sep = "\t"
    elif first.count(";") > first.count(","):
        sep = ";"
    else:
        sep = ","
    decimal = "," if sep != "," and re.search(r"\d,\d", text[:4000]) else "."
    return pd.read_csv(_stdio.StringIO(text), sep=sep, decimal=decimal)


def _split_sensors(df: pd.DataFrame) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """phyphox writes each sensor's time column right before its value columns."""
    groups, cur = [], None
    for c in df.columns:
        if str(c).strip().lower().startswith("time"):
            cur = {"t": c, "cols": []}
            groups.append(cur)
        elif cur is not None:
            cur["cols"].append(c)
    out = {}
    for g in groups:
        names = " ".join(map(str, g["cols"])).lower()
        if "linear" in names:
            raise ValueError("This file contains *linear* acceleration (gravity removed). "
                             "RepCue needs 'Acceleration with g' to measure thigh angle.")
        if "gyro" in names or "rad/s" in names:
            kind = "gyro"
        elif "acc" in names or "m/s" in names:
            kind = "acc"
        else:
            continue
        axes = []
        for ax in "xyz":
            match = [c for c in g["cols"] if re.search(rf"(^|[\s_]){ax}([\s_(]|$)", str(c).lower())]
            if not match:
                break
            axes.append(match[0])
        if len(axes) == 3:
            block = df[[g["t"], *axes]].apply(pd.to_numeric, errors="coerce").dropna()
            t = block.iloc[:, 0].to_numpy(float)
            order = np.argsort(t, kind="stable")
            t, v = t[order], block.iloc[:, 1:].to_numpy(float)[order]
            keep = np.concatenate([[True], np.diff(t) > 0])
            out[kind] = (t[keep], v[keep])
    return out


def load_recording(src, fs: float = FS) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(t, X)``: time in seconds from 0 and ``X`` of shape (N, 6) =
    accelerometer xyz (m/s^2, incl. gravity) + gyroscope xyz (rad/s), resampled to ``fs``."""
    sensors: dict = {}
    for raw in _read_raw(src):
        try:
            df = _parse(raw)
        except Exception:  # phyphox zips also hold meta CSVs we don't need
            continue
        sensors.update(_split_sensors(df))
    missing = {"acc", "gyro"} - set(sensors)
    if missing:
        raise ValueError(f"Could not find {sorted(missing)} columns in the export "
                         f"(found {sorted(sensors) or 'nothing'}). Record accelerometer AND gyroscope.")
    ta, A = sensors["acc"]
    tg, G = sensors["gyro"]
    t0, t1 = max(ta[0], tg[0]), min(ta[-1], tg[-1])
    if t1 - t0 < 3:
        raise ValueError("Accelerometer and gyroscope overlap for less than 3 s.")
    t = np.arange(t0, t1, 1.0 / fs)
    X = np.column_stack([np.interp(t, ta, A[:, i]) for i in range(3)]
                        + [np.interp(t, tg, G[:, i]) for i in range(3)])
    return t - t0, X


def write_phyphox_csv(path, t_acc, acc, t_gyro, gyro) -> None:
    """Write a CSV in phyphox's combined layout (used by the synthetic generator and tests)."""
    n = max(len(t_acc), len(t_gyro))
    def col(a):
        a = np.asarray(a, float)
        return np.concatenate([a, np.full(n - len(a), np.nan)])
    df = pd.DataFrame({
        "Time (s)": col(t_acc),
        "Acceleration x (m/s^2)": col(acc[:, 0]), "Acceleration y (m/s^2)": col(acc[:, 1]),
        "Acceleration z (m/s^2)": col(acc[:, 2]),
        "Time (s) ": col(t_gyro),
        "Gyroscope x (rad/s)": col(gyro[:, 0]), "Gyroscope y (rad/s)": col(gyro[:, 1]),
        "Gyroscope z (rad/s)": col(gyro[:, 2]),
    })
    df.columns = [c.strip() for c in df.columns]  # duplicate "Time (s)" headers, like phyphox
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, float_format="%.6f")


def find_recording(raw_dir: Path, subject: str, exercise: str, condition: str, set_no) -> Path | None:
    stem = f"{exercise}_{condition}_{set_no}"
    base = Path(raw_dir) / str(subject)
    for cand in (base / f"{stem}.csv", base / f"{stem}.zip", base / stem):
        if cand.exists():
            return cand
    return None
