"""Unit tests on hand-built signals (python -m pytest)."""
import io
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from make_synthetic import angle_trace, imu, rot  # noqa: E402
from repcue.coaching import coach, sentence  # noqa: E402
from repcue.dataset import analyse_signal  # noqa: E402
from repcue.io import load_recording, write_phyphox_csv  # noqa: E402
from repcue.recourse import names_correct_mistake  # noqa: E402

SUBJ = dict(rom=1.0, tempo=1.0, R=rot([0, 1, 1], np.radians(6)), gyro_bias=np.zeros(3))


def _recording(tmp_path, conds, ex="squat", seed=0):
    rng = np.random.default_rng(seed)
    th = angle_trace(rng, ex, conds, SUBJ, len(conds) if isinstance(conds, list) else 8, 100.0)
    acc, gyro = imu(rng, th, ex, SUBJ, 100.0)
    t = np.arange(len(th)) / 100.0
    p = tmp_path / "rec.csv"
    write_phyphox_csv(p, t, acc, t, gyro)
    return p


def test_loader_resamples_to_50hz(tmp_path):
    t, X = load_recording(_recording(tmp_path, "clean"))
    assert X.shape[1] == 6
    assert np.allclose(np.diff(t), 0.02)


def test_loader_reads_phyphox_zip_with_separate_sensor_files():
    t = np.arange(0, 6, 0.01)
    acc = pd.DataFrame({"Time (s)": t, "Acceleration x (m/s^2)": 0.0, "Acceleration y (m/s^2)": -9.81,
                        "Acceleration z (m/s^2)": 0.0})
    gyr = pd.DataFrame({"Time (s)": t, "Gyroscope x (rad/s)": 0.0, "Gyroscope y (rad/s)": 0.0,
                        "Gyroscope z (rad/s)": 0.0})
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("Accelerometer.csv", acc.to_csv(index=False, sep=";", decimal=","))
        z.writestr("Gyroscope.csv", gyr.to_csv(index=False, sep=";", decimal=","))
        z.writestr("meta/device.csv", "property,value\nmodel,x\n")
    buf.seek(0)
    _, X = load_recording(buf)
    assert np.allclose(X[:, 1], -9.81)


def test_counts_and_depth(tmp_path):
    conds = ["clean", "shallow", "clean", "shallow", "clean"]
    t, X = load_recording(_recording(tmp_path, conds))
    _, reps, feats, W = analyse_signal(t, X, "squat")
    assert len(reps) == 5
    assert W.shape == (5, 6, 128)
    rom = feats["range_of_motion"].to_numpy()
    assert rom[[0, 2, 4]].min() > rom[[1, 3]].max()      # shallow reps are shallower


def test_rushed_reps_are_faster(tmp_path):
    t, X = load_recording(_recording(tmp_path, ["clean"] * 4 + ["rushed"] * 4, seed=1))
    _, _, f, _ = analyse_signal(t, X, "squat")
    assert f["descent_duration"][:4].mean() > f["descent_duration"][4:].mean()
    assert f["peak_velocity"][:4].mean() < f["peak_velocity"][4:].mean()


def test_coaching_and_correctness():
    assert "deeper" in sentence("range_of_motion", +1, "squat")
    ch = [dict(feature="range_of_motion", old=40, new=90, z=3.0)]
    assert coach(ch, "squat") == ["Increase your range of motion — squat deeper."]
    assert names_correct_mistake("shallow", ch)
    assert not names_correct_mistake("rushed", ch)
    assert names_correct_mistake("rushed", [dict(feature="peak_velocity", old=300, new=120, z=-2)])
