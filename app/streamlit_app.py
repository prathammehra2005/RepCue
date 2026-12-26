"""RepCue demo:  streamlit run app/streamlit_app.py

Upload a phyphox export -> detected reps, CNN verdict per rep, counterfactual coaching.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from repcue.pipeline import Artifacts, analyse, calibration_reference  # noqa: E402

st.set_page_config(page_title="RepCue", page_icon="🏋️", layout="wide")
COLORS = {"clean": "#2e7d32", "shallow": "#ef6c00", "rushed": "#c62828"}


@st.cache_resource
def load_models(path: str) -> Artifacts:
    return Artifacts.load(Path(path))


# ---- sidebar ------------------------------------------------------------------------
st.sidebar.title("RepCue")
model_dirs = [d for d in (ROOT / "models", ROOT / "models" / "synthetic") if (d / "info.json").exists()]
if not model_dirs:
    st.error("No trained models found. Run `python scripts/run_all.py` (or `--synthetic --fast` to test).")
    st.stop()
model_dir = st.sidebar.selectbox("Models", model_dirs, format_func=lambda d: str(d.relative_to(ROOT)))
art = load_models(str(model_dir))
if art.info.get("synthetic"):
    st.warning("⚠️ These models were trained on SYNTHETIC data (pipeline validation only). "
               "Retrain on the real recordings before the demo.")
st.sidebar.caption(f"Trained on {art.info['subjects']} subjects, {art.info['reps']} reps")

exercise = st.sidebar.selectbox("Exercise", ["auto-detect", "squat", "lunge", "jumping_jack"])
method = st.sidebar.radio("Counterfactual search", ["dice", "exemplar"],
                          help="dice = DiCE random search (used in the evaluation, names the performed "
                               "mistake more often); exemplar = faster simple search toward your exemplar")
calib_file = st.sidebar.file_uploader("Optional: your calibration set (5 clean squats)", type=["csv", "zip"])

# ---- input --------------------------------------------------------------------------
st.title("RepCue — pocket-phone rep coach")
st.caption("Phone in the right front trouser pocket, screen facing the leg, top pointing down. "
           "Stand still for 2 s after pressing record.")
c1, c2 = st.columns([3, 2])
upload = c1.file_uploader("phyphox export (.csv or .zip)", type=["csv", "zip"])
demo_files = sorted((ROOT / "data" / "demo").glob("*.csv")) + sorted((ROOT / "data" / "demo").glob("*.zip"))
demo_choice = c2.selectbox("…or a pre-recorded set", demo_files, format_func=lambda p: p.name) if demo_files else None
use_demo = c2.button("Analyse pre-recorded set", disabled=demo_choice is None)

src = upload if upload is not None else (demo_choice if use_demo or st.session_state.get("demo") else None)
if use_demo:
    st.session_state["demo"] = True
if upload is not None:
    st.session_state["demo"] = False
if src is None:
    st.info("Upload a recording or pick the pre-recorded set.")
    st.stop()

calib = None
if calib_file is not None:
    try:
        calib = calibration_reference(calib_file)
        st.sidebar.success("Using your personal exemplar + feasible ranges")
    except Exception as e:
        st.sidebar.error(f"Calibration failed: {e}")

try:
    proc, reps, table, ex_used = analyse(src, art, None if exercise == "auto-detect" else exercise,
                                         calib, method)
except Exception as e:
    st.error(f"Could not analyse this file: {e}")
    st.stop()

# ---- results ------------------------------------------------------------------------
if table.empty:
    st.error("No reps detected. Check the phone position and that the file has accelerometer + gyroscope.")
    st.stop()
n_flawed = int(table["verdict"].isin(["shallow", "rushed"]).sum())
n_clean = int((table["verdict"] == "clean").sum())
m1, m2, m3, m4 = st.columns(4)
m1.metric("Exercise", ex_used.replace("_", " "))
m2.metric("Reps counted", len(table))
m3.metric("Clean", n_clean if n_flawed or n_clean else "—")
m4.metric("Flagged", n_flawed if n_flawed or n_clean else "—")
if not (n_flawed or n_clean):
    st.info("Reps are counted for every exercise, but clean/shallow/rushed feedback is only available for squats.")

fig, ax = plt.subplots(figsize=(11, 3))
ax.plot(proc.t, proc.angle, color="#455a64", lw=1.2)
for r, row in zip(reps, table.itertuples()):
    col = COLORS.get(row.verdict, "#777")
    ax.axvspan(proc.t[r.start], proc.t[r.end], color=col, alpha=0.18)
    ax.text(proc.t[r.bottom], proc.angle[r.bottom] + 2, f"{row.rep}", ha="center", color=col,
            fontsize=10, fontweight="bold")
ax.set_xlabel("time (s)")
ax.set_ylabel("thigh angle (°)")
ax.spines[["top", "right"]].set_visible(False)
st.pyplot(fig, width="stretch")

st.subheader("Per-rep verdict and coaching")
for row in table.itertuples():
    col = COLORS.get(row.verdict, "#777")
    advice = row.advice or ("Good rep." if row.verdict == "clean" else "")
    st.markdown(
        f"<div style='padding:6px 10px;margin:4px 0;border-left:5px solid {col};'>"
        f"<b>Rep {row.rep}</b> — <span style='color:{col}'><b>{row.verdict}</b></span> "
        f"({row.confidence:.0%}) &nbsp; {advice}"
        + (f"<br><small><i>{row.note}</i></small>" if row.note else "") + "</div>",
        unsafe_allow_html=True)

with st.expander("Feature table"):
    st.dataframe(table.drop(columns=["advice", "note"]).round(2), width="stretch")
