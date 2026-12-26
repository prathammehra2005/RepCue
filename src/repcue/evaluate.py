"""Every number and figure for the report. Writes into ``--out`` (default results/).

    python -m repcue.evaluate --root data --out results          # full
    python -m repcue.evaluate --root data --out results --fast   # fewer epochs, quick check
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import classification_report, confusion_matrix  # noqa: E402

from .dataset import CONDITIONS, EXERCISES, QUALITY_EXERCISE, load_processed  # noqa: E402
from .features import FEATURES  # noqa: E402
from .models.cnn import ACC_ONLY, ALL_CHANNELS, GYRO_ONLY  # noqa: E402
from .models.rf import make_rf  # noqa: E402
from .recourse import evaluate_recourse, summarise_recourse  # noqa: E402
from .train import loso, within_subject  # noqa: E402

SYNTH_BANNER = ("SYNTHETIC DATA - PIPELINE VALIDATION ONLY. "
                "These numbers must NOT appear in the report as results.")


def plot_cm(y_true, y_pred, labels, title, path):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{cm[i, j]}\n{norm[i, j]:.0%}", ha="center", va="center", fontsize=8,
                    color="white" if norm[i, j] > 0.6 else "black")
    ax.set_xticks(range(len(labels)), labels, rotation=30)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return cm.tolist()


def md_table(df, index=True):
    try:
        return df.to_markdown(index=index)
    except ImportError:  # tabulate not installed
        return "```\n" + df.to_string(index=index) + "\n```"


def ms(folds: pd.DataFrame, col="macro_f1"):
    return f"{folds[col].mean():.3f} ± {folds[col].std(ddof=0):.3f}"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data")
    ap.add_argument("--out", default="results")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fast", action="store_true", help="fewer CNN epochs (smoke test)")
    ap.add_argument("--curve-folds", type=int, default=3, help="test subjects per learning-curve point")
    ap.add_argument("--skip-curve", action="store_true")
    ap.add_argument("--recourse-max", type=int, default=40, help="flawed reps per subject for advice eval")
    a = ap.parse_args(argv)

    root, out = Path(a.root), Path(a.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    synthetic = (root / "SYNTHETIC").is_file()   # is_file: Windows is case-insensitive, data/synthetic/ is a folder
    if synthetic:
        print("!!", SYNTH_BANNER)
        (out / "SYNTHETIC_DATA_WARNING.txt").write_text(SYNTH_BANNER + "\n")
    cnn_kw = dict(epochs=25, patience=5) if a.fast else {}
    df, X = load_processed(root)
    summary, md = {"synthetic": synthetic}, []
    if synthetic:
        md.append(f"> **{SYNTH_BANNER}**\n")
    md.append(f"Subjects: {df['subject'].nunique()}, reps: {len(df)}\n")

    # 1. rep counting --------------------------------------------------------------
    counts = pd.read_csv(root / "processed" / "counts.csv")
    # Agreement with the PROTOCOL target (10 reps, 5 for calibration). Not independent ground truth,
    # because people may have done a different number, so it is reported separately and labelled.
    tgt = counts.assign(target=np.where(counts["condition"] == "calibration", 5, 10))
    tgt["abs_err"] = (tgt["detected"] - tgt["target"]).abs()
    pt = tgt.groupby("exercise").agg(recordings=("abs_err", "size"), MAE=("abs_err", "mean"),
                                     exact_match=("abs_err", lambda e: (e == 0).mean()))
    pt.loc["all"] = [len(tgt), tgt["abs_err"].mean(), (tgt["abs_err"] == 0).mean()]
    pt.to_csv(out / "tables" / "rep_counting_vs_protocol_target.csv")
    summary["rep_counting_vs_protocol_target"] = pt.reset_index().to_dict("records")
    counts = counts[counts["manual"].notna()]
    if "notes" in counts:   # counts read off the plot are not independent ground truth
        counts = counts[~counts["notes"].fillna("").astype(str).str.contains("not partner-counted")]
    counts["abs_err"] = (counts["detected"] - counts["manual"]).abs()
    rc = counts.groupby("exercise").agg(recordings=("abs_err", "size"), MAE=("abs_err", "mean"),
                                        exact_match=("abs_err", lambda e: (e == 0).mean()))
    rc.loc["all"] = [len(counts), counts["abs_err"].mean(), (counts["abs_err"] == 0).mean()]
    rc.to_csv(out / "tables" / "rep_counting.csv")
    summary["rep_counting"] = rc.reset_index().to_dict("records")
    md += ["## Rep counting (detected vs partner-counted; only recordings with a real partner count)",
           md_table(rc.round(3)), "",
           "## Rep counting vs protocol target (10 reps, 5 calibration) — NOT independent ground truth",
           md_table(pt.round(3)), ""]

    seed = a.seed
    # 2. exercise recognition --------------------------------------------------------
    ex_df = df[df["condition"] != "calibration"].reset_index(drop=True)
    ex_X = X[(df["condition"] != "calibration").to_numpy()]
    md.append("## Exercise recognition (LOSO)")
    for kind in ("rf", "cnn"):
        p, folds = loso(ex_df, ex_X, "exercise", kind, seed, cnn_kwargs=cnn_kw)
        folds.to_csv(out / "tables" / f"exercise_loso_{kind}_folds.csv", index=False)
        labels = [e for e in EXERCISES if e in set(ex_df["exercise"])]
        summary[f"exercise_{kind}_loso"] = dict(
            accuracy=ms(folds, "accuracy"), macro_f1=ms(folds),
            cm=plot_cm(ex_df["exercise"], p, labels, f"Exercise - {kind.upper()} (LOSO)",
                       out / "figures" / f"cm_exercise_{kind}.png"))
        md.append(f"- {kind.upper()}: accuracy {ms(folds, 'accuracy')}, macro-F1 {ms(folds)}")
    md.append("")

    # 3. rep quality -------------------------------------------------------------------
    # Quality (clean/shallow/rushed) is labelled for SQUATS only. Lunge/jumping-jack reps are all
    # "clean", so including them would let a model cheat by recognising the exercise.
    qmask = (df["condition"].isin(CONDITIONS) & (df["exercise"] == QUALITY_EXERCISE)).to_numpy()
    q_df, q_X = df[qmask].reset_index(drop=True), X[qmask]
    md.append("## Rep quality (clean / shallow / rushed)")
    md.append("| model | split | macro-F1 (mean ± std over folds) | accuracy |")
    md.append("|---|---|---|---|")
    cnn_quality_pred = None
    for kind in ("rf", "cnn"):
        for split in ("loso", "within"):
            fn = loso if split == "loso" else within_subject
            p, folds = fn(q_df, q_X, "condition", kind, seed, cnn_kwargs=cnn_kw)
            folds.to_csv(out / "tables" / f"quality_{split}_{kind}_folds.csv", index=False)
            md.append(f"| {kind.upper()} | {split} | {ms(folds)} | {ms(folds, 'accuracy')} |")
            summary[f"quality_{kind}_{split}"] = dict(macro_f1=ms(folds), accuracy=ms(folds, "accuracy"))
            if split == "loso":
                summary[f"quality_{kind}_loso"]["cm"] = plot_cm(
                    q_df["condition"], p, CONDITIONS, f"Quality - {kind.upper()} (LOSO)",
                    out / "figures" / f"cm_quality_{kind}.png")
                rep = classification_report(q_df["condition"], p, labels=CONDITIONS, output_dict=True,
                                            zero_division=0)
                pd.DataFrame(rep).T.to_csv(out / "tables" / f"quality_loso_{kind}_per_class.csv")
                per_ex = (pd.DataFrame({"exercise": q_df["exercise"], "y": q_df["condition"], "p": p})
                          .groupby("exercise").apply(lambda g: (g["y"] == g["p"]).mean()))
                per_ex.rename("accuracy").to_csv(out / "tables" / f"quality_loso_{kind}_per_exercise.csv")
                if kind == "cnn":
                    cnn_quality_pred = p
                    q_df.assign(cnn_pred=p).to_csv(out / "tables" / "quality_loso_cnn_predictions.csv", index=False)
    md.append("")

    # Lunge / jumping-jack quality: only for subjects who recorded all three conditions
    md.append("## Rep quality per exercise (subjects with all three conditions only)")
    md.append("| exercise | subjects | model | LOSO macro-F1 |")
    md.append("|---|---|---|---|")
    for ex in [e for e in EXERCISES if e != QUALITY_EXERCISE]:
        sub = df[(df["exercise"] == ex) & df["condition"].isin(CONDITIONS)]
        full = [s for s, g in sub.groupby("subject") if g["condition"].nunique() == 3]
        if len(full) < 2:
            md.append(f"| {ex} | {len(full)} | - | not enough subjects |")
            continue
        m = (df["exercise"] == ex).to_numpy() & df["condition"].isin(CONDITIONS).to_numpy() \
            & df["subject"].isin(full).to_numpy()
        e_df, e_X = df[m].reset_index(drop=True), X[m]
        for kind in ("rf", "cnn"):
            p, folds = loso(e_df, e_X, "condition", kind, seed, cnn_kwargs=cnn_kw)
            folds.to_csv(out / "tables" / f"quality_{ex}_loso_{kind}_folds.csv", index=False)
            plot_cm(e_df["condition"], p, CONDITIONS, f"{ex} quality - {kind.upper()} (LOSO)",
                    out / "figures" / f"cm_quality_{ex}_{kind}.png")
            md.append(f"| {ex} | {len(full)} | {kind.upper()} | {ms(folds)} |")
            summary[f"quality_{ex}_{kind}_loso"] = dict(macro_f1=ms(folds), subjects=full)
    md.append("")

    # RF feature importances (fit on all data; descriptive only)
    rf = make_rf(seed).fit(q_df[FEATURES], q_df["condition"])
    imp = pd.Series(rf.feature_importances_, FEATURES).sort_values(ascending=False)
    imp.rename("importance").to_csv(out / "tables" / "rf_feature_importance.csv")
    md += ["## RF feature importance", md_table(imp.round(3)), ""]

    # 4. sensor ablation (CNN) -----------------------------------------------------------
    md.append("## Ablation: sensors (CNN, quality, LOSO)")
    abl = {}
    for name, ch in (("acc_only", ACC_ONLY), ("gyro_only", GYRO_ONLY), ("both", ALL_CHANNELS)):
        if name == "both":
            f1 = summary["quality_cnn_loso"]["macro_f1"]
        else:
            _, folds = loso(q_df, q_X, "condition", "cnn", seed, channels=ch, cnn_kwargs=cnn_kw)
            f1 = ms(folds)
        abl[name] = f1
        md.append(f"- {name}: macro-F1 {f1}")
    summary["sensor_ablation"] = abl
    md.append("")

    # 5. learning curve -------------------------------------------------------------------
    subjects = sorted(q_df["subject"].unique())
    if not a.skip_curve and len(subjects) >= 3:
        rng = np.random.default_rng(seed)
        test_subj = list(rng.choice(subjects, size=min(a.curve_folds, len(subjects)), replace=False))
        rows = []
        for k in range(1, len(subjects)):
            for kind in ("rf", "cnn"):
                _, folds = loso(q_df, q_X, "condition", kind, seed, cnn_kwargs=cnn_kw,
                                n_train_subjects=k, test_subjects=test_subj)
                rows.append(dict(n_train_subjects=k, model=kind, macro_f1=folds["macro_f1"].mean(),
                                 std=folds["macro_f1"].std(ddof=0)))
        lc = pd.DataFrame(rows)
        lc.to_csv(out / "tables" / "learning_curve.csv", index=False)
        fig, ax = plt.subplots(figsize=(4.2, 3.2))
        for kind, g in lc.groupby("model"):
            ax.errorbar(g["n_train_subjects"], g["macro_f1"], yerr=g["std"], marker="o", capsize=3,
                        label=kind.upper())
        ax.set_xlabel("training subjects")
        ax.set_ylabel("macro-F1 (quality)")
        ax.set_ylim(0, 1.02)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / "figures" / "learning_curve.png", dpi=200)
        plt.close(fig)
        md += ["## Learning curve", md_table(lc.round(3), index=False), ""]

    # 6. counterfactual coaching --------------------------------------------------------
    cnn_series = None
    if cnn_quality_pred is not None:
        cnn_series = pd.Series(cnn_quality_pred.to_numpy(), index=df.index[qmask])
        cnn_series = cnn_series.reindex(df.index)
    res = evaluate_recourse(df, cnn_series, max_per_subject=a.recourse_max, seed=seed)
    res.to_csv(out / "tables" / "recourse_per_rep.csv", index=False)
    summ = summarise_recourse(res)
    summ.to_csv(out / "tables" / "recourse_summary.csv", index=False)
    md += ["## Counterfactual coaching (LOSO; per-user vs global exemplar; DiCE vs exemplar search)",
           md_table(summ.round(1), index=False) if len(summ) else "(no flawed reps)", ""]

    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    (out / "summary.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    print(f"\nWrote results to {out}")


if __name__ == "__main__":
    main()
