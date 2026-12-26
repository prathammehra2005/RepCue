"""Counterfactual coaching (algorithmic recourse, as in PoseGuru) over interpretable features.

Pipeline for one rep:
  1. the CNN decides whether the rep is flawed (done by the caller);
  2. a per-exercise Random Forest over RECOURSE_FEATURES is the model we explain;
  3. a counterfactual (DiCE, or our exemplar-guided line search) finds a minimal change
     that makes the RF say "clean", restricted to the user's feasible range;
  4. each changed feature + direction becomes a sentence (coaching.py).

Feasible range: what the user *demonstrated* in their calibration reps (per-user), or what
clean reps in the training set span (global). We never ask for more than that.
If the CNN says "flawed" but the RF already says "clean" (disagreement), we fall back to
the feature farthest from the exemplar.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
import pandas as pd

from .coaching import coach
from .dataset import CONDITIONS, QUALITY_CODE
from .features import RECOURSE_FEATURES as RF_FEATS
from .models.rf import make_rf

CLEAN = QUALITY_CODE["clean"]


def reference(ref: pd.DataFrame, margin: float = 0.1):
    """Exemplar (median) and feasible ranges (min/max widened by ``margin`` of the spread)."""
    ref = ref[RF_FEATS]
    lo, hi = ref.min(), ref.max()
    pad = (hi - lo) * margin + 1e-6
    return ref.median(), {f: (float(lo[f] - pad[f]), float(hi[f] + pad[f])) for f in RF_FEATS}


@dataclass
class Advice:
    rf_flawed: bool
    method: str
    changes: list = field(default_factory=list)   # dicts feature/old/new/z
    valid: bool | None = None                      # does the CF flip the RF to clean?
    feasible: bool | None = None                   # within the permitted ranges?
    sentences: list = field(default_factory=list)

    @property
    def n_changed(self):
        return len(self.changes)


class RecourseEngine:
    def __init__(self, train_df: pd.DataFrame, exercise: str, seed: int = 0):
        sub = train_df[(train_df["exercise"] == exercise) & train_df["condition"].isin(CONDITIONS)]
        if sub["condition"].nunique() < 2:
            raise ValueError(f"Not enough labelled {exercise} reps to train a recourse model")
        self.exercise, self.seed = exercise, seed
        self.train = sub[RF_FEATS + ["condition"]].reset_index(drop=True)
        self.rf = make_rf(seed).fit(self.train[RF_FEATS], self.train["condition"].map(QUALITY_CODE))
        self.scale = self.train[RF_FEATS].std() + 1e-9
        clean = self.train[self.train["condition"] == "clean"]
        self.global_exemplar, self.global_ranges = reference(clean if len(clean) else self.train)
        self._dice = None

    def __getstate__(self):  # DiCE objects are not picklable; rebuild lazily
        d = self.__dict__.copy()
        d["_dice"] = None
        return d

    def predict(self, feats: pd.DataFrame) -> np.ndarray:
        return self.rf.predict(feats[RF_FEATS])

    # ---------------------------------------------------------------------------------
    def _changes(self, q: pd.Series, cf: pd.Series):
        out = []
        for f in RF_FEATS:
            if abs(cf[f] - q[f]) > 0.02 * self.scale[f]:
                out.append(dict(feature=f, old=float(q[f]), new=float(cf[f]),
                                z=float((cf[f] - q[f]) / self.scale[f])))
        return out

    def _dice_cf(self, q: pd.Series, ranges):
        import dice_ml
        if self._dice is None:
            data = self.train[RF_FEATS].assign(quality=self.train["condition"].map(QUALITY_CODE))
            d = dice_ml.Data(dataframe=data, continuous_features=RF_FEATS, outcome_name="quality")
            m = dice_ml.Model(model=self.rf, backend="sklearn")
            self._dice = dice_ml.Dice(d, m, method="random")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = self._dice.generate_counterfactuals(
                q.to_frame().T.astype(float), total_CFs=1, desired_class=CLEAN,
                features_to_vary=RF_FEATS, random_seed=self.seed,
                permitted_range={f: [lo, hi] for f, (lo, hi) in ranges.items()})
        cfs = res.cf_examples_list[0].final_cfs_df
        if cfs is None or len(cfs) == 0:
            return None
        return cfs.iloc[0][RF_FEATS].astype(float)

    def _exemplar_cf(self, q: pd.Series, exemplar: pd.Series, ranges, max_k: int = 2):
        """Exemplar-guided search (PoseGuru-style): move 1, then 2, features part of the way
        toward the user's exemplar; return the smallest normalised move that flips the RF."""
        alphas = np.linspace(0.05, 1.0, 20)
        for k in range(1, max_k + 1):
            best, best_cost = None, np.inf
            for combo in combinations(RF_FEATS, k):
                combo = list(combo)
                delta = (exemplar[combo] - q[combo]).to_numpy()
                if np.allclose(delta, 0):
                    continue
                cand = pd.DataFrame(np.repeat(q[RF_FEATS].to_numpy()[None], len(alphas), 0), columns=RF_FEATS)
                cand[combo] = q[combo].to_numpy() + alphas[:, None] * delta
                for f in combo:
                    cand[f] = cand[f].clip(*ranges[f])
                ok = np.nonzero(self.rf.predict(cand) == CLEAN)[0]
                if len(ok):
                    cost = alphas[ok[0]] * np.abs(delta / self.scale[combo].to_numpy()).sum()
                    if cost < best_cost:
                        best, best_cost = cand.iloc[ok[0]], cost
            if best is not None:
                return best
        return None

    def explain(self, feats: pd.Series, exemplar: pd.Series | None = None, ranges=None,
                method: str = "dice") -> Advice:
        q = feats[RF_FEATS].astype(float)
        exemplar = self.global_exemplar if exemplar is None else exemplar
        ranges = self.global_ranges if ranges is None else ranges
        # a range must always include where the user currently is
        ranges = {f: (min(lo, q[f]), max(hi, q[f])) for f, (lo, hi) in ranges.items()}
        rf_flawed = int(self.rf.predict(q.to_frame().T)[0]) != CLEAN
        if not rf_flawed:
            z = ((exemplar - q) / self.scale).abs()
            f = z.idxmax()
            ch = [dict(feature=f, old=float(q[f]), new=float(exemplar[f]), z=float(z[f]))]
            return Advice(False, "fallback", ch, None, True, coach(ch, self.exercise))
        cf, used = None, method
        if method == "dice":
            try:
                cf = self._dice_cf(q, ranges)
            except Exception:
                cf = None
            if cf is None:
                used = "exemplar(fallback)"
        if cf is None:
            cf = self._exemplar_cf(q, exemplar, ranges)
            used = used if method == "dice" else "exemplar"
        if cf is None:
            return Advice(True, used + ":none", [], False, None, [])
        ch = self._changes(q, cf)
        valid = int(self.rf.predict(cf.to_frame().T)[0]) == CLEAN
        feasible = all(ranges[f][0] - 1e-6 <= cf[f] <= ranges[f][1] + 1e-6 for f in RF_FEATS)
        return Advice(True, used, ch, valid, feasible, coach(ch, self.exercise))


def names_correct_mistake(condition: str, changes: list[dict]) -> bool:
    for c in changes:
        up = c["new"] > c["old"]
        if condition == "shallow" and c["feature"] == "range_of_motion" and up:
            return True
        if condition == "rushed" and ((c["feature"] == "descent_duration" and up)
                                      or (c["feature"] == "peak_velocity" and not up)):
            return True
    return False


def evaluate_recourse(df: pd.DataFrame, cnn_pred: pd.Series | None = None,
                      methods=("dice", "exemplar"), max_per_subject: int = 40, seed: int = 0):
    """LOSO evaluation of the advice against the deliberately performed mistakes."""
    df = df.reset_index(drop=True)
    rng = np.random.default_rng(seed)
    rows = []
    for s in sorted(df["subject"].unique()):
        train = df[df["subject"] != s]
        test = df[(df["subject"] == s) & df["condition"].isin(["shallow", "rushed"])]
        if len(test) > max_per_subject:
            test = test.loc[rng.choice(test.index, max_per_subject, replace=False)]
        calib = df[(df["subject"] == s) & (df["condition"] == "calibration")]
        user_ref = reference(calib) if len(calib) >= 3 else None
        engines = {}
        for idx, r in test.iterrows():
            ex = r["exercise"]
            if ex not in engines:
                try:
                    engines[ex] = RecourseEngine(train, ex, seed)
                except ValueError:
                    engines[ex] = None
            eng = engines[ex]
            if eng is None:
                continue
            settings = {"global": (None, None)}
            if user_ref is not None and ex == "squat":   # calibration = squats only
                settings["user"] = user_ref
            pred = None if cnn_pred is None else cnn_pred.get(idx)
            cnn_flag = None if pred is None or pd.isna(pred) else (pred != "clean")
            for setting, (exm, rng_) in settings.items():
                for method in methods:
                    a = eng.explain(r, exm, rng_, method)
                    rows.append(dict(subject=s, exercise=ex, condition=r["condition"], setting=setting,
                                     method=method, method_used=a.method, cnn_flagged=cnn_flag,
                                     rf_flawed=a.rf_flawed, n_changed=a.n_changed, valid=a.valid,
                                     feasible=a.feasible,
                                     correct=names_correct_mistake(r["condition"], a.changes),
                                     advice=" | ".join(a.sentences)))
    return pd.DataFrame(rows)


def summarise_recourse(res: pd.DataFrame) -> pd.DataFrame:
    if res.empty:
        return res
    def agg(g):
        cf = g[g["rf_flawed"]]
        return pd.Series({
            "n_reps": len(g),
            "advice_correct_%": 100 * g["correct"].mean(),
            "advice_correct_cnn_flagged_%": 100 * g.loc[g["cnn_flagged"] == True, "correct"].mean()  # noqa: E712
            if g["cnn_flagged"].notna().any() else np.nan,
            "sparsity_mean_changed": cf["n_changed"].mean(),
            "validity_%": 100 * cf["valid"].astype(float).mean(),
            "feasibility_%": 100 * cf["feasible"].astype(float).mean(),
            "rf_says_clean_%": 100 * (~g["rf_flawed"]).mean(),
            "disagreement_cnn_flawed_rf_clean_%": 100 * ((g["cnn_flagged"] == True) & ~g["rf_flawed"]).mean(),  # noqa: E712
        })
    return res.groupby(["exercise", "setting", "method", "condition"]).apply(agg).reset_index()
