"""Training loops: leave-one-subject-out (LOSO) and within-subject cross-validation."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold

from .features import FEATURES
from .models.cnn import ALL_CHANNELS, CNNClassifier
from .models.rf import make_rf


def fit_predict(kind, df_tr, X_tr, y_tr, df_te, X_te, seed=0, channels=ALL_CHANNELS,
                cnn_kwargs=None, val_subject=None):
    if kind == "rf":
        m = make_rf(seed).fit(df_tr[FEATURES], y_tr)
        return m.predict(df_te[FEATURES]), m
    kw = dict(cnn_kwargs or {})
    m = CNNClassifier(channels=channels, seed=seed, **kw)
    if val_subject is not None:
        v = (df_tr["subject"] == val_subject).to_numpy()
        m.fit(X_tr[~v], y_tr[~v], X_tr[v], y_tr[v])
    else:
        m.fit(X_tr, y_tr)
    return m.predict(X_te), m


def _fold_scores(subject, y_true, y_pred, labels):
    return dict(subject=subject, n=len(y_true), accuracy=accuracy_score(y_true, y_pred),
                macro_f1=f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))


def loso(df: pd.DataFrame, X: np.ndarray, label: str, kind: str, seed: int = 0,
         channels=ALL_CHANNELS, cnn_kwargs=None, n_train_subjects: int | None = None,
         test_subjects=None):
    """Leave-one-subject-out. Returns (pooled predictions Series, per-fold DataFrame).

    ``n_train_subjects`` (learning curve) randomly keeps only that many training subjects.
    For the CNN one training subject is held out for early stopping.
    """
    df = df.reset_index(drop=True)
    y = df[label].to_numpy()
    labels = sorted(np.unique(y))
    subjects = sorted(df["subject"].unique())
    rng = np.random.default_rng(seed)
    preds = pd.Series(index=df.index, dtype=object)
    folds = []
    for i, s in enumerate(test_subjects or subjects):
        train_subj = [x for x in subjects if x != s]
        if n_train_subjects is not None:
            train_subj = list(rng.choice(train_subj, size=n_train_subjects, replace=False))
        tr = df["subject"].isin(train_subj).to_numpy()
        te = (df["subject"] == s).to_numpy()
        val_subject = train_subj[i % len(train_subj)] if kind == "cnn" and len(train_subj) >= 3 else None
        p, _ = fit_predict(kind, df[tr], X[tr], y[tr], df[te], X[te], seed, channels,
                           cnn_kwargs, val_subject)
        preds[te] = p
        folds.append(_fold_scores(s, y[te], p, labels))
    return preds, pd.DataFrame(folds)


def within_subject(df, X, label, kind, seed=0, channels=ALL_CHANNELS, cnn_kwargs=None, k=5):
    """Random stratified k-fold over reps — the same people appear in train and test."""
    df = df.reset_index(drop=True)
    y = df[label].to_numpy()
    labels = sorted(np.unique(y))
    preds = pd.Series(index=df.index, dtype=object)
    folds = []
    for f, (tr, te) in enumerate(StratifiedKFold(k, shuffle=True, random_state=seed).split(df, y)):
        p, _ = fit_predict(kind, df.iloc[tr], X[tr], y[tr], df.iloc[te], X[te], seed, channels, cnn_kwargs)
        preds.iloc[te] = p
        folds.append(_fold_scores(f"fold{f}", y[te], p, labels))
    return preds, pd.DataFrame(folds)
