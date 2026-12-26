"""PRIMARY model: 1D-CNN trained end-to-end on the raw (6, T) IMU window of one rep."""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn

ALL_CHANNELS = (0, 1, 2, 3, 4, 5)
ACC_ONLY = (0, 1, 2)
GYRO_ONLY = (3, 4, 5)


class RepCNN(nn.Module):
    def __init__(self, in_ch: int = 6, n_classes: int = 3, dropout: float = 0.3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(in_ch, 32, 7, padding=3), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(64, 128, 3, padding=1), nn.BatchNorm1d(128), nn.ReLU(),
        )
        self.head = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(),
                                  nn.Dropout(dropout), nn.Linear(128, n_classes))

    def forward(self, x):
        return self.head(self.features(x))


def _rotation(rng: np.random.Generator, max_deg: float) -> np.ndarray:
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    ang = np.radians(rng.uniform(-max_deg, max_deg))
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K


def augment(X: np.ndarray, rng: np.random.Generator, rot_deg: float = 10.0, scale: float = 0.1,
            warp: float = 0.1, noise: float = 0.02) -> np.ndarray:
    """Physical-unit augmentation on full 6-channel windows: the same small 3-D rotation
    applied to acc and gyro (pocket orientation), amplitude scaling, time warp, noise."""
    X = X.copy()
    _, _, T = X.shape
    grid = np.arange(T, dtype=float)
    for i in range(len(X)):
        R = _rotation(rng, rot_deg)
        X[i, :3] = R @ X[i, :3]
        X[i, 3:6] = R @ X[i, 3:6]
        X[i] *= rng.uniform(1 - scale, 1 + scale)
        s = rng.uniform(1 - warp, 1 + warp)
        pos = np.clip((grid - T / 2) * s + T / 2, 0, T - 1)
        X[i] = np.stack([np.interp(pos, grid, ch) for ch in X[i]])
    X += rng.normal(0, noise, X.shape) * X.std(axis=(0, 2), keepdims=True)
    return X.astype(np.float32)


@dataclass
class CNNClassifier:
    channels: tuple = ALL_CHANNELS
    epochs: int = 80
    patience: int = 12
    batch_size: int = 32
    lr: float = 1e-3
    weight_decay: float = 1e-4
    seed: int = 0
    use_augment: bool = True
    history: list = field(default_factory=list)

    def _norm(self, X):
        Xc = X[:, list(self.channels)]
        return torch.from_numpy(((Xc - self.mu_) / self.sd_).astype(np.float32))

    def fit(self, X, y, X_val=None, y_val=None):
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        yi = np.searchsorted(self.classes_, y)
        if X_val is None:  # fall back to a random 15 % hold-out
            idx = rng.permutation(len(y))
            n_val = max(1, int(0.15 * len(y)))
            val, tr = idx[:n_val], idx[n_val:]
            X, X_val, yi, yv = X[tr], X[val], yi[tr], yi[val]
        else:
            y_val = np.asarray(y_val)
            keep = np.isin(y_val, self.classes_)
            X_val, yv = X_val[keep], np.searchsorted(self.classes_, y_val[keep])
        Xc = X[:, list(self.channels)]
        # z-score with TRAINING statistics only
        self.mu_ = Xc.mean(axis=(0, 2), keepdims=True)[0]
        self.sd_ = Xc.std(axis=(0, 2), keepdims=True)[0] + 1e-6
        K = len(self.classes_)
        model = RepCNN(len(self.channels), K)
        counts = np.bincount(yi, minlength=K)
        w = torch.tensor(len(yi) / (K * np.maximum(counts, 1)), dtype=torch.float32)
        loss_fn = nn.CrossEntropyLoss(weight=w)
        opt = torch.optim.Adam(model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        Xv_t, yv_t = self._norm(X_val), torch.from_numpy(yv.astype(np.int64))
        best, best_state, bad = np.inf, copy.deepcopy(model.state_dict()), 0
        self.history = []
        for ep in range(self.epochs):
            model.train()
            Xa = augment(X, rng) if self.use_augment else X
            Xt, yt = self._norm(Xa), torch.from_numpy(yi.astype(np.int64))
            perm = rng.permutation(len(yi))
            for s in range(0, len(perm), self.batch_size):
                b = perm[s: s + self.batch_size]
                if len(b) < 2:
                    continue
                opt.zero_grad()
                loss = loss_fn(model(Xt[b]), yt[b])
                loss.backward()
                opt.step()
            model.eval()
            with torch.no_grad():
                vl = float(loss_fn(model(Xv_t), yv_t)) if len(yv_t) else 0.0
            self.history.append(vl)
            if vl < best - 1e-4:
                best, best_state, bad = vl, copy.deepcopy(model.state_dict()), 0
            else:
                bad += 1
                if bad >= self.patience:
                    break
        model.load_state_dict(best_state)
        model.eval()
        self.model_ = model
        return self

    def predict_proba(self, X) -> np.ndarray:
        with torch.no_grad():
            return torch.softmax(self.model_(self._norm(X)), dim=1).numpy()

    def predict(self, X) -> np.ndarray:
        return self.classes_[self.predict_proba(X).argmax(1)]

    # --- persistence -------------------------------------------------------------
    def save(self, path):
        torch.save({"state": self.model_.state_dict(), "channels": list(self.channels),
                    "classes": [str(c) for c in self.classes_], "mu": self.mu_, "sd": self.sd_}, path)

    @classmethod
    def load(cls, path) -> "CNNClassifier":
        d = torch.load(path, weights_only=False)
        obj = cls(channels=tuple(d["channels"]))
        obj.classes_ = np.array(d["classes"])
        obj.mu_, obj.sd_ = d["mu"], d["sd"]
        obj.model_ = RepCNN(len(obj.channels), len(obj.classes_))
        obj.model_.load_state_dict(d["state"])
        obj.model_.eval()
        return obj
