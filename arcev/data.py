"""Dataset loading and splitting for ARC-EV."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import train_test_split

from . import config
from .labels import BENIGN, canon_array


@dataclass
class Pool:
    """A labelled pool of EVSE traffic windows."""

    X: np.ndarray            # (n, d) float32 network-flow features
    y: np.ndarray            # (n,) canonical class-name strings
    y_raw: np.ndarray        # (n,) original dataset labels
    classes: list[str]       # sorted canonical class names, benign first

    def __len__(self) -> int:
        return len(self.X)

    @property
    def n_features(self) -> int:
        return self.X.shape[1]

    def subset(self, idx) -> "Pool":
        return Pool(self.X[idx], self.y[idx], self.y_raw[idx], self.classes)

    def rows_of(self, label: str) -> np.ndarray:
        return self.X[self.y == label]


def load_pool(path=None) -> Pool:
    """Load the EVSE traffic pool and canonicalise its labels."""
    path = path or config.DATA_NPZ
    d = np.load(path, allow_pickle=True)
    X = np.asarray(d["X_test"], dtype=np.float32)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    y_raw = np.array([str(v) for v in d["y_test"]], dtype=object)
    y = canon_array(y_raw)

    # Benign first so that column 0 of every probability matrix is benign;
    # this keeps the risk model's p_attack = 1 - p[:, 0] readable.
    others = sorted({str(v) for v in y} - {BENIGN})
    classes = [BENIGN] + others

    return Pool(X=X, y=y, y_raw=y_raw, classes=classes)


def split_pool(
    pool: Pool,
    calib_fraction: float,
    seed: int,
) -> tuple[Pool, Pool]:
    """Stratified calibration / evaluation split.

    The evaluation half is never touched during calibration, so the conformal
    coverage numbers we report are genuinely out-of-sample.
    """
    idx = np.arange(len(pool))
    # Stratification needs at least 2 members per class in each side.
    counts = {c: int((pool.y == c).sum()) for c in pool.classes}
    stratify = pool.y if min(counts.values()) >= 2 else None

    cal_idx, eval_idx = train_test_split(
        idx,
        train_size=calib_fraction,
        random_state=seed,
        stratify=stratify,
        shuffle=True,
    )
    return pool.subset(cal_idx), pool.subset(eval_idx)

