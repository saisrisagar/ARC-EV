"""Split-conformal prediction for calibrated EVSE attack detection (N1).

Why this matters for ARC-EV
---------------------------
A softmax score from a gradient-boosted tree is *not* a probability: it is
systematically overconfident, and it is the quantity every prior EVSE defense
implicitly trusts when deciding whether to block traffic.  ARC-EV instead
wraps the classifier in a split-conformal layer, which provides two things a
raw score cannot:

1. **A distribution-free coverage guarantee.**  For a chosen alpha the
   prediction set contains the true class with probability >= 1 - alpha on
   exchangeable data, with no assumption on model or data distribution.

2. **An empty prediction set.**  When no known class is plausible enough to
   enter the set, the set is empty.  We treat that as a principled zero-day
   signal: the model is not merely unsure *which* known attack this is, it is
   reporting that the window resembles *no* class it was calibrated on.

Score function
--------------
LAC (Least Ambiguous set-valued Classifier) non-conformity

    s(x, y) = 1 - p_hat(y | x)

which attains the smallest average set size among conformal scores achieving
marginal coverage.  With calibration scores {s_i} the corrected quantile is

    q_hat = Quantile_{ceil((n+1)(1-alpha)) / n} ( {s_i} )

and  C(x) = { y : p_hat(y|x) >= 1 - q_hat }.

Conditioning modes
------------------
``marginal``
    One q_hat for everything.  Valid, but under severe class imbalance the
    guarantee is met on average while rare attack classes are badly
    under-covered -- precisely the classes that matter operationally.

``class``
    One q_hat per class (Mondrian).  Restores per-class coverage, but is
    *infeasible* for any class holding fewer than ceil(1/alpha) - 1
    calibration points: the required quantile lies beyond the empirical
    support, q_hat becomes infinite, and the class enters every prediction
    set, destroying efficiency.  On this dataset 14 of 16 classes fail that
    test at alpha = 0.05.

``group``  (ARC-EV default)
    One q_hat per *attack family* (benign / volumetric-DoS / reconnaissance /
    host-compromise).  Families pool enough calibration mass to make the
    quantile feasible while still conditioning on the part of the label space
    that actually changes difficulty -- scans are hard to separate from one
    another, floods are not.  This recovers near-nominal coverage at a mean
    set size close to one.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

MODE_MARGINAL = "marginal"
MODE_CLASS = "class"
MODE_GROUP = "group"


def _conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Finite-sample corrected (1-alpha) conformal quantile.

    Returns +inf when the calibration set is too small to support the level,
    which safely degrades to "every class is admissible" rather than to an
    over-tight -- and therefore invalid -- set.
    """
    n = len(scores)
    if n == 0:
        return float("inf")
    level = np.ceil((n + 1) * (1.0 - alpha)) / n
    if level > 1.0:
        return float("inf")
    return float(np.quantile(scores, level, method="higher"))


@dataclass
class SplitConformal:
    """Split-conformal predictor over a fixed set of canonical classes."""

    classes: list[str]
    alpha: float = 0.05
    mode: str = MODE_GROUP
    # class name -> group name; required for MODE_GROUP.
    groups: dict[str, str] = field(default_factory=dict)

    q_hat: float = field(default=float("inf"), init=False)
    q_hat_per_key: dict[str, float] = field(default_factory=dict, init=False)
    fallback_keys: list[str] = field(default_factory=list, init=False)
    calib_scores: np.ndarray = field(default=None, init=False, repr=False)
    calib_scores_per_key: dict[str, np.ndarray] = field(
        default_factory=dict, init=False, repr=False
    )
    n_calib: int = field(default=0, init=False)

    # ------------------------------------------------------------------
    def _key(self, cls: str) -> str:
        """Conditioning key of a class under the active mode."""
        if self.mode == MODE_CLASS:
            return cls
        if self.mode == MODE_GROUP:
            return self.groups.get(cls, cls)
        return "__marginal__"

    @property
    def min_calib_per_key(self) -> int:
        """Calibration points a key needs for a feasible conditional quantile."""
        return int(np.ceil(1.0 / self.alpha)) - 1

    # ------------------------------------------------------------------
    def fit(self, probs: np.ndarray, y_true: np.ndarray) -> "SplitConformal":
        """Calibrate on held-out data.

        Parameters
        ----------
        probs : (n, K) canonical class-probability matrix, columns ordered
                like ``self.classes``.
        y_true : (n,) canonical class-name strings.
        """
        idx = {c: i for i, c in enumerate(self.classes)}
        y_idx = np.array([idx[str(v)] for v in y_true], dtype=int)

        # LAC non-conformity of the true label.
        scores = 1.0 - probs[np.arange(len(y_idx)), y_idx]
        self.calib_scores = scores
        self.n_calib = len(scores)
        self.q_hat = _conformal_quantile(scores, self.alpha)

        y_key = np.array([self._key(self.classes[i]) for i in y_idx], dtype=object)

        self.q_hat_per_key = {}
        self.calib_scores_per_key = {}
        self.fallback_keys = []
        for key in sorted({self._key(c) for c in self.classes}):
            key_scores = scores[y_key == key]
            self.calib_scores_per_key[key] = key_scores
            q = _conformal_quantile(key_scores, self.alpha)
            if not np.isfinite(q):
                # Conditional coverage is infeasible at this level with this
                # little calibration mass.  Fall back to the marginal
                # quantile for this key rather than emitting a vacuous set.
                self.fallback_keys.append(key)
            self.q_hat_per_key[key] = q

        return self

    # ------------------------------------------------------------------
    def _thresholds(self) -> np.ndarray:
        """Per-class probability floor for admission into the prediction set."""
        if self.mode == MODE_MARGINAL:
            q = np.full(len(self.classes), self.q_hat)
        else:
            q = np.array(
                [
                    self.q_hat_per_key[self._key(c)]
                    if np.isfinite(self.q_hat_per_key.get(self._key(c), np.inf))
                    else self.q_hat
                    for c in self.classes
                ]
            )
        floors = 1.0 - q
        return np.where(np.isfinite(floors), floors, -np.inf)

    def predict_set_mask(self, probs: np.ndarray) -> np.ndarray:
        """Boolean (n, K) membership mask of the conformal prediction sets."""
        return np.atleast_2d(probs) >= self._thresholds()[None, :]

    def p_values(self, probs: np.ndarray) -> np.ndarray:
        """Conformal p-value of every candidate label, shape (n, K).

            p(y) = ( #{ s_i >= s(x, y) } + 1 ) / ( n_calib + 1 )

        Unlike softmax outputs these carry a frequentist reading: a small
        p-value means the label is implausible at that confidence level.
        """
        probs = np.atleast_2d(probs)
        cand = 1.0 - probs
        out = np.zeros_like(cand)

        for k, c in enumerate(self.classes):
            ref = self.calib_scores_per_key.get(self._key(c))
            if ref is None or len(ref) == 0:
                ref = self.calib_scores
            if ref is None or len(ref) == 0:
                out[:, k] = 1.0
                continue
            ref_sorted = np.sort(ref)
            ge = len(ref_sorted) - np.searchsorted(ref_sorted, cand[:, k], side="left")
            out[:, k] = (ge + 1.0) / (len(ref_sorted) + 1.0)

        return out

    # ------------------------------------------------------------------
    def evaluate(self, probs: np.ndarray, y_true: np.ndarray) -> dict:
        """Empirical coverage, mean set size and empty-set rate."""
        mask = self.predict_set_mask(probs)
        idx = {c: i for i, c in enumerate(self.classes)}
        y_idx = np.array([idx[str(v)] for v in y_true], dtype=int)

        covered = mask[np.arange(len(y_idx)), y_idx]
        sizes = mask.sum(axis=1)

        per_class = {}
        for c in self.classes:
            m = y_idx == idx[c]
            if m.sum() == 0:
                continue
            per_class[c] = {
                "n": int(m.sum()),
                "coverage": float(covered[m].mean()),
                "mean_set_size": float(sizes[m].mean()),
                "empty_rate": float((sizes[m] == 0).mean()),
            }

        return {
            "alpha": self.alpha,
            "mode": self.mode,
            "target_coverage": 1.0 - self.alpha,
            "coverage": float(covered.mean()),
            "mean_set_size": float(sizes.mean()),
            "empty_rate": float((sizes == 0).mean()),
            "n_calib": self.n_calib,
            "fallback_keys": list(self.fallback_keys),
            "per_class": per_class,
        }
