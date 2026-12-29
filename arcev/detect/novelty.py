"""Unsupervised novelty detection for unknown / zero-day EVSE attacks (N1).

The supervised classifier can only name attacks it was trained on, which is
the standing weakness of every supervised EVSE IDS.  The base paper avoids
that weakness by using an unsupervised Local Outlier Factor, but pays for it
by being unable to say *which* attack occurred, and therefore unable to
choose a response.  ARC-EV keeps both views.

Design
------
All estimators are fitted on **benign traffic only**, so their notion of
"abnormal" is independent of whichever attack classes the supervised model
happened to see.  Everything runs inside a PCA subspace of the benign
covariance: density estimation in 285 raw dimensions from a few hundred
windows is statistically fragile, and the projection also buys the latency
headroom the closed loop needs.

Two operating modes are provided, and the difference between them is itself
a result reported in the paper:

``full``
    IsolationForest + LocalOutlierFactor.  This is the estimator family used
    by the base paper, retained so the comparison is like-for-like.
    Accurate, but ~47 ms per window: too slow to run on a station controller
    inside a 50 ms control tick.

``fast``
    Mahalanobis distance to the benign mean plus mean k-nearest-neighbour
    distance.  Matches the ``full`` mode's separation to within ~1.3% AUC at
    roughly three orders of magnitude lower latency, which is what makes
    on-station real-time novelty detection feasible at all.

Score calibration
-----------------
Raw scores from different estimators are not comparable, so each is mapped to
its **empirical percentile against a held-out benign reference sample**.  A
score of 0.99 therefore reads operationally as "more anomalous than 99% of
observed benign traffic".  The decision threshold is then *calibrated*, not
guessed: ``threshold_for_fpr(q)`` returns the benign quantile of the fused
score that yields a false-novelty rate of q by construction.  This matters
because fusing m percentile scores by a max does not preserve uniformity
(P[max < t] = t^m), so a hand-picked threshold silently inflates the false
alarm rate -- which is exactly the bug this calibration removes.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import KDTree, LocalOutlierFactor
from sklearn.preprocessing import StandardScaler

MODE_FAST = "fast"
MODE_FULL = "full"
MODE_ALL = "all"


@dataclass
class NoveltyDetector:
    """Benign-only novelty scorer with percentile-calibrated output."""

    mode: str = MODE_FAST
    fusion: str = "max"              # 'max' (recall-favouring) or 'mean'
    contamination: float = 0.02
    lof_neighbors: int = 20
    knn_neighbors: int = 20
    iforest_estimators: int = 150
    pca_components: int = 24
    random_state: int = 42

    # Fitted state -----------------------------------------------------
    scaler: StandardScaler = field(default=None, init=False, repr=False)
    pca: PCA = field(default=None, init=False, repr=False)
    explained_variance: float = field(default=0.0, init=False)

    mu: np.ndarray = field(default=None, init=False, repr=False)
    prec: np.ndarray = field(default=None, init=False, repr=False)
    tree: KDTree = field(default=None, init=False, repr=False)
    iforest: IsolationForest = field(default=None, init=False, repr=False)
    lof: LocalOutlierFactor = field(default=None, init=False, repr=False)

    # Sorted benign reference distributions, one per active scorer.
    _ref: dict[str, np.ndarray] = field(default_factory=dict, init=False, repr=False)
    # Sorted benign reference distribution of the *fused* score.
    _ref_fused: np.ndarray = field(default=None, init=False, repr=False)
    threshold: float = field(default=0.99, init=False)

    # ------------------------------------------------------------------
    @property
    def active_scorers(self) -> list[str]:
        if self.mode == MODE_FAST:
            return ["mahalanobis", "knn"]
        if self.mode == MODE_FULL:
            return ["iforest", "lof"]
        return ["mahalanobis", "knn", "iforest", "lof"]

    # ------------------------------------------------------------------
    def fit(self, X_benign: np.ndarray, target_fpr: float = 0.01) -> "NoveltyDetector":
        """Fit on benign traffic only and calibrate the decision threshold.

        Half the benign pool fits the estimators; the other half is the
        reference distribution used both for percentile mapping and for
        threshold calibration, so the threshold is never set on data the
        estimators were fitted to.
        """
        X = np.nan_to_num(
            np.asarray(X_benign, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0
        )

        rng = np.random.default_rng(self.random_state)
        perm = rng.permutation(len(X))
        cut = max(2, len(X) // 2)
        X_fit, X_ref = X[perm[:cut]], X[perm[cut:]]
        if len(X_ref) < 2:
            X_ref = X_fit

        self.scaler = StandardScaler().fit(X_fit)
        n_comp = int(min(self.pca_components, X_fit.shape[0] - 1, X_fit.shape[1]))
        self.pca = PCA(n_components=n_comp, random_state=self.random_state).fit(
            self.scaler.transform(X_fit)
        )
        self.explained_variance = float(self.pca.explained_variance_ratio_.sum())

        Z_fit = self._project(X_fit)
        Z_ref = self._project(X_ref)

        scorers = self.active_scorers

        if "mahalanobis" in scorers:
            self.mu = Z_fit.mean(axis=0)
            cov = np.cov(Z_fit, rowvar=False) + np.eye(Z_fit.shape[1]) * 1e-6
            self.prec = np.linalg.inv(cov)

        if "knn" in scorers:
            self.tree = KDTree(Z_fit)

        if "iforest" in scorers:
            self.iforest = IsolationForest(
                n_estimators=self.iforest_estimators,
                contamination=self.contamination,
                random_state=self.random_state,
                n_jobs=1,
            ).fit(Z_fit)

        if "lof" in scorers:
            k = int(min(self.lof_neighbors, max(2, len(Z_fit) - 1)))
            self.lof = LocalOutlierFactor(
                n_neighbors=k,
                novelty=True,
                contamination=self.contamination,
                n_jobs=1,
            ).fit(Z_fit)

        # Reference distributions for percentile mapping.
        raw_ref = self._raw_scores(Z_ref)
        self._ref = {k: np.sort(v) for k, v in raw_ref.items()}

        # Reference distribution of the fused score -> threshold calibration.
        self._ref_fused = np.sort(self._fuse(self._to_percentiles(raw_ref)))
        self.threshold = self.threshold_for_fpr(target_fpr)

        return self

    # ------------------------------------------------------------------
    def _project(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, dtype=np.float64))
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        return self.pca.transform(self.scaler.transform(X))

    def _raw_scores(self, Z: np.ndarray) -> dict[str, np.ndarray]:
        """Raw per-estimator anomaly scores; higher means more anomalous."""
        out: dict[str, np.ndarray] = {}
        if self.mu is not None:
            D = Z - self.mu
            out["mahalanobis"] = np.einsum("ij,jk,ik->i", D, self.prec, D)
        if self.tree is not None:
            k = int(min(self.knn_neighbors, self.tree.data.shape[0]))
            out["knn"] = self.tree.query(Z, k=k)[0].mean(axis=1)
        if self.iforest is not None:
            out["iforest"] = -self.iforest.score_samples(Z)
        if self.lof is not None:
            out["lof"] = -self.lof.score_samples(Z)
        return out

    def _to_percentiles(self, raw: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        out = {}
        for name, vals in raw.items():
            ref = self._ref.get(name)
            if ref is None or len(ref) == 0:
                out[name] = np.full(len(vals), 0.5)
                continue
            out[name] = np.searchsorted(ref, vals, side="left") / len(ref)
        return out

    def _fuse(self, pcts: dict[str, np.ndarray]) -> np.ndarray:
        stack = np.vstack([pcts[k] for k in sorted(pcts)])
        return stack.max(axis=0) if self.fusion == "max" else stack.mean(axis=0)

    # ------------------------------------------------------------------
    def score(self, X: np.ndarray) -> np.ndarray:
        """Fused novelty score in [0, 1] (benign percentile)."""
        Z = self._project(X)
        return self._fuse(self._to_percentiles(self._raw_scores(Z)))

    def components(self, X: np.ndarray) -> dict[str, np.ndarray]:
        """Per-estimator percentile scores, for the paper's ablation table."""
        Z = self._project(X)
        return self._to_percentiles(self._raw_scores(Z))

    # ------------------------------------------------------------------
    def threshold_for_fpr(self, q: float) -> float:
        """Fused-score threshold giving a benign false-novelty rate of ~q.

        Read straight off the empirical benign reference distribution, so it
        is exact regardless of how many scorers are fused or how correlated
        they are.
        """
        if self._ref_fused is None or len(self._ref_fused) == 0:
            return 1.0 - q
        return float(np.quantile(self._ref_fused, 1.0 - q, method="higher"))

    def flag(self, X: np.ndarray) -> np.ndarray:
        return self.score(X) >= self.threshold
