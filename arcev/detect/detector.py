"""ARC-EV hybrid detector: supervised naming + conformal calibration + novelty.

Decision rule (N1)
------------------
For each traffic window we obtain

    p        canonical class probabilities from the gradient-boosted classifier
    C(x)     the conformal prediction set at level alpha
    nu       the benign-referenced novelty score in [0, 1]

and fuse them as follows:

    1.  C(x) = {}                       -> UNKNOWN attack.
        No known class is plausible at the calibrated level.  This is the
        statistically principled zero-day trigger, and unlike a hand-tuned
        softmax cut-off it inherits the conformal coverage guarantee.

    2.  C(x) = {benign} but nu >= tau   -> UNKNOWN attack.
        The supervised model confidently says "benign" while the benign
        density model says this window is unlike any benign traffic it has
        seen.  Empirically this is the dominant failure mode for a genuinely
        novel attack: it does not look like a known attack, so it collapses
        onto the majority class.  Catching it is the whole point of running
        the two views together.

    3.  argmax p = benign and p_attack < theta   -> BENIGN.

    4.  otherwise                       -> KNOWN attack, named by argmax p.

The attack probability handed to the risk planner (N2) combines the
supervised and density evidence with a noisy-OR, so that either channel alone
can raise the alarm but agreement raises it further:

    p_attack_eff = 1 - (1 - p_attack) * (1 - nu_evidence)
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np

from ..labels import BENIGN, UNKNOWN, canon, severity
from .conformal import SplitConformal
from .novelty import NoveltyDetector

KIND_BENIGN = "benign"
KIND_KNOWN = "known-attack"
KIND_UNKNOWN = "unknown-attack"


@dataclass
class Decision:
    """One detection decision for one traffic window."""

    kind: str                     # benign | known-attack | unknown-attack
    label: str                    # canonical class name, or 'unknown-attack'
    p_attack: float               # calibrated, noisy-OR fused attack probability
    top_prob: float               # probability of the named class
    pred_set: list[str]           # conformal prediction set
    set_size: int
    novelty: float                # benign-referenced novelty percentile
    severity: float               # expected damage rate if unmitigated
    latency_ms: float             # wall-clock inference latency

    @property
    def is_attack(self) -> bool:
        return self.kind != KIND_BENIGN

    @property
    def is_unknown(self) -> bool:
        return self.kind == KIND_UNKNOWN


class ARCDetector:
    """Supervised + conformal + novelty detector over canonical EVSE classes."""

    def __init__(
        self,
        booster,
        raw_classes: list[str],
        conformal: SplitConformal,
        novelty: NoveltyDetector,
        novelty_threshold: float | None = None,
        attack_prob_threshold: float = 0.50,
    ) -> None:
        self.booster = booster
        self.raw_classes = [str(c) for c in raw_classes]
        self.conformal = conformal
        self.novelty = novelty
        # Default to the threshold the novelty detector calibrated for itself
        # against held-out benign traffic.
        self.novelty_threshold = float(
            novelty.threshold if novelty_threshold is None else novelty_threshold
        )
        self.attack_prob_threshold = float(attack_prob_threshold)

        self.classes = list(conformal.classes)
        self._proj = self._projection_matrix(self.raw_classes, self.classes)
        self._benign_idx = self.classes.index(BENIGN)

    # ------------------------------------------------------------------
    @staticmethod
    def _projection_matrix(raw: list[str], canon_classes: list[str]) -> np.ndarray:
        """(K_raw, K_canon) 0/1 matrix summing duplicate raw classes together."""
        idx = {c: i for i, c in enumerate(canon_classes)}
        M = np.zeros((len(raw), len(canon_classes)), dtype=np.float64)
        for i, r in enumerate(raw):
            M[i, idx[canon(r)]] = 1.0
        return M

    def canonical_proba(self, X: np.ndarray) -> np.ndarray:
        """Class probabilities over the 16 canonical classes."""
        X = np.atleast_2d(np.asarray(X, dtype=np.float32))
        raw = self.booster.predict_proba(X)
        p = raw @ self._proj
        # Numerical hygiene: probabilities must still sum to one after merging.
        return p / np.clip(p.sum(axis=1, keepdims=True), 1e-12, None)

    # ------------------------------------------------------------------
    def _novelty_evidence(self, nu: np.ndarray) -> np.ndarray:
        """Rescale novelty above the threshold onto [0, 1] evidence."""
        tau = self.novelty_threshold
        return np.clip((nu - tau) / max(1e-9, 1.0 - tau), 0.0, 1.0)

    def decide_batch(self, X: np.ndarray) -> list[Decision]:
        """Run the full fused decision rule on a batch of windows."""
        X = np.atleast_2d(np.asarray(X, dtype=np.float32))

        t0 = time.perf_counter()
        p = self.canonical_proba(X)
        nu = self.novelty.score(X)
        sets_mask = self.conformal.predict_set_mask(p)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(X))

        top_idx = p.argmax(axis=1)
        p_benign = p[:, self._benign_idx]
        p_attack_sup = 1.0 - p_benign
        nu_ev = self._novelty_evidence(nu)
        p_attack_eff = 1.0 - (1.0 - p_attack_sup) * (1.0 - nu_ev)

        out: list[Decision] = []
        for i in range(len(X)):
            members = [c for c, m in zip(self.classes, sets_mask[i]) if m]
            size = len(members)
            top = self.classes[top_idx[i]]

            empty_set = size == 0
            benign_only_but_novel = (
                members == [BENIGN] and nu[i] >= self.novelty_threshold
            )

            if empty_set or benign_only_but_novel:
                kind, label = KIND_UNKNOWN, UNKNOWN
                sev = severity(UNKNOWN) * float(np.clip(0.6 + 0.4 * nu[i], 0, 1))
                pa = float(max(p_attack_eff[i], nu[i]))
            elif top == BENIGN and p_attack_eff[i] < self.attack_prob_threshold:
                kind, label = KIND_BENIGN, BENIGN
                sev = 0.0
                pa = float(p_attack_eff[i])
            else:
                if top == BENIGN:
                    # Benign is the argmax but the fused evidence crossed the
                    # threshold: name the most probable non-benign class.
                    order = np.argsort(-p[i])
                    top = next(
                        self.classes[j] for j in order
                        if self.classes[j] != BENIGN
                    )
                kind, label = KIND_KNOWN, top
                sev = severity(top)
                pa = float(p_attack_eff[i])

            out.append(
                Decision(
                    kind=kind,
                    label=label,
                    p_attack=pa,
                    top_prob=float(p[i, self.classes.index(label)])
                    if label in self.classes
                    else float(p[i].max()),
                    pred_set=members,
                    set_size=size,
                    novelty=float(nu[i]),
                    severity=float(sev),
                    latency_ms=elapsed_ms,
                )
            )
        return out

    def decide(self, x: np.ndarray) -> Decision:
        """Single-window decision (the online path used by the simulator)."""
        return self.decide_batch(np.atleast_2d(x))[0]

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def save(self, path: Path) -> None:
        joblib.dump(
            {
                "raw_classes": self.raw_classes,
                "conformal": self.conformal,
                "novelty": self.novelty,
                "novelty_threshold": self.novelty_threshold,
                "attack_prob_threshold": self.attack_prob_threshold,
            },
            path,
        )

    @classmethod
    def load(cls, path: Path, booster) -> "ARCDetector":
        d = joblib.load(path)
        return cls(
            booster=booster,
            raw_classes=d["raw_classes"],
            conformal=d["conformal"],
            novelty=d["novelty"],
            novelty_threshold=d["novelty_threshold"],
            attack_prob_threshold=d["attack_prob_threshold"],
        )
