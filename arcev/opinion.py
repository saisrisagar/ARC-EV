"""Opinion Dynamics consensus and anticipatory cascade prevention (N4).

The base paper derives a per-station "opinion" -- a health value in [0, 1]
produced by a Local Outlier Factor over six host features -- and merges
neighbouring opinions by Opinion Dynamics so that operators can see which
charging zone is affected.  We reimplement that faithfully, both because it
is the right way to aggregate distributed health evidence and because it
gives us an honest baseline to compare against.

Then we extend it.  In the paper's second experimental case a denial of
service takes down CS-1, its neighbours lose contact, their own opinions
collapse, and CS-2 falls too.  The system *observes* the cascade; it never
interrupts it.  ARC-EV adds a propagation predictor: a sharp, sustained
collapse in one station's opinion is treated as evidence that its
neighbourhood is about to be attacked, and those neighbours are pre-hardened
with a cheap countermeasure *before* traffic arrives.  Because the
pre-emptive action is chosen to be low-collateral, being wrong is cheap,
while being right removes the mitigation-install delay from the critical
path -- which is precisely the delay that lets a cascade succeed.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field

import numpy as np
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler


# --------------------------------------------------------------------------
# Local opinion: the base paper's LOF over six host-health features
# --------------------------------------------------------------------------
@dataclass
class HostHealthModel:
    """Local Outlier Factor over (cpu, mem, disk, rtt, ttl, packet-loss)."""

    n_neighbors: int = 15
    contamination: float = 0.05
    random_state: int = 42

    scaler: StandardScaler = field(default=None, init=False, repr=False)
    lof: LocalOutlierFactor = field(default=None, init=False, repr=False)
    _ref: np.ndarray = field(default=None, init=False, repr=False)
    fitted: bool = field(default=False, init=False)

    def fit(self, X_benign: np.ndarray) -> "HostHealthModel":
        X = np.atleast_2d(np.asarray(X_benign, dtype=np.float64))
        if len(X) < 5:
            return self
        self.scaler = StandardScaler().fit(X)
        Z = self.scaler.transform(X)
        k = int(min(self.n_neighbors, max(2, len(Z) - 1)))
        self.lof = LocalOutlierFactor(
            n_neighbors=k, novelty=True, contamination=self.contamination, n_jobs=1
        ).fit(Z)
        self._ref = np.sort(-self.lof.score_samples(Z))
        self.fitted = True
        return self

    def opinion(self, x: np.ndarray) -> float:
        """Health opinion in [0, 1]; 1 is perfectly healthy."""
        if not self.fitted:
            return 1.0
        Z = self.scaler.transform(np.atleast_2d(np.asarray(x, dtype=np.float64)))
        s = float(-self.lof.score_samples(Z)[0])
        pct = float(np.searchsorted(self._ref, s, side="left") / max(1, len(self._ref)))
        return float(np.clip(1.0 - pct, 0.0, 1.0))


# --------------------------------------------------------------------------
# Opinion Dynamics consensus
# --------------------------------------------------------------------------
@dataclass
class OpinionDynamics:
    """Bounded-confidence consensus over a station neighbourhood graph.

    Each station moves its opinion towards the mean of the neighbours whose
    opinions lie within a confidence radius ``epsilon``.  Opinions further
    away than that are not averaged in, so a single compromised station does
    not quietly drag a healthy neighbourhood down with it -- instead the
    society fragments into groups, which is the property the base paper uses
    to localise an incident to a charging zone.
    """

    epsilon: float = 0.35
    inertia: float = 0.5     # weight kept on a station's own measurement

    def consensus(
        self,
        local: dict[str, float],
        neighbours: dict[str, list[str]],
    ) -> dict[str, float]:
        out: dict[str, float] = {}
        for sid, xi in local.items():
            peers = [
                local[n]
                for n in neighbours.get(sid, [])
                if n in local and abs(local[n] - xi) <= self.epsilon
            ]
            if not peers:
                out[sid] = xi
                continue
            neigh_mean = float(np.mean(peers))
            out[sid] = self.inertia * xi + (1.0 - self.inertia) * neigh_mean
        return out

    @staticmethod
    def zone_opinion(
        opinions: dict[str, float], zones: dict[str, str]
    ) -> dict[str, float]:
        grouped: dict[str, list[float]] = defaultdict(list)
        for sid, val in opinions.items():
            grouped[zones[sid]].append(val)
        return {z: float(np.mean(v)) for z, v in grouped.items()}

    @staticmethod
    def global_opinion(zone_ops: dict[str, float]) -> float:
        return float(np.mean(list(zone_ops.values()))) if zone_ops else 1.0


# --------------------------------------------------------------------------
# Anticipatory cascade prediction  (the ARC-EV extension)
# --------------------------------------------------------------------------
@dataclass
class CascadePredictor:
    """Predicts which stations a spreading incident will reach next.

    Trigger condition: a station's opinion has both fallen below
    ``collapse_level`` and been falling at more than ``collapse_rate`` per
    second over the observation window.  Level alone is not enough -- a
    chronically noisy station sits low without spreading -- and rate alone
    fires on harmless transients.  Requiring both keeps the pre-emptive
    action rare enough that its collateral cost stays negligible.
    """

    window: int = 6
    collapse_level: float = 0.55
    collapse_rate: float = 0.9        # opinion units lost per second
    cooldown_ticks: int = 40

    _hist: dict[str, deque] = field(default_factory=dict, init=False, repr=False)
    _last_fired: dict[str, int] = field(default_factory=dict, init=False, repr=False)
    predictions: int = field(default=0, init=False)

    def update(self, opinions: dict[str, float]) -> None:
        for sid, val in opinions.items():
            h = self._hist.setdefault(sid, deque(maxlen=self.window))
            h.append(val)

    def collapsing(self, sid: str, dt: float) -> bool:
        h = self._hist.get(sid)
        if h is None or len(h) < self.window:
            return False
        drop = h[0] - h[-1]
        rate = drop / max(1e-9, (len(h) - 1) * dt)
        return h[-1] <= self.collapse_level and rate >= self.collapse_rate

    def at_risk(
        self,
        opinions: dict[str, float],
        neighbours: dict[str, list[str]],
        tick: int,
        dt: float,
    ) -> list[tuple[str, str]]:
        """Return (station_to_harden, source_of_evidence) pairs."""
        self.update(opinions)
        out: list[tuple[str, str]] = []
        for sid in list(opinions):
            if not self.collapsing(sid, dt):
                continue
            for nb in neighbours.get(sid, []):
                if nb not in opinions:
                    continue
                if tick - self._last_fired.get(nb, -10**9) < self.cooldown_ticks:
                    continue
                self._last_fired[nb] = tick
                self.predictions += 1
                out.append((nb, sid))
        return out
