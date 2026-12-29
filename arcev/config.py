"""Central configuration for ARC-EV.

Every tunable lives here so experiments are reproducible and the paper can
report exact parameter values in one table.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]

DATA_NPZ = ROOT / "test_data.npz"
XGB_MODEL = ROOT / "xgboost_evse_attack_model.json"
LABEL_ENCODER = ROOT / "attack_label_encoder.pkl"

ARTIFACTS = ROOT / "artifacts"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
TABLES = RESULTS / "tables"

for _p in (ARTIFACTS, RESULTS, FIGURES, TABLES):
    _p.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42


# --------------------------------------------------------------------------
# Detection stack
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class DetectConfig:
    """Parameters of the conformal + novelty detection stack (N1)."""

    # Split-conformal miscoverage level. alpha=0.05 -> 95% coverage guarantee.
    alpha: float = 0.05

    # Fraction of the labelled pool reserved for conformal calibration.
    # The remainder is the untouched evaluation set.
    calib_fraction: float = 0.35

    # Conditioning mode: 'marginal' | 'class' | 'group'.  See conformal.py --
    # per-class Mondrian is infeasible here (14 of 16 classes hold fewer than
    # the ceil(1/alpha)-1 = 19 calibration points it requires), so ARC-EV
    # conditions on attack family instead.
    conformal_mode: str = "group"

    # Novelty stack: 'fast' (Mahalanobis + kNN, ~0.2 ms) or 'full'
    # (IsolationForest + LOF, ~47 ms -- the base paper's estimator family).
    novelty_mode: str = "fast"
    novelty_fusion: str = "max"
    novelty_contamination: float = 0.02
    lof_neighbors: int = 20
    knn_neighbors: int = 20
    iforest_estimators: int = 150
    pca_components: int = 24

    # The novelty threshold is *calibrated* to this benign false-alarm rate
    # rather than hand-picked; see NoveltyDetector.threshold_for_fpr.
    novelty_target_fpr: float = 0.01

    # Below this calibrated attack probability a window is declared benign.
    attack_prob_threshold: float = 0.50


# --------------------------------------------------------------------------
# Physical / service model of a charging station
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class StationConfig:
    """Physical and service parameters of one charging station."""

    # Network / compute capacity of the station controller, in packets/s.
    capacity_pps: float = 2500.0

    # Baseline legitimate OCPP + telemetry traffic.
    baseline_pps: float = 100.0
    baseline_jitter: float = 8.0

    # Charging electronics.
    max_power_kw: float = 50.0
    ramp_down_kw_per_s: float = 25.0  # safe deceleration rate for the EV

    # Host resource baselines (the 6 features used by the base paper).
    cpu_idle: float = 12.0
    mem_idle: float = 31.0
    disk_idle: float = 44.0
    rtt_base_ms: float = 4.0
    ttl_base: float = 64.0


# --------------------------------------------------------------------------
# Simulation engine
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class SimConfig:
    """Discrete-time engine parameters (N5)."""

    dt: float = 0.05                  # seconds per tick (20 Hz)
    detect_every: int = 4             # run the detector every 4 ticks (200 ms)
    csms_poll_every: int = 10         # CSMS polls stations every 500 ms
    episode_seconds: float = 30.0

    # Containment deadline: the service-level objective the paper reports
    # compliance against.
    containment_deadline_s: float = 2.0

    # A station counts as contained when residual attack traffic stays below
    # this fraction of its peak for `containment_hold_ticks` consecutive ticks.
    containment_ratio: float = 0.05
    containment_hold_ticks: int = 10

    # Planner lookahead used by the expected-cost model (N2).
    planning_horizon_ticks: int = 40


# --------------------------------------------------------------------------
# Message bus
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class BusConfig:
    """In-process stand-in for the MQTT broker of the base paper's testbed."""

    latency_ticks: int = 1     # one-tick delivery delay (~50 ms)
    drop_probability: float = 0.0


@dataclass(frozen=True)
class ResponseConfig:
    """Expected-cost model (N2) and safety constraints (N3)."""

    # Cost units.  Damage accrues at `damage_scale` per second at severity 1
    # with the attack fully unmitigated; collateral accrues at
    # `service_scale` per second at total loss of legitimate service.  Their
    # ratio is the only thing that matters, and it encodes the operator's
    # stated tolerance: here, one second of a maximal attack is worth about
    # three seconds of denied service.
    damage_scale: float = 1.0
    service_scale: float = 0.35

    # Temporal evidence accumulation in the investigation agent.
    evidence_decay: float = 0.75
    evidence_prior: float = 0.02

    # --- safety constraints (N3) --------------------------------------
    # Above this power an active session must not be cut abruptly; the EV and
    # the charging electronics need a controlled ramp-down first.
    safe_interrupt_kw: float = 7.4
    ramp_down_grace_ticks: int = 8
    # Isolation is irreversible for the customer, so it demands near-certainty.
    isolate_min_p_attack: float = 0.90
    isolate_min_severity: float = 0.85
    # Any highly disruptive action needs this confidence while a car charges.
    disruptive_min_p_attack: float = 0.70
    disruptive_service_cost: float = 0.50

    # --- recovery ------------------------------------------------------
    # Consecutive benign detections before countermeasures are rolled back.
    rollback_after_benign: int = 12


@dataclass(frozen=True)
class Config:
    detect: DetectConfig = field(default_factory=DetectConfig)
    station: StationConfig = field(default_factory=StationConfig)
    sim: SimConfig = field(default_factory=SimConfig)
    bus: BusConfig = field(default_factory=BusConfig)
    response: ResponseConfig = field(default_factory=ResponseConfig)
    seed: int = RANDOM_SEED


DEFAULT = Config()
