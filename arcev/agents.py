"""The six ARC-EV defence agents.

    1. MonitoringAgent      observes the station and publishes telemetry
    2. DetectionAgent       conformal + novelty classification of the window
    3. InvestigationAgent   accumulates evidence over time before acting
    4. PlanningAgent        chooses a response by expected-cost minimisation (N2)
    5. SafetyAgent          vetoes or downgrades physically unsafe responses (N3)
    6. RecoveryAgent        verifies containment and rolls back false positives

Agents 4 and 5 are where ARC-EV departs most sharply from prior work.  A
conventional pipeline maps a detected class straight onto a fixed
countermeasure.  ARC-EV instead asks which action minimises *total* expected
cost -- damage the attack will do if under-mitigated, plus damage the
response itself will do to a paying customer -- and then checks the winner
against physical safety constraints that can override it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .config import ResponseConfig, SimConfig
from .detect.detector import Decision
from .labels import BENIGN
from .response import ESCALATION, ISOLATE, MONITOR, downgrade, spec
from .station import ChargingStation


# ==========================================================================
# 1. Monitoring
# ==========================================================================
class MonitoringAgent:
    """Collects station telemetry and publishes it to the CSMS."""

    def __init__(self, station: ChargingStation) -> None:
        self.station = station
        self.published = 0

    def observe(self, tick: int, bus, telemetry) -> None:
        # A station that is offline or isolated publishes nothing.  The CSMS
        # must infer its state from the silence, which is what makes the
        # cascade in the base paper's EC-2 observable at all.
        if not self.station.responsive:
            return
        bus.publish(
            topic="telemetry",
            sender=self.station.id,
            payload={"tick": tick, "telemetry": telemetry},
            tick=tick,
        )
        self.published += 1


# ==========================================================================
# 2. Detection
# ==========================================================================
class DetectionAgent:
    """Runs the conformal + novelty detector on one traffic window."""

    def __init__(self, detector) -> None:
        self.detector = detector
        self.calls = 0
        self.latencies: list[float] = []

    def classify(self, features: np.ndarray) -> Decision:
        d = self.detector.decide(features)
        self.calls += 1
        self.latencies.append(d.latency_ms)
        return d


# ==========================================================================
# 3. Investigation
# ==========================================================================
@dataclass
class Evidence:
    """Sequential evidence state for one station."""

    log_odds: float = 0.0
    consecutive_attack: int = 0
    consecutive_benign: int = 0
    last_label: str = BENIGN


class InvestigationAgent:
    """Accumulates detection evidence over time before authorising action.

    A single anomalous window is weak evidence: EVSE traffic is bursty and
    one bad measurement should not disconnect a customer.  This agent
    integrates successive detections as a decaying sum of log-odds, so
    sustained evidence crosses the action threshold quickly while isolated
    blips decay away.  This is what keeps ARC-EV's false-positive service
    cost low without dulling its reaction to a real flood.
    """

    def __init__(self, cfg: ResponseConfig) -> None:
        self.cfg = cfg
        self.state: dict[str, Evidence] = {}

    @staticmethod
    def _logit(p: float) -> float:
        p = float(np.clip(p, 1e-6, 1 - 1e-6))
        return math.log(p / (1 - p))

    @staticmethod
    def _sigmoid(x: float) -> float:
        return 1.0 / (1.0 + math.exp(-float(np.clip(x, -30, 30))))

    def investigate(self, station_id: str, d: Decision) -> tuple[float, Evidence]:
        ev = self.state.setdefault(station_id, Evidence())
        prior = self._logit(self.cfg.evidence_prior)

        ev.log_odds = self.cfg.evidence_decay * ev.log_odds + (
            self._logit(d.p_attack) - prior
        )

        if d.is_attack:
            ev.consecutive_attack += 1
            ev.consecutive_benign = 0
        else:
            ev.consecutive_benign += 1
            ev.consecutive_attack = 0
        ev.last_label = d.label

        return self._sigmoid(prior + ev.log_odds), ev


# ==========================================================================
# 4. Planning  -- expected-cost minimisation (N2)
# ==========================================================================
@dataclass
class Plan:
    action: str
    expected_cost: float
    breakdown: dict[str, tuple[float, float, float]]
    p_attack: float
    severity: float
    rationale: str


class PlanningAgent:
    """Selects the response that minimises total expected cost.

    For a planning horizon of H ticks, an action `a` with efficacy e(a),
    install time t(a) and collateral c(a) incurs

        damage(a)     = p * sigma * D * dt * [ t(a) + (H - t(a)) * (1 - e(a)) ]
        collateral(a) = c(a) * S * dt * H
        cost(a)       = damage(a) + collateral(a)

    where p is the calibrated attack probability and sigma the severity of the
    named class.  Two consequences are worth stating because they are exactly
    the behaviours a fixed rule cannot produce:

    * when p is low, every disruptive action is dominated by MONITOR, so the
      system does nothing and costs the customer nothing;
    * when p and sigma are both high, the install delay t(a) is paid in full
      damage, so a slower-but-stronger filter can lose to a faster weaker one.

    The calibration of p by conformal prediction (N1) is what makes this
    arithmetic meaningful; with an overconfident softmax score the same
    formula would isolate stations on noise.
    """

    def __init__(self, cfg: ResponseConfig, sim: SimConfig) -> None:
        self.cfg = cfg
        self.sim = sim

    def plan(self, p_attack: float, severity: float) -> Plan:
        H = self.sim.planning_horizon_ticks
        dt = self.sim.dt
        breakdown: dict[str, tuple[float, float, float]] = {}

        best, best_cost = MONITOR, math.inf
        for name in ESCALATION:
            s = spec(name)
            t_i = min(s.install_ticks, H)
            exposed = t_i + (H - t_i) * (1.0 - s.efficacy)
            damage = p_attack * severity * self.cfg.damage_scale * dt * exposed
            collateral = s.service_cost * self.cfg.service_scale * dt * H
            total = damage + collateral
            breakdown[name] = (damage, collateral, total)
            if total < best_cost:
                best, best_cost = name, total

        return Plan(
            action=best,
            expected_cost=best_cost,
            breakdown=breakdown,
            p_attack=p_attack,
            severity=severity,
            rationale=(
                f"p_attack={p_attack:.3f}, severity={severity:.2f}: "
                f"{best} minimises expected cost at {best_cost:.4f}"
            ),
        )


# ==========================================================================
# 5. Safety  -- constrained action selection (N3)
# ==========================================================================
@dataclass
class SafetyVerdict:
    approved_action: str
    original_action: str
    downgraded: bool
    ramp_down: bool
    reason: str


class SafetyAgent:
    """Enforces constraints that the cost model alone cannot express.

    In EV charging the defence can itself cause physical harm.  Disconnecting
    a station that is delivering 50 kW strands a customer and stresses the
    vehicle's charging electronics; the base paper explicitly warns that an
    unexpected EVSE shutdown "may cause unforeseen damage to connected EVs".
    A pure expected-cost argument will occasionally accept that harm, so the
    safety agent sits downstream of the planner with authority to downgrade:

      S1  isolation demands near-certainty (high p_attack *and* high severity);
      S2  a session above the safe-interrupt power must be ramped down before
          any session-stopping action is permitted;
      S3  a highly disruptive action against an actively charging vehicle
          requires confidence above the disruptive threshold.

    Every downgrade is recorded, so the paper can report how many unsafe
    interruptions the constraint layer actually prevented.
    """

    def __init__(self, cfg: ResponseConfig, enabled: bool = True) -> None:
        self.cfg = cfg
        self.enabled = enabled
        self.downgrades = 0
        self.ramp_downs = 0
        self.log: list[SafetyVerdict] = []

    def validate(
        self, station: ChargingStation, plan: Plan
    ) -> SafetyVerdict:
        action = plan.action
        original = action
        reason = "no constraint triggered"
        ramp = False

        if not self.enabled:
            v = SafetyVerdict(action, original, False, False, "safety layer disabled")
            self.log.append(v)
            return v

        charging = (
            station.session is not None
            and station.session.active
            and station.session.power_kw > self.cfg.safe_interrupt_kw
        )

        # S1 - isolation demands near-certainty.
        if action == ISOLATE and (
            plan.p_attack < self.cfg.isolate_min_p_attack
            or plan.severity < self.cfg.isolate_min_severity
        ):
            action = downgrade(action)
            reason = (
                f"S1: isolation needs p>={self.cfg.isolate_min_p_attack:.2f} and "
                f"severity>={self.cfg.isolate_min_severity:.2f}; "
                f"had p={plan.p_attack:.3f}, sigma={plan.severity:.2f}"
            )

        # S2 - never cut a vehicle that is drawing significant power.
        if action == ISOLATE and charging:
            if not station.ramping_down:
                station.begin_ramp_down()
                self.ramp_downs += 1
                ramp = True
            action = downgrade(action)
            reason = (
                f"S2: session at {station.session.power_kw:.1f} kW exceeds the "
                f"{self.cfg.safe_interrupt_kw:.1f} kW safe-interrupt limit; "
                "ramping down before any disconnection"
            )

        # S3 - disruptive actions against a charging vehicle need confidence.
        if (
            charging
            and spec(action).service_cost >= self.cfg.disruptive_service_cost
            and plan.p_attack < self.cfg.disruptive_min_p_attack
        ):
            action = downgrade(action)
            reason = (
                f"S3: collateral {spec(action).service_cost:.2f} too high for "
                f"p={plan.p_attack:.3f} while a vehicle is charging"
            )

        if action != original:
            self.downgrades += 1

        v = SafetyVerdict(action, original, action != original, ramp, reason)
        self.log.append(v)
        return v


# ==========================================================================
# 6. Recovery and verification
# ==========================================================================
@dataclass
class ContainmentState:
    hold: int = 0
    contained_tick: int | None = None
    detected_tick: int | None = None
    responded_tick: int | None = None


class RecoveryAgent:
    """Verifies containment against the deadline and rolls back false alarms.

    Containment is not "the detector said so": residual attack traffic must
    stay below a fraction of its own peak for a sustained hold window.  Once
    a station has been quiet for long enough, countermeasures carrying
    collateral cost are lifted, so a false positive costs bounded service
    time rather than permanent degradation -- and the rollback latency is
    itself a reported metric.
    """

    def __init__(self, sim: SimConfig, cfg: ResponseConfig) -> None:
        self.sim = sim
        self.cfg = cfg
        self.state: dict[str, ContainmentState] = {}
        self.rollbacks = 0

    def verify(self, station: ChargingStation, tick: int) -> ContainmentState:
        st = self.state.setdefault(station.id, ContainmentState())

        if station.state == "OFFLINE":
            # A station that has been knocked out has not contained anything.
            st.hold = 0
            st.contained_tick = None
            return st

        if station.peak_raw_attack_pps > 0.0:
            if station.contained(self.sim.containment_ratio):
                st.hold += 1
                if (
                    st.hold >= self.sim.containment_hold_ticks
                    and st.contained_tick is None
                ):
                    # Credit containment to the first tick of the hold window.
                    st.contained_tick = tick - self.sim.containment_hold_ticks + 1
            else:
                st.hold = 0
                st.contained_tick = None
        return st

    def maybe_rollback(self, station: ChargingStation, consecutive_benign: int) -> bool:
        """Lift countermeasures once evidence of attack has gone away."""
        if consecutive_benign < self.cfg.rollback_after_benign:
            return False
        if station.under_attack:
            return False
        # Pre-emptive countermeasures are deliberately installed on a healthy
        # station, so "the station looks healthy" is not evidence against
        # them; they expire on their own timer instead.
        revocable = [m for m in station.mitigations if not m.preemptive]
        if not revocable:
            return False
        station.mitigations = [m for m in station.mitigations if m.preemptive]
        station.ramping_down = False
        self.rollbacks += 1
        return True
