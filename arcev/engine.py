"""The ARC-EV discrete-time simulation engine (N5).

Everything in the framework meets here.  Each 50 ms tick advances station
physics, publishes telemetry over the bus, runs the detection and response
pipeline on its own slower cadence, folds health opinions together at the
CSMS, and checks whether containment has actually been achieved.

Because the loop is closed, defence quality shows up as *physics*: a slow or
timid response leaves attack traffic on the wire for longer, which drops more
legitimate OCPP requests, derates more charging power, and eventually kills
the controller.  Nothing is scored by assertion.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import attacks as scen
from .agents import (
    DetectionAgent,
    InvestigationAgent,
    MonitoringAgent,
    PlanningAgent,
    RecoveryAgent,
    SafetyAgent,
)
from .bus import MessageBus
from .config import Config, DEFAULT
from .csms import CSMS
from .data import Pool
from .labels import BENIGN, severity
from .opinion import CascadePredictor, HostHealthModel, OpinionDynamics
from .response import BLOCK_SOURCE, MONITOR, RATE_LIMIT
from .station import OFFLINE, ChargingSession, ChargingStation


# ==========================================================================
# Defence configurations under comparison
# ==========================================================================
@dataclass(frozen=True)
class DefenseMode:
    name: str
    detect: bool = True
    respond: bool = True
    risk_planner: bool = True
    investigation: bool = True
    safety: bool = True
    anticipatory: bool = True
    paper_lof: bool = False       # detect via host-opinion only (base paper)
    label: str = ""


MODES: dict[str, DefenseMode] = {
    "arcev": DefenseMode("arcev", label="ARC-EV (full)"),
    "no-safety": DefenseMode("no-safety", safety=False, label="ARC-EV without safety layer (N3 ablation)"),
    "no-anticipate": DefenseMode("no-anticipate", anticipatory=False, label="ARC-EV without anticipation (N4 ablation)"),
    "no-risk": DefenseMode("no-risk", risk_planner=False, label="ARC-EV without risk planner (N2 ablation)"),
    "static": DefenseMode(
        "static", risk_planner=False, investigation=False, safety=False,
        anticipatory=False, label="Static rule-based response (typical prior work)",
    ),
    "paper": DefenseMode(
        "paper", detect=True, respond=False, risk_planner=False,
        investigation=False, safety=False, anticipatory=False, paper_lof=True,
        label="Base paper: LOF + Opinion Dynamics, detection only",
    ),
    "none": DefenseMode(
        "none", detect=False, respond=False, risk_planner=False,
        investigation=False, safety=False, anticipatory=False,
        label="No defence",
    ),
}


# ==========================================================================
# Results
# ==========================================================================
@dataclass
class StationOutcome:
    station_id: str
    attack_type: str | None
    attack_start_tick: int | None = None
    detected_tick: int | None = None
    responded_tick: int | None = None
    contained_tick: int | None = None
    detected_label: str | None = None
    correct_label: bool = False
    actions: list[tuple[int, str]] = field(default_factory=list)
    went_offline: bool = False
    unsafe_interruptions: int = 0
    dropped_requests: float = 0.0
    energy_delivered_kwh: float = 0.0
    energy_lost_kwh: float = 0.0
    attack_exposure: float = 0.0
    false_positive_ticks: int = 0
    overloading: bool = False
    dropped_by_defense: float = 0.0


@dataclass
class EpisodeResult:
    mode: str
    scenario: str
    dt: float
    ticks: int
    outcomes: dict[str, StationOutcome]
    timeline: list[dict]
    csms_timeline: list[dict]
    detection_latencies_ms: list[float]
    safety_downgrades: int = 0
    safety_ramp_downs: int = 0
    anticipatory_actions: int = 0
    rollbacks: int = 0
    audit_ok: bool = True


# ==========================================================================
# Simulation
# ==========================================================================
class Simulation:
    """A charging network under attack, with a configurable defence."""

    def __init__(
        self,
        pool: Pool,
        detector,
        mode: str = "arcev",
        n_stations: int = 3,
        stations_per_zone: int = 3,
        cfg: Config = DEFAULT,
        seed: int = 0,
    ) -> None:
        self.pool = pool
        self.detector = detector
        self.mode = MODES[mode]
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)

        # --- build the charging network -----------------------------
        self.stations: dict[str, ChargingStation] = {}
        self.zones: dict[str, str] = {}
        for i in range(n_stations):
            sid = f"CS-{i + 1}"
            zone = f"Z{i // stations_per_zone + 1}"
            self.stations[sid] = ChargingStation(
                sid, zone, cfg.station, cfg.sim.dt, self.rng
            )
            self.zones[sid] = zone

        # Stations in the same zone are neighbours (they monitor each other).
        self.neighbours: dict[str, list[str]] = {}
        for sid, z in self.zones.items():
            self.neighbours[sid] = [
                o for o, oz in self.zones.items() if oz == z and o != sid
            ]
        for sid, st in self.stations.items():
            st.neighbours = [self.stations[n] for n in self.neighbours[sid]]

        # --- feature index -------------------------------------------
        self._rows: dict[str, np.ndarray] = {
            c: np.where(pool.y == c)[0] for c in pool.classes
        }

        # --- agents ---------------------------------------------------
        self.bus = MessageBus(cfg.bus.latency_ticks, cfg.bus.drop_probability)
        self.monitors = {s: MonitoringAgent(st) for s, st in self.stations.items()}
        self.detection = DetectionAgent(detector)
        self.investigation = InvestigationAgent(cfg.response)
        self.planning = PlanningAgent(cfg.response, cfg.sim)
        self.safety = SafetyAgent(cfg.response, enabled=self.mode.safety)
        self.recovery = RecoveryAgent(cfg.sim, cfg.response)

        self.host_model = HostHealthModel()
        self.csms = CSMS(
            stations=self.stations,
            neighbours=self.neighbours,
            zones=self.zones,
            dt=cfg.sim.dt,
            host_model=self.host_model,
            od=OpinionDynamics(),
            predictor=CascadePredictor(),
            anticipatory=self.mode.anticipatory,
        )

        self.anticipatory_actions = 0

    # ------------------------------------------------------------------
    def _sample_features(self, label: str) -> np.ndarray:
        idx = self._rows.get(label)
        if idx is None or len(idx) == 0:
            idx = self._rows[BENIGN]
        return self.pool.X[self.rng.choice(idx)]

    def _observed_label(self, st: ChargingStation) -> str:
        """What the traffic actually looks like at the station right now.

        If mitigation is removing nearly all of the attack, the station's
        network interface genuinely sees benign traffic again.  Modelling that
        is what closes the loop: it lets the detector notice the attack is
        gone, which is what drives verification and rollback.
        """
        if not st.under_attack:
            return BENIGN
        if st.residual_fraction < self.cfg.sim.containment_ratio:
            return BENIGN
        return st.attack_type

    # ------------------------------------------------------------------
    def _warmup(self, seconds: float = 3.0) -> None:
        """Run the network attack-free to fit the host-health model."""
        feats = []
        n = int(seconds / self.cfg.sim.dt)
        for t in range(n):
            for st in self.stations.values():
                feats.append(st.step(t).host_features())
        self.host_model.fit(np.array(feats))

        # Reset every station so warm-up does not pollute the measurements.
        for st in self.stations.values():
            st.history.clear()
            st.dropped_requests = 0.0
            st.energy_delivered_kwh = 0.0
            st.energy_lost_kwh = 0.0
            st.dropped_by_defense = 0.0
            st.dropped_by_congestion = 0.0
            st.offline_ticks = 0
            st.unsafe_interruptions = 0
            st.attack_exposure = 0.0
            st.peak_attack_pps = 0.0
            st.peak_raw_attack_pps = 0.0
            st._overload_ticks = 0

    # ------------------------------------------------------------------
    def run(self, scenario: scen.Scenario, with_sessions: bool = True) -> EpisodeResult:
        cfg, dt = self.cfg, self.cfg.sim.dt
        n_ticks = int(scenario.duration_s / dt)

        self._warmup()

        if with_sessions:
            for i, st in enumerate(self.stations.values()):
                st.session = ChargingSession(
                    user_id=f"USER-{i + 1}",
                    target_kwh=999.0,          # charge for the whole episode
                    power_kw=cfg.station.max_power_kw,
                )

        outcomes = {
            sid: StationOutcome(sid, None) for sid in self.stations
        }
        timeline: list[dict] = []

        pending = sorted(scenario.events, key=lambda e: e.t)
        cascade_fired: set[str] = set()
        adaptive_state: dict[str, dict] = {}

        for tick in range(n_ticks):
            t = tick * dt

            # -- 1. scheduled attacks --------------------------------
            while pending and pending[0].t <= t:
                e = pending.pop(0)
                st = self.stations[e.station_id]
                st.start_attack(e.attack_type, tick)
                o = outcomes[e.station_id]
                o.attack_type, o.attack_start_tick = e.attack_type, tick
                self.csms.audit.append(tick, e.station_id, "attack-start",
                                       {"type": e.attack_type})

            # -- 2. cascade spreading --------------------------------
            if scenario.cascade:
                self._step_cascade(scenario, tick, pending, cascade_fired)

            # -- 3. adaptive attacker --------------------------------
            if scenario.adaptive:
                self._step_adaptive(scenario, tick, adaptive_state)

            # -- 4. physics ------------------------------------------
            teles = {}
            for sid, st in self.stations.items():
                teles[sid] = st.step(tick)
                if st.state == OFFLINE:
                    outcomes[sid].went_offline = True

            # -- 5. telemetry publication ----------------------------
            for sid, mon in self.monitors.items():
                mon.observe(tick, self.bus, teles[sid])

            # -- 6. CSMS collection and consensus --------------------
            if tick % cfg.sim.csms_poll_every == 0:
                self.csms.collect(tick, self.bus.deliver(tick))
                self.csms.consense(tick)

                if self.mode.paper_lof:
                    self._paper_detection(tick, outcomes)

                for target, _src in self.csms.predict_cascade(tick):
                    st = self.stations[target]
                    # Only pre-harden a station that is not already dealing
                    # with an incident of its own; hardening the station that
                    # raised the alarm would confuse anticipation with reaction.
                    if st.under_attack or not st.responsive:
                        continue
                    if self.mode.respond and not st.mitigations:
                        st.apply(
                            RATE_LIMIT,
                            reason="anticipatory pre-hardening",
                            preemptive=True,
                            ttl_ticks=int(4.0 / cfg.sim.dt),
                        )
                        outcomes[target].actions.append((tick, "pre-harden:rate-limit"))
                        self.anticipatory_actions += 1

            # -- 7. detection and response ---------------------------
            decisions = {}
            if self.mode.detect and not self.mode.paper_lof and tick % cfg.sim.detect_every == 0:
                decisions = self._detect_and_respond(tick, outcomes)

            # -- 8. containment verification -------------------------
            for sid, st in self.stations.items():
                cs = self.recovery.verify(st, tick)
                o = outcomes[sid]
                if cs.contained_tick is not None and o.contained_tick is None:
                    if o.attack_start_tick is not None:
                        o.contained_tick = cs.contained_tick
                        self.csms.audit.append(tick, sid, "contained", {})

            # -- 9. record -------------------------------------------
            for sid, st in self.stations.items():
                d = decisions.get(sid)
                timeline.append(
                    {
                        "tick": tick,
                        "t": t,
                        "station": sid,
                        "state": st.state,
                        "raw_attack_pps": st.raw_attack_pps,
                        "eff_attack_pps": st.effective_attack_pps,
                        "legit_pps": st.legit_pps,
                        "power_kw": teles[sid].power_kw,
                        "rtt_ms": teles[sid].rtt_ms,
                        "opinion": self.csms.opinion.get(sid, 1.0),
                        "p_attack": d.p_attack if d else None,
                        "label": d.label if d else None,
                        "mitigation": "+".join(m.spec.name for m in st.mitigations),
                    }
                )

        return self._finalise(scenario, n_ticks, outcomes, timeline)

    # ------------------------------------------------------------------
    def _step_cascade(self, scenario, tick, pending, fired) -> None:
        """Spread the attack once a station stops responding.

        This reproduces the base paper's EC-2: the loss of CS-1 is what
        exposes CS-2.  Queueing onto `pending` (not the scenario's own event
        list) is what makes the newly scheduled attacks actually fire.
        """
        spec_c = scenario.cascade
        for sid, st in self.stations.items():
            if sid in fired:
                continue
            if spec_c.trigger == "timed":
                # Campaign moves on schedule once this station is attacked.
                if not st.under_attack:
                    continue
            elif st.state != OFFLINE:
                continue
            fired.add(sid)
            for nb in self.neighbours[sid][: spec_c.max_targets]:
                if self.stations[nb].under_attack:
                    continue
                if any(e.station_id == nb for e in pending):
                    continue
                pending.append(
                    scen.AttackEvent(
                        (tick * self.cfg.sim.dt) + spec_c.delay_s,
                        nb,
                        spec_c.attack_type,
                    )
                )
        pending.sort(key=lambda e: e.t)

    def _step_adaptive(self, scenario, tick, state) -> None:
        a = scenario.adaptive
        for sid, st in self.stations.items():
            s = state.setdefault(sid, {"cycles": 0, "resume_tick": None,
                                       "type": None})
            if s["resume_tick"] is not None and tick >= s["resume_tick"]:
                st.start_attack(s["type"], tick)
                s["resume_tick"] = None
                continue
            if not st.under_attack:
                continue
            if (
                st.residual_fraction < a.retreat_below
                and st.peak_raw_attack_pps > 0
                and s["cycles"] < a.max_cycles
            ):
                s["type"] = st.attack_type
                s["cycles"] += 1
                s["resume_tick"] = tick + int(a.pause_s / self.cfg.sim.dt)
                st.stop_attack()

    # ------------------------------------------------------------------
    def _paper_detection(self, tick: int, outcomes) -> None:
        """Base-paper detection: an opinion collapse is the only signal."""
        for sid, op in self.csms.opinion.items():
            o = outcomes[sid]
            if o.attack_start_tick is None or o.detected_tick is not None:
                continue
            if op < 0.5:
                o.detected_tick = tick
                o.detected_label = "anomaly"   # the method cannot name it
                o.correct_label = False

    # ------------------------------------------------------------------
    def _detect_and_respond(self, tick: int, outcomes) -> dict:
        decisions = {}
        for sid, st in self.stations.items():
            if not st.responsive:
                continue

            x = self._sample_features(self._observed_label(st))
            d = self.detection.classify(x)
            decisions[sid] = d
            o = outcomes[sid]

            # Sequential evidence, unless the mode acts on single windows.
            if self.mode.investigation:
                p_eff, ev = self.investigation.investigate(sid, d)
                consecutive_benign = ev.consecutive_benign
            else:
                p_eff, consecutive_benign = d.p_attack, 0

            # First correct detection after the attack started.
            if (
                o.attack_start_tick is not None
                and o.detected_tick is None
                and d.is_attack
            ):
                o.detected_tick = tick
                o.detected_label = d.label
                o.correct_label = d.label == o.attack_type
                self.csms.audit.append(
                    tick, sid, "detected",
                    {"label": d.label, "p_attack": round(d.p_attack, 4)},
                )

            # A countermeasure active while nothing is attacking is collateral.
            if not st.under_attack and any(
                m.spec.service_cost > 0 for m in st.mitigations
            ):
                o.false_positive_ticks += self.cfg.sim.detect_every

            if not self.mode.respond:
                continue

            # ---- plan ------------------------------------------------
            sev = severity(d.label) if d.is_attack else 0.0
            if self.mode.risk_planner:
                plan = self.planning.plan(p_eff, sev)
            else:
                # Fixed rule: every detected attack gets the same strong
                # countermeasure, regardless of severity or confidence.  We
                # deliberately give this baseline the *effective* action
                # rather than a weak one, so that the comparison turns on
                # collateral cost and safety -- where the risk model actually
                # earns its keep -- and not on raw containment ability.
                from .agents import Plan
                act = BLOCK_SOURCE if d.is_attack else MONITOR
                plan = Plan(act, 0.0, {}, p_eff, sev, "fixed rule")

            verdict = self.safety.validate(st, plan)
            action = verdict.approved_action

            if action != MONITOR:
                existing = {m.spec.name for m in st.mitigations}
                if action not in existing:
                    st.apply(action, reason=plan.rationale)
                    o.actions.append((tick, action))
                    if o.responded_tick is None:
                        o.responded_tick = tick
                    self.csms.audit.append(
                        tick, sid, "response",
                        {
                            "action": action,
                            "original": verdict.original_action,
                            "downgraded": verdict.downgraded,
                            "reason": verdict.reason,
                        },
                    )

            # ---- rollback -------------------------------------------
            self.recovery.maybe_rollback(st, consecutive_benign)

        return decisions

    # ------------------------------------------------------------------
    def _finalise(self, scenario, n_ticks, outcomes, timeline) -> EpisodeResult:
        for sid, st in self.stations.items():
            o = outcomes[sid]
            o.unsafe_interruptions = st.unsafe_interruptions
            o.dropped_requests = st.dropped_requests
            o.energy_delivered_kwh = st.energy_delivered_kwh
            o.energy_lost_kwh = st.energy_lost_kwh
            o.attack_exposure = st.attack_exposure
            o.overloading = st.overloading
            o.dropped_by_defense = st.dropped_by_defense

        return EpisodeResult(
            mode=self.mode.name,
            scenario=scenario.name,
            dt=self.cfg.sim.dt,
            ticks=n_ticks,
            outcomes=outcomes,
            timeline=timeline,
            csms_timeline=self.csms.timeline,
            detection_latencies_ms=list(self.detection.latencies),
            safety_downgrades=self.safety.downgrades,
            safety_ramp_downs=self.safety.ramp_downs,
            anticipatory_actions=self.anticipatory_actions,
            rollbacks=self.recovery.rollbacks,
            audit_ok=self.csms.audit.verify(),
        )
