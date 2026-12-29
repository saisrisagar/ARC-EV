"""Physical and service model of one EV charging station.

This module is where ARC-EV's containment results come from.  Nothing here
sets attack traffic to zero: traffic rises along an attack-specific ramp,
falls only in proportion to the efficacy of whatever countermeasure has
actually finished installing, and always leaves residual leak-through.  A
station that is overwhelmed for long enough stops responding altogether,
which is how a denial of service propagates to its neighbours.

The station also exposes the six host-health features used by the base paper
(processor, memory, storage, RTT, TTL, packet loss) so that its Local Outlier
Factor detector can be reimplemented and compared on exactly the signals it
was designed for.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import StationConfig
from .labels import attack_pps, attack_rise_s
from .response import Mitigation, spec

# Station lifecycle states
ONLINE = "ONLINE"
DEGRADED = "DEGRADED"
ISOLATED = "ISOLATED"
OFFLINE = "OFFLINE"


@dataclass
class ChargingSession:
    """An energy transaction in progress at a station."""

    user_id: str
    target_kwh: float = 40.0
    power_kw: float = 50.0
    delivered_kwh: float = 0.0
    active: bool = True
    interrupted_unsafely: bool = False

    @property
    def complete(self) -> bool:
        return self.delivered_kwh >= self.target_kwh


@dataclass
class StationTelemetry:
    """One tick of observable station state, as published to the CSMS."""

    tick: int
    legit_pps: float
    attack_pps: float
    total_pps: float
    load_ratio: float
    dropped_pps: float
    cpu: float
    mem: float
    disk: float
    rtt_ms: float
    ttl: float
    packet_loss: float
    power_kw: float
    state: str

    def host_features(self) -> np.ndarray:
        """The 6-feature host-health vector of the base paper."""
        return np.array(
            [self.cpu, self.mem, self.disk, self.rtt_ms, self.ttl, self.packet_loss],
            dtype=np.float64,
        )


class ChargingStation:
    """A single EVSE with traffic, compute, and charging dynamics."""

    def __init__(
        self,
        station_id: str,
        zone: str,
        cfg: StationConfig,
        dt: float,
        rng: np.random.Generator,
    ) -> None:
        self.id = station_id
        self.zone = zone
        self.cfg = cfg
        self.dt = dt
        self.rng = rng

        self.state = ONLINE
        self.neighbours: list[ChargingStation] = []

        # Traffic
        self.legit_pps = cfg.baseline_pps
        self.raw_attack_pps = 0.0        # what the attacker is sending
        self.effective_attack_pps = 0.0  # what survives mitigation
        self.peak_attack_pps = 0.0       # peak of what survived
        self.peak_raw_attack_pps = 0.0   # peak of what the attacker pushed
        self.attack_exposure = 0.0       # integral of surviving attack fraction

        # Attack bookkeeping
        self.attack_type: str | None = None
        self.attack_start_tick: int | None = None

        # Defence
        self.mitigations: list[Mitigation] = []

        # Charging
        self.session: ChargingSession | None = None
        self.ramping_down = False

        # Host resources
        self._disk = cfg.disk_idle

        # Damage counters
        self.dropped_requests = 0.0
        self.dropped_by_defense = 0.0      # legitimate traffic our own defence blocked
        self.dropped_by_congestion = 0.0   # legitimate traffic the attack crowded out
        self.energy_delivered_kwh = 0.0
        self.energy_lost_kwh = 0.0
        self.offline_ticks = 0
        self.unsafe_interruptions = 0

        # Overload persistence, used to decide when the controller dies
        self._overload_ticks = 0
        self._recovery_ticks = 0

        self.history: list[StationTelemetry] = []

    # ------------------------------------------------------------------
    # Attack and defence control
    # ------------------------------------------------------------------
    def start_attack(self, attack_type: str, tick: int) -> None:
        self.attack_type = attack_type
        self.attack_start_tick = tick
        self.peak_attack_pps = 0.0

    def stop_attack(self) -> None:
        self.attack_type = None
        self.attack_start_tick = None

    @property
    def under_attack(self) -> bool:
        return self.attack_type is not None

    def apply(
        self,
        action: str,
        reason: str = "",
        preemptive: bool = False,
        ttl_ticks: int | None = None,
    ) -> Mitigation | None:
        """Install a countermeasure, replacing any weaker one of the same kind."""
        s = spec(action)
        if s.efficacy <= 0 and not s.stops_session:
            return None
        for m in self.mitigations:
            if m.spec.name == action:
                if preemptive is False and m.preemptive:
                    # A prediction has been confirmed by a real detection:
                    # promote the countermeasure so it is no longer on a timer.
                    m.preemptive, m.ttl_ticks = False, None
                return m
        mit = Mitigation(
            spec=s, reason=reason, preemptive=preemptive, ttl_ticks=ttl_ticks
        )
        self.mitigations.append(mit)
        if s.stops_session:
            self._isolate()
        return mit

    def _isolate(self) -> None:
        self.state = ISOLATED
        if self.session and self.session.active:
            # Cutting a session that is still drawing significant power is a
            # physically harmful act; the safety agent (N3) exists to prevent
            # exactly this, and we count every occurrence.
            if self.session.power_kw > self.cfg.max_power_kw * 0.15:
                self.session.interrupted_unsafely = True
                self.unsafe_interruptions += 1
            self.session.active = False

    def begin_ramp_down(self) -> None:
        self.ramping_down = True

    # ------------------------------------------------------------------
    # Derived quantities
    # ------------------------------------------------------------------
    @property
    def total_efficacy(self) -> float:
        """Combined efficacy of all active countermeasures (independent leak)."""
        leak = 1.0
        for m in self.mitigations:
            leak *= 1.0 - m.current_efficacy
        return 1.0 - leak

    @property
    def total_service_cost(self) -> float:
        cost = 0.0
        for m in self.mitigations:
            cost = max(cost, m.current_service_cost)
        return min(1.0, cost)

    @property
    def responsive(self) -> bool:
        """Can the CSMS still reach this station's monitoring agent?"""
        return self.state in (ONLINE, DEGRADED)

    # ------------------------------------------------------------------
    # Per-tick physics
    # ------------------------------------------------------------------
    def step(self, tick: int) -> StationTelemetry:
        for m in self.mitigations:
            m.step()
        # Retire pre-emptive countermeasures whose predicted attack never came.
        self.mitigations = [m for m in self.mitigations if not m.expired]

        # --- legitimate traffic -------------------------------------
        if self.state in (OFFLINE, ISOLATED):
            self.legit_pps = 0.0
        else:
            self.legit_pps = max(
                0.0,
                self.cfg.baseline_pps
                + self.rng.normal(0.0, self.cfg.baseline_jitter),
            )

        # --- attack traffic -----------------------------------------
        if self.under_attack:
            # The attacker keeps sending whether or not the station survives.
            elapsed = (tick - self.attack_start_tick) * self.dt
            rise = max(1e-6, attack_rise_s(self.attack_type))
            ramp = min(1.0, elapsed / rise)
            self.raw_attack_pps = attack_pps(self.attack_type) * ramp
        else:
            self.raw_attack_pps = 0.0

        if self.state == OFFLINE:
            # A dead controller filters nothing.  Treating collapse as though
            # the traffic had gone away would score the attacker's complete
            # success as a defensive win, which is the single most misleading
            # thing a containment metric can do.
            self.effective_attack_pps = self.raw_attack_pps
        elif self.state == ISOLATED:
            # Physically disconnected from the network: nothing reaches it.
            self.effective_attack_pps = 0.0
        else:
            self.effective_attack_pps = self.raw_attack_pps * (
                1.0 - self.total_efficacy
            )
        self.peak_attack_pps = max(self.peak_attack_pps, self.effective_attack_pps)
        self.peak_raw_attack_pps = max(self.peak_raw_attack_pps, self.raw_attack_pps)
        if self.peak_raw_attack_pps > 0:
            # Attack-seconds actually suffered, normalised by full intensity.
            self.attack_exposure += (
                self.effective_attack_pps / self.peak_raw_attack_pps
            ) * self.dt

        # --- congestion ---------------------------------------------
        served_legit = self.legit_pps * (1.0 - self.total_service_cost)
        total = served_legit + self.effective_attack_pps
        load_ratio = total / self.cfg.capacity_pps

        # Two distinct sources of lost service, tracked separately because
        # they attribute blame differently: one is the attacker's doing, the
        # other is the price our own countermeasure charges the customer.
        drop_defense = self.legit_pps - served_legit
        drop_congestion = 0.0
        if total > self.cfg.capacity_pps:
            keep = self.cfg.capacity_pps / total
            drop_congestion = served_legit * (1.0 - keep)
            served_legit *= keep

        dropped = drop_defense + drop_congestion
        self.dropped_requests += dropped * self.dt
        self.dropped_by_defense += drop_defense * self.dt
        self.dropped_by_congestion += drop_congestion * self.dt

        # --- controller survival ------------------------------------
        if self.state not in (OFFLINE, ISOLATED):
            if load_ratio > 1.5:
                self._overload_ticks += 1
            else:
                self._overload_ticks = max(0, self._overload_ticks - 1)

            if self._overload_ticks >= int(1.0 / self.dt):
                # Sustained 1 s of severe overload kills the controller.
                self._go_offline()
            elif load_ratio > 1.0:
                self.state = DEGRADED
            else:
                self.state = ONLINE

        if self.state == OFFLINE:
            self.offline_ticks += 1
            self._recovery_ticks = (
                self._recovery_ticks + 1 if self.total_efficacy > 0.9 else 0
            )
            if self._recovery_ticks >= int(0.5 / self.dt):
                self.state = DEGRADED
                self._overload_ticks = 0
                self._recovery_ticks = 0

        # --- charging -----------------------------------------------
        power = self._step_charging(load_ratio)

        # --- host health features -----------------------------------
        tele = self._telemetry(tick, served_legit, total, load_ratio, dropped, power)
        self.history.append(tele)
        return tele

    # ------------------------------------------------------------------
    def _go_offline(self) -> None:
        self.state = OFFLINE
        if self.session and self.session.active:
            self.session.interrupted_unsafely = True
            self.session.active = False
            self.unsafe_interruptions += 1

    def _step_charging(self, load_ratio: float) -> float:
        s = self.session
        if s is None:
            return 0.0
        if not s.active:
            if not s.complete:
                # The customer came for energy and is not getting it.  This
                # opportunity loss is the dominant damage term when a station
                # is knocked offline or isolated, and omitting it would let a
                # defence "win" by destroying the service it protects.
                self.energy_lost_kwh += self.cfg.max_power_kw * self.dt / 3600.0
            return 0.0

        if self.ramping_down:
            s.power_kw = max(0.0, s.power_kw - self.cfg.ramp_down_kw_per_s * self.dt)

        # A saturated controller cannot run the charging control loop at full
        # rate, so delivered power derates with congestion.
        derate = 1.0 if load_ratio <= 1.0 else max(0.0, 1.0 / load_ratio)
        actual = s.power_kw * derate

        delivered = actual * self.dt / 3600.0
        nominal = s.power_kw * self.dt / 3600.0

        s.delivered_kwh += delivered
        self.energy_delivered_kwh += delivered
        self.energy_lost_kwh += max(0.0, nominal - delivered)

        if s.complete:
            s.active = False
        return actual

    def _telemetry(
        self,
        tick: int,
        served_legit: float,
        total: float,
        load_ratio: float,
        dropped: float,
        power: float,
    ) -> StationTelemetry:
        r = min(2.5, load_ratio)
        n = self.rng.normal

        if self.state == OFFLINE:
            cpu = mem = 0.0
            rtt = 0.0
            ttl = 0.0
            loss = 100.0
        else:
            cpu = float(np.clip(self.cfg.cpu_idle + 82.0 * r + n(0, 1.5), 0, 100))
            mem = float(np.clip(self.cfg.mem_idle + 38.0 * r + n(0, 1.0), 0, 100))
            # RTT grows super-linearly with queueing, the signal the base
            # paper relies on to spot a station in trouble.
            rtt = float(max(0.1, self.cfg.rtt_base_ms * (1.0 + 11.0 * r * r) + n(0, 0.3)))
            ttl = float(self.cfg.ttl_base - (2.0 if r > 1.0 else 0.0) + n(0, 0.2))
            loss = float(np.clip(100.0 * dropped / max(1e-6, self.legit_pps), 0, 100))

        # A neighbour that has gone silent shows up as loss and RTT collapse
        # on this station's links: the cascade signal of the base paper's EC-2.
        dead = [s for s in self.neighbours if not s.responsive]
        if dead and self.state != OFFLINE:
            frac = len(dead) / max(1, len(self.neighbours))
            loss = float(min(100.0, loss + 100.0 * frac))
            rtt = float(rtt * (1.0 + 2.0 * frac))

        self._disk = min(100.0, self._disk + (0.02 if r > 1.0 else 0.0))

        return StationTelemetry(
            tick=tick,
            legit_pps=served_legit,
            attack_pps=self.effective_attack_pps,
            total_pps=total,
            load_ratio=load_ratio,
            dropped_pps=dropped,
            cpu=cpu,
            mem=mem,
            disk=self._disk,
            rtt_ms=rtt,
            ttl=ttl,
            packet_loss=loss,
            power_kw=power,
            state=self.state,
        )

    # ------------------------------------------------------------------
    def contained(self, ratio: float) -> bool:
        """Is surviving attack traffic below `ratio` of what the attacker sends?

        Measured against the peak *raw* intensity, not the peak that got
        through, so a defence cannot claim containment merely by having been
        lucky about when it looked.
        """
        if self.peak_raw_attack_pps <= 0.0:
            return True
        return self.effective_attack_pps <= ratio * self.peak_raw_attack_pps

    @property
    def overloading(self) -> bool:
        """Would this attack, unmitigated, exceed the station's capacity?

        This is the objective test for whether an attack is capable of doing
        service damage at all.  A reconnaissance scan that never approaches
        capacity cannot degrade charging, so demanding that it be "contained"
        measures nothing -- and blocking it costs the customer real service
        for no benefit.  Segmenting results on this property is what lets the
        risk planner's decision to stand down be read as correct rather than
        as a failure.
        """
        return (
            self.peak_raw_attack_pps + self.cfg.baseline_pps
        ) > self.cfg.capacity_pps

    @property
    def residual_fraction(self) -> float:
        if self.peak_raw_attack_pps <= 0.0:
            return 0.0
        return self.effective_attack_pps / self.peak_raw_attack_pps

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"<Station {self.id} zone={self.zone} state={self.state} "
            f"atk={self.effective_attack_pps:.0f}pps>"
        )
