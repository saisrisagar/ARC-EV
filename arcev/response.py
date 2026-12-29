"""Response action catalogue and mitigation dynamics (N2 / N3).

Every prior EVSE defense we are aware of treats mitigation as instantaneous
and free: on detection, attack traffic is set to zero.  That assumption is
what makes a 100% containment rate trivially true and therefore meaningless.

ARC-EV models a response the way a real one behaves:

* it takes **time to install** -- a firewall rule, a rate limiter or a BGP
  diversion does not take effect on the same tick it is decided;
* it is **partially effective** -- filters leak, attackers rotate sources;
* it has a **collateral cost** -- every countermeasure that drops attack
  traffic also drops some legitimate OCPP traffic, and isolating a station
  denies service to a paying customer entirely.

Those three properties are what turn containment into something a system has
to *earn*, and they are what the expected-cost planner trades off.
"""

from __future__ import annotations

from dataclasses import dataclass

# Action identifiers
MONITOR = "monitor"
RATE_LIMIT = "rate-limit"
FILTER = "filter"
BLOCK_SOURCE = "block-source"
ISOLATE = "isolate"
RAMP_DOWN = "session-ramp-down"


@dataclass(frozen=True)
class ActionSpec:
    """Static description of a countermeasure."""

    name: str
    efficacy: float          # fraction of attack traffic removed once installed
    install_ticks: int       # ticks before it reaches full efficacy
    service_cost: float      # fraction of legitimate traffic also lost
    stops_session: bool      # does it terminate an active charging session?
    description: str


CATALOGUE: dict[str, ActionSpec] = {
    MONITOR: ActionSpec(
        MONITOR, 0.00, 0, 0.00, False,
        "Continue observing; take no disruptive action.",
    ),
    RATE_LIMIT: ActionSpec(
        RATE_LIMIT, 0.65, 2, 0.05, False,
        "Throttle inbound request rate at the station controller.",
    ),
    FILTER: ActionSpec(
        FILTER, 0.92, 4, 0.12, False,
        "Install a signature filter for the identified attack pattern.",
    ),
    BLOCK_SOURCE: ActionSpec(
        BLOCK_SOURCE, 0.98, 5, 0.18, False,
        "Block the offending source prefixes at the station firewall.",
    ),
    ISOLATE: ActionSpec(
        ISOLATE, 1.00, 1, 1.00, True,
        "Disconnect the station from the charging network entirely.",
    ),
    RAMP_DOWN: ActionSpec(
        RAMP_DOWN, 0.00, 0, 0.00, False,
        "Safely decrease charging power before a disruptive action.",
    ),
}

# Ordered from least to most disruptive; the safety agent downgrades along it.
ESCALATION = [MONITOR, RATE_LIMIT, FILTER, BLOCK_SOURCE, ISOLATE]


@dataclass
class Mitigation:
    """An action in the process of taking effect on a station."""

    spec: ActionSpec
    age_ticks: int = 0
    reason: str = ""

    # A pre-emptive countermeasure is installed on a station that is *not*
    # yet under attack, on the strength of a cascade prediction.  It must
    # therefore carry its own expiry: the recovery agent cannot be allowed to
    # revoke it merely because the station still looks healthy (that is the
    # whole point of it), but nor may it persist indefinitely on a station
    # that was never attacked.  A bounded lifetime resolves both.
    preemptive: bool = False
    ttl_ticks: int | None = None

    def step(self) -> None:
        self.age_ticks += 1

    @property
    def expired(self) -> bool:
        return self.ttl_ticks is not None and self.age_ticks >= self.ttl_ticks

    @property
    def current_efficacy(self) -> float:
        """Efficacy ramps linearly while the countermeasure installs."""
        if self.spec.install_ticks <= 0:
            return self.spec.efficacy
        frac = min(1.0, self.age_ticks / self.spec.install_ticks)
        return self.spec.efficacy * frac

    @property
    def current_service_cost(self) -> float:
        if self.spec.install_ticks <= 0:
            return self.spec.service_cost
        frac = min(1.0, self.age_ticks / self.spec.install_ticks)
        return self.spec.service_cost * frac


def spec(name: str) -> ActionSpec:
    return CATALOGUE[name]


def downgrade(name: str) -> str:
    """Return the next-less-disruptive action in the escalation ladder."""
    if name not in ESCALATION:
        return name
    i = ESCALATION.index(name)
    return ESCALATION[max(0, i - 1)]
