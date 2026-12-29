"""Attack scenarios for the ARC-EV testbed.

Three families are modelled:

``single``
    One station, one attack class.  Used for the timing study: every canonical
    attack is launched many times and detection, response and containment
    latencies are measured.

``cascade``
    The base paper's second experimental case.  A denial of service takes a
    station down; its neighbours lose contact with it, and the attacker then
    turns on those neighbours.  This is the scenario the paper can only watch
    unfold, and the one ARC-EV's anticipatory layer is designed to break.

``adaptive``
    An attacker that notices it is being filtered and backs off below the
    detection threshold before probing again.  Included because a reviewer
    will ask whether the defence merely beats a static adversary.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class AttackEvent:
    """Launch `attack_type` against `station_id` at `t` seconds."""

    t: float
    station_id: str
    attack_type: str


@dataclass
class CascadeSpec:
    """Spread the attack from a first victim to its neighbours.

    ``trigger='offline'`` reproduces the base paper's EC-2 literally: the
    neighbours are attacked only once the first station has actually stopped
    responding.  A defence that keeps the first station alive therefore never
    faces the second wave at all.

    ``trigger='timed'`` models a campaign that moves on schedule whether or
    not the first station fell.  Every defence faces the same second wave, so
    this is the setting in which anticipation can be measured fairly rather
    than being masked by the first station simply surviving.
    """

    delay_s: float = 1.5
    attack_type: str = "syn-flood"
    max_targets: int = 3
    trigger: str = "offline"


@dataclass
class AdaptiveSpec:
    """An attacker that retreats when mitigation bites, then returns.

    When the fraction of its traffic surviving mitigation falls below
    `retreat_below`, the attacker pauses for `pause_s` seconds and resumes.
    A defence that only ever sees one continuous burst never has to prove it
    can re-detect, so this scenario is what makes the recovery and rollback
    logic testable.
    """

    retreat_below: float = 0.25
    pause_s: float = 1.0
    max_cycles: int = 3


@dataclass
class Scenario:
    name: str
    events: list[AttackEvent] = field(default_factory=list)
    cascade: CascadeSpec | None = None
    adaptive: AdaptiveSpec | None = None
    duration_s: float = 30.0
    description: str = ""


# --------------------------------------------------------------------------
# Constructors
# --------------------------------------------------------------------------
def single(attack_type: str, station_id: str = "CS-1",
           start_s: float = 3.0, duration_s: float = 20.0) -> Scenario:
    return Scenario(
        name=f"single/{attack_type}",
        events=[AttackEvent(start_s, station_id, attack_type)],
        duration_s=duration_s,
        description=f"{attack_type} against {station_id} at t={start_s}s",
    )


def cascade(attack_type: str = "syn-flood", station_id: str = "CS-1",
            start_s: float = 3.0, duration_s: float = 30.0,
            delay_s: float = 1.5, trigger: str = "offline") -> Scenario:
    return Scenario(
        name=f"cascade-{trigger}/{attack_type}",
        events=[AttackEvent(start_s, station_id, attack_type)],
        cascade=CascadeSpec(
            delay_s=delay_s, attack_type=attack_type, trigger=trigger
        ),
        duration_s=duration_s,
        description=(
            "Denial of service on one station that spreads to its neighbours "
            "(base paper EC-2)"
        ),
    )


def adaptive(attack_type: str = "syn-flood", station_id: str = "CS-1",
             start_s: float = 3.0, duration_s: float = 30.0) -> Scenario:
    return Scenario(
        name=f"adaptive/{attack_type}",
        events=[AttackEvent(start_s, station_id, attack_type)],
        adaptive=AdaptiveSpec(),
        duration_s=duration_s,
        description="Evasive attacker that retreats when mitigation takes effect",
    )


def multi(attack_types: list[str], station_ids: list[str],
          start_s: float = 3.0, stagger_s: float = 2.0,
          duration_s: float = 30.0) -> Scenario:
    evts = [
        AttackEvent(start_s + i * stagger_s, sid, at)
        for i, (sid, at) in enumerate(zip(station_ids, attack_types))
    ]
    return Scenario(
        name="multi/simultaneous",
        events=evts,
        duration_s=duration_s,
        description="Several stations attacked in a staggered campaign",
    )
