"""Timing and damage metrics for ARC-EV episodes (N5).

The base paper reports no timing at all.  These are the quantities that let
ARC-EV make a claim it cannot: not merely that an attack was noticed, but
that it was stopped, how quickly, and at what cost to the customer.

    MTTD   attack launch  -> first correct detection
    MTTR   detection      -> containment
    T_total attack launch -> containment
    SLA    fraction of attacks contained inside the deadline

Containment itself is defined physically in ``ChargingStation.contained``:
surviving attack traffic must fall below a fraction of the attacker's own
peak intensity and stay there for a sustained hold window.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .engine import EpisodeResult


@dataclass
class AttackMetrics:
    """Per-attacked-station outcome of one episode."""

    station: str
    attack_type: str
    detected: bool
    contained: bool
    correct_label: bool
    mttd_s: float | None
    mttr_s: float | None
    total_s: float | None
    met_deadline: bool
    went_offline: bool
    unsafe_interruptions: int
    dropped_requests: float
    energy_lost_kwh: float
    energy_delivered_kwh: float
    attack_exposure_s: float
    overloading: bool
    dropped_by_defense: float
    prevented: bool
    actions: list[str]


def episode_metrics(res: EpisodeResult, deadline_s: float) -> list[AttackMetrics]:
    """Extract one record per station that was actually attacked."""
    dt = res.dt
    out: list[AttackMetrics] = []

    for sid, o in res.outcomes.items():
        if o.attack_start_tick is None:
            continue

        mttd = (
            (o.detected_tick - o.attack_start_tick) * dt
            if o.detected_tick is not None
            else None
        )
        total = (
            (o.contained_tick - o.attack_start_tick) * dt
            if o.contained_tick is not None
            else None
        )
        mttr = (
            (o.contained_tick - o.detected_tick) * dt
            if (o.contained_tick is not None and o.detected_tick is not None)
            else None
        )

        # An attack can be neutralised before it is ever recognised, when a
        # pre-emptive countermeasure installed on a cascade prediction absorbs
        # it on arrival.  That is a success, but it is not a *detection*
        # latency, so these episodes are counted separately and excluded from
        # the MTTD statistics rather than being allowed to inflate them.
        prevented = (
            o.contained_tick is not None
            and (o.detected_tick is None or o.contained_tick <= o.detected_tick)
        )
        if prevented:
            mttd, mttr = None, None

        out.append(
            AttackMetrics(
                station=sid,
                attack_type=o.attack_type,
                detected=o.detected_tick is not None,
                contained=o.contained_tick is not None,
                correct_label=o.correct_label,
                mttd_s=mttd,
                mttr_s=max(0.0, mttr) if mttr is not None else None,
                total_s=total,
                met_deadline=total is not None and total <= deadline_s,
                went_offline=o.went_offline,
                unsafe_interruptions=o.unsafe_interruptions,
                dropped_requests=o.dropped_requests,
                energy_lost_kwh=o.energy_lost_kwh,
                energy_delivered_kwh=o.energy_delivered_kwh,
                attack_exposure_s=o.attack_exposure,
                overloading=o.overloading,
                dropped_by_defense=o.dropped_by_defense,
                prevented=prevented,
                actions=[a for _, a in o.actions],
            )
        )
    return out


def _stats(vals: list[float]) -> dict:
    v = [x for x in vals if x is not None]
    if not v:
        return {"n": 0, "mean": None, "median": None, "p95": None,
                "min": None, "max": None}
    a = np.array(v, dtype=float)
    return {
        "n": len(a),
        "mean": float(a.mean()),
        "median": float(np.median(a)),
        "p95": float(np.percentile(a, 95)),
        "min": float(a.min()),
        "max": float(a.max()),
    }


def aggregate(records: list[AttackMetrics]) -> dict:
    """Summarise many attacked-station records into the paper's headline row."""
    if not records:
        return {"n_attacks": 0}

    n = len(records)
    det = [r for r in records if r.detected]
    con = [r for r in records if r.contained]

    # Segment on whether the attack could actually degrade service.  A scan
    # that never approaches the station's capacity has nothing to contain, so
    # pooling it with a flood hides both results; reported separately, the
    # planner's refusal to disrupt service for a harmless scan reads as the
    # correct decision it is.
    dmg = [r for r in records if r.overloading]
    harmless = [r for r in records if not r.overloading]

    return {
        "n_attacks": n,
        "n_damaging": len(dmg),
        "n_harmless": len(harmless),
        "containment_rate_damaging": (
            sum(r.contained for r in dmg) / len(dmg) if dmg else None
        ),
        "sla_damaging": (
            sum(r.met_deadline for r in dmg) / len(dmg) if dmg else None
        ),
        "total_s_damaging": _stats([r.total_s for r in dmg]),
        "collateral_damaging": _stats([r.dropped_by_defense for r in dmg]),
        "collateral_harmless": _stats([r.dropped_by_defense for r in harmless]),
        "prevented_rate": sum(r.prevented for r in records) / n,
        "detection_rate": len(det) / n,
        "naming_accuracy": sum(r.correct_label for r in records) / n,
        "containment_rate": len(con) / n,
        "sla_compliance": sum(r.met_deadline for r in records) / n,
        "offline_rate": sum(r.went_offline for r in records) / n,
        "unsafe_interruptions": sum(r.unsafe_interruptions for r in records),
        "mttd_s": _stats([r.mttd_s for r in records]),
        "mttr_s": _stats([r.mttr_s for r in records]),
        "total_s": _stats([r.total_s for r in records]),
        "attack_exposure_s": _stats([r.attack_exposure_s for r in records]),
        "dropped_requests": _stats([r.dropped_requests for r in records]),
        "energy_lost_kwh": _stats([r.energy_lost_kwh for r in records]),
        "energy_delivered_kwh": _stats([r.energy_delivered_kwh for r in records]),
        "dropped_by_defense": _stats([r.dropped_by_defense for r in records]),
    }


def by_attack_type(records: list[AttackMetrics]) -> dict[str, dict]:
    groups: dict[str, list[AttackMetrics]] = {}
    for r in records:
        groups.setdefault(r.attack_type, []).append(r)
    return {k: aggregate(v) for k, v in sorted(groups.items())}

