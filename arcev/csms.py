"""Charging Station Management System: the ARC-EV backend.

The CSMS plays the role of the base paper's collector agent.  It never
inspects a station directly; it only sees the telemetry each station's
monitoring agent chooses to publish over the bus.  A station that has been
knocked offline simply stops appearing, and -- exactly as in the paper's
Algorithm 2 -- an unanswered poll is recorded as an opinion of zero, so
silence is itself evidence of a serious incident.

On top of that faithful reimplementation the CSMS runs ARC-EV's anticipatory
layer: it watches for opinions that are collapsing rather than merely low,
and pre-hardens the neighbours of a station that appears to be going down.

All state transitions are appended to a hash-chained audit log.  The base
paper uses a permissioned blockchain for the same purpose -- immutable,
attributable incident history for billing disputes and forensics -- and a
hash chain reproduces the tamper-evidence property that matters here without
requiring a distributed ledger in the simulation.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

from .opinion import CascadePredictor, HostHealthModel, OpinionDynamics


@dataclass
class AuditRecord:
    tick: int
    station: str
    event: str
    detail: dict
    prev_hash: str
    hash: str


class AuditLog:
    """Append-only hash-chained incident log (tamper-evident)."""

    def __init__(self) -> None:
        self.records: list[AuditRecord] = []

    def append(self, tick: int, station: str, event: str, detail: dict) -> AuditRecord:
        prev = self.records[-1].hash if self.records else "0" * 64
        body = json.dumps(
            {"tick": tick, "station": station, "event": event, "detail": detail},
            sort_keys=True,
            default=str,
        )
        h = hashlib.sha256((prev + body).encode("utf-8")).hexdigest()
        rec = AuditRecord(tick, station, event, detail, prev, h)
        self.records.append(rec)
        return rec

    def verify(self) -> bool:
        prev = "0" * 64
        for r in self.records:
            body = json.dumps(
                {
                    "tick": r.tick,
                    "station": r.station,
                    "event": r.event,
                    "detail": r.detail,
                },
                sort_keys=True,
                default=str,
            )
            if r.prev_hash != prev:
                return False
            if r.hash != hashlib.sha256((prev + body).encode("utf-8")).hexdigest():
                return False
            prev = r.hash
        return True


@dataclass
class CSMS:
    """Backend collector, consensus engine and anticipatory controller."""

    stations: dict
    neighbours: dict[str, list[str]]
    zones: dict[str, str]
    dt: float
    host_model: HostHealthModel
    od: OpinionDynamics = field(default_factory=OpinionDynamics)
    predictor: CascadePredictor = field(default_factory=CascadePredictor)
    anticipatory: bool = True

    local_opinion: dict[str, float] = field(default_factory=dict, init=False)
    opinion: dict[str, float] = field(default_factory=dict, init=False)
    zone_opinion: dict[str, float] = field(default_factory=dict, init=False)
    global_opinion: float = field(default=1.0, init=False)
    unreachable: set = field(default_factory=set, init=False)

    audit: AuditLog = field(default_factory=AuditLog, init=False)
    timeline: list[dict] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        for sid in self.stations:
            self.local_opinion[sid] = 1.0
            self.opinion[sid] = 1.0

    # ------------------------------------------------------------------
    def collect(self, tick: int, messages) -> None:
        """Fold delivered telemetry into per-station local opinions."""
        seen = set()
        for m in messages:
            if m.topic != "telemetry":
                continue
            tele = m.payload["telemetry"]
            self.local_opinion[m.sender] = self.host_model.opinion(tele.host_features())
            seen.add(m.sender)

        # Algorithm 2 of the base paper: no reply means opinion zero.
        self.unreachable = set()
        for sid in self.stations:
            if sid not in seen and not self.stations[sid].responsive:
                self.local_opinion[sid] = 0.0
                self.unreachable.add(sid)

    def consense(self, tick: int) -> None:
        self.opinion = self.od.consensus(self.local_opinion, self.neighbours)
        self.zone_opinion = self.od.zone_opinion(self.opinion, self.zones)
        self.global_opinion = self.od.global_opinion(self.zone_opinion)
        self.timeline.append(
            {
                "tick": tick,
                "opinion": dict(self.opinion),
                "zone": dict(self.zone_opinion),
                "global": self.global_opinion,
            }
        )

    def predict_cascade(self, tick: int) -> list[tuple[str, str]]:
        """Neighbours that should be hardened before the incident reaches them."""
        if not self.anticipatory:
            self.predictor.update(self.opinion)
            return []
        at_risk = self.predictor.at_risk(self.opinion, self.neighbours, tick, self.dt)
        for target, source in at_risk:
            self.audit.append(
                tick, target, "anticipatory-harden",
                {"evidence": f"opinion collapse at {source}"},
            )
        return at_risk
