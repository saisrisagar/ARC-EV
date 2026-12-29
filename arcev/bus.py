"""In-process message bus standing in for the MQTT broker of an EVSE testbed.

The base paper's Urban Lab testbed connects station agents to the CSMS over
MQTT.  ARC-EV reproduces the property of that arrangement that actually
matters for the security argument: the CSMS learns about a station only
through messages the station chooses to send.  When a station is knocked
offline it stops publishing, and the CSMS must infer its health from the
*silence* -- which is exactly the failure mode of the paper's second
experimental case.

Messages are delivered after a configurable delay so that detection and
response latencies include realistic transport time rather than pretending
agent communication is instantaneous.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Message:
    topic: str
    sender: str
    payload: Any
    sent_tick: int
    deliver_tick: int


@dataclass
class MessageBus:
    """Topic-based publish/subscribe queue with delayed delivery."""

    latency_ticks: int = 1
    drop_probability: float = 0.0

    _queue: deque = field(default_factory=deque, init=False, repr=False)
    _delivered: list[Message] = field(default_factory=list, init=False, repr=False)
    sent_count: int = field(default=0, init=False)
    delivered_count: int = field(default=0, init=False)

    def publish(self, topic: str, sender: str, payload: Any, tick: int) -> None:
        self._queue.append(
            Message(
                topic=topic,
                sender=sender,
                payload=payload,
                sent_tick=tick,
                deliver_tick=tick + self.latency_ticks,
            )
        )
        self.sent_count += 1

    def deliver(self, tick: int) -> list[Message]:
        """Pop and return every message whose delivery time has arrived."""
        ready, pending = [], deque()
        for m in self._queue:
            (ready if m.deliver_tick <= tick else pending).append(m)
        self._queue = pending
        self.delivered_count += len(ready)
        return ready

    def clear(self) -> None:
        self._queue.clear()
