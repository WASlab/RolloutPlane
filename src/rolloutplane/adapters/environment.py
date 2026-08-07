"""Environment-neutral event construction for Verifiers, AgentENV, and games."""

from __future__ import annotations

from typing import Any

from rolloutplane.models import EventType, MetricPoint, RolloutEvent, RolloutLease, now_ns


class EnvironmentRecorder:
    def __init__(self, lease: RolloutLease) -> None:
        self.lease = lease
        self._sequence = 0

    def event(
        self,
        event_type: EventType,
        *,
        payload: dict[str, Any] | None = None,
        metrics: tuple[MetricPoint, ...] = (),
    ) -> RolloutEvent:
        event = RolloutEvent(
            event_type=event_type,
            occurred_at_ns=now_ns(),
            rollout_id=self.lease.rollout_id,
            lease_id=self.lease.lease_id,
            bundle_id=self.lease.bundle_id,
            worker_id=self.lease.worker_id,
            sequence=self._sequence,
            payload=payload or {},
            metrics=metrics,
        )
        self._sequence += 1
        return event

    def termination(
        self,
        *,
        reason: str,
        terminal: bool,
        truncated: bool,
        actor_state: dict[str, Any] | None = None,
    ) -> RolloutEvent:
        return self.event(
            EventType.TERMINATION_RECORDED,
            payload={
                "reason": reason,
                "terminal": terminal,
                "truncated": truncated,
                "actor_state": actor_state or {},
            },
        )

