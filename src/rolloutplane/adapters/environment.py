"""Environment-neutral event construction for Verifiers, AgentENV, and games."""

from __future__ import annotations

from typing import Any

from rolloutplane.models import (
    ArtifactRef,
    EventType,
    InferenceAttestation,
    MetricPoint,
    RolloutEvent,
    RolloutLease,
    VerificationBlock,
    now_ns,
)


class EnvironmentRecorder:
    def __init__(self, lease: RolloutLease) -> None:
        self.lease = lease
        self._sequence = 0
        self._last_occurred_at_ns = 0

    def event(
        self,
        event_type: EventType,
        *,
        payload: dict[str, Any] | None = None,
        metrics: tuple[MetricPoint, ...] = (),
        verification: VerificationBlock | None = None,
        inference: InferenceAttestation | None = None,
        artifacts: tuple[ArtifactRef, ...] = (),
    ) -> RolloutEvent:
        occurred_at_ns = max(now_ns(), self._last_occurred_at_ns + 1)
        self._last_occurred_at_ns = occurred_at_ns
        event = RolloutEvent(
            event_type=event_type,
            occurred_at_ns=occurred_at_ns,
            rollout_id=self.lease.rollout_id,
            run_id=self.lease.run_id,
            lease_id=self.lease.lease_id,
            bundle_id=self.lease.bundle_id,
            worker_id=self.lease.worker_id,
            sequence=self._sequence,
            payload=payload or {},
            metrics=metrics,
            verification=verification,
            inference=inference,
            artifacts=artifacts,
        )
        self._sequence += 1
        # Pydantic's frozen models may still contain mutable caller-owned
        # dictionaries. Canonical round-tripping takes an admission-time deep
        # snapshot so later payload/dimension mutation cannot rewrite evidence.
        return RolloutEvent.model_validate_json(event.model_dump_json())

    def inference_completed(
        self,
        attestation: InferenceAttestation,
        *,
        verification: VerificationBlock | None = None,
        payload: dict[str, Any] | None = None,
        metrics: tuple[MetricPoint, ...] = (),
    ) -> RolloutEvent:
        return self.event(
            EventType.INFERENCE_COMPLETED,
            payload=payload,
            metrics=metrics,
            verification=verification,
            inference=attestation,
        )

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
