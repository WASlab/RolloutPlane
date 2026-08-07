"""Versioned domain contracts shared by embedded and remote clients."""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from enum import StrEnum
from typing import Any, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

SCHEMA_VERSION = "rolloutplane/v1"


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex}"


def now_ns() -> int:
    return time.time_ns()


class FrozenModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class RuntimeComponent(FrozenModel):
    """A pinned runtime component or model artifact."""

    name: str
    version: str
    digest: str | None = None
    uri: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ArtifactRef(FrozenModel):
    uri: str
    digest: str
    media_type: str = "application/octet-stream"
    size_bytes: int | None = Field(default=None, ge=0)


class InferenceBundle(FrozenModel):
    """Immutable description of everything that can affect sampled tokens."""

    schema_version: str = SCHEMA_VERSION
    bundle_id: str | None = None
    target: RuntimeComponent
    tokenizer: RuntimeComponent
    engine: RuntimeComponent
    sampling: dict[str, Any] = Field(default_factory=dict)
    speculator: RuntimeComponent | None = None
    environment_contract: str | None = None
    reward_contract: str | None = None
    labels: dict[str, str] = Field(default_factory=dict)
    created_at_ns: int = Field(default_factory=now_ns)

    @model_validator(mode="after")
    def content_address(self) -> Self:
        body = self.model_dump(mode="json", exclude={"bundle_id", "created_at_ns"})
        digest = hashlib.sha256(
            json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        expected = f"bundle_{digest[:24]}"
        if self.bundle_id is not None and self.bundle_id != expected:
            raise ValueError(
                f"bundle_id does not match content: expected {expected}, got {self.bundle_id}"
            )
        object.__setattr__(self, "bundle_id", expected)
        return self


class LeaseStatus(StrEnum):
    ACTIVE = "active"
    RELEASED = "released"
    EXPIRED = "expired"


class RolloutLease(FrozenModel):
    schema_version: str = SCHEMA_VERSION
    lease_id: str = Field(default_factory=lambda: new_id("lease"))
    rollout_id: str
    bundle_id: str
    worker_id: str
    acquired_at_ns: int = Field(default_factory=now_ns)
    expires_at_ns: int
    status: LeaseStatus = LeaseStatus.ACTIVE
    labels: dict[str, str] = Field(default_factory=dict)


class EventType(StrEnum):
    POLICY_PUBLISHED = "policy.published"
    BUNDLE_CREATED = "bundle.created"
    BUNDLE_PROMOTED = "bundle.promoted"
    ROLLOUT_STARTED = "rollout.started"
    TURN_COMPLETED = "rollout.turn.completed"
    INFERENCE_COMPLETED = "rollout.inference.completed"
    ENVIRONMENT_COMPLETED = "rollout.environment.completed"
    REWARD_RECORDED = "rollout.reward.recorded"
    TERMINATION_RECORDED = "rollout.termination.recorded"
    ROLLOUT_COMPLETED = "rollout.completed"
    ROLLOUT_FAILED = "rollout.failed"
    DRIFT_DETECTED = "speculation.drift.detected"
    CANDIDATE_READY = "speculation.candidate.ready"
    CUSTOM = "custom"


class MetricPoint(FrozenModel):
    name: str
    value: float
    unit: str = "1"
    step: int | None = Field(default=None, ge=0)
    dimensions: dict[str, str] = Field(default_factory=dict)


class MetricRecord(FrozenModel):
    occurred_at_ns: int
    rollout_id: str | None = None
    bundle_id: str | None = None
    metric: MetricPoint


class VerificationBlock(FrozenModel):
    """Compact speculative-decoding evidence for one verified draft block."""

    start_token_index: int = Field(ge=0)
    proposed_token_ids: tuple[int, ...]
    accepted: tuple[bool, ...]
    target_logprobs: tuple[float, ...] = ()
    draft_logprobs: tuple[float, ...] = ()
    draft_latency_ns: int = Field(default=0, ge=0)
    verification_latency_ns: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def aligned(self) -> Self:
        size = len(self.proposed_token_ids)
        if len(self.accepted) != size:
            raise ValueError("accepted mask must align with proposed_token_ids")
        for values, name in (
            (self.target_logprobs, "target_logprobs"),
            (self.draft_logprobs, "draft_logprobs"),
        ):
            if values and len(values) != size:
                raise ValueError(f"{name} must be empty or align with proposed_token_ids")
        return self

    @property
    def acceptance_rate(self) -> float:
        return sum(self.accepted) / len(self.accepted) if self.accepted else 0.0


class RolloutEvent(FrozenModel):
    schema_version: str = SCHEMA_VERSION
    event_id: str = Field(default_factory=lambda: new_id("event"))
    event_type: EventType
    occurred_at_ns: int = Field(default_factory=now_ns)
    rollout_id: str | None = None
    lease_id: str | None = None
    bundle_id: str | None = None
    worker_id: str | None = None
    sequence: int | None = Field(default=None, ge=0)
    payload: dict[str, Any] = Field(default_factory=dict)
    metrics: tuple[MetricPoint, ...] = ()
    verification: VerificationBlock | None = None
    artifacts: tuple[ArtifactRef, ...] = ()
    trace_id: str | None = None
