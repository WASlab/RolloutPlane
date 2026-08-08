"""Versioned domain contracts shared by embedded and remote clients."""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from enum import StrEnum
from numbers import Real
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

SchemaVersion = Literal["rolloutplane/v1"]
SCHEMA_VERSION: SchemaVersion = "rolloutplane/v1"


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex}"


def now_ns() -> int:
    return time.time_ns()


class FrozenModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


class RuntimeComponent(FrozenModel):
    """A pinned runtime component or model artifact."""

    name: str
    version: str
    digest: str | None = None
    uri: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ArtifactRef(FrozenModel):
    uri: str = Field(min_length=1)
    digest: str = Field(min_length=1)
    media_type: str = "application/octet-stream"
    size_bytes: int | None = Field(default=None, ge=0)


class RunStatus(StrEnum):
    PLANNED = "planned"
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class TrainingRun(FrozenModel):
    """One reproducible optimization or evaluation run."""

    schema_version: SchemaVersion = SCHEMA_VERSION
    run_id: str = Field(default_factory=lambda: new_id("run"))
    name: str
    algorithm: str
    model: str
    environment: str
    status: RunStatus = RunStatus.PLANNED
    configuration: ArtifactRef | None = None
    parent_run_id: str | None = None
    created_at_ns: int = Field(default_factory=now_ns)
    started_at_ns: int | None = None
    ended_at_ns: int | None = None
    labels: dict[str, str] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def valid_lifecycle(self) -> Self:
        if self.started_at_ns is not None and self.started_at_ns < self.created_at_ns:
            raise ValueError("run cannot start before it is created")
        if self.ended_at_ns is not None and self.ended_at_ns < self.created_at_ns:
            raise ValueError("run cannot end before it is created")
        if (
            self.started_at_ns is not None
            and self.ended_at_ns is not None
            and self.ended_at_ns < self.started_at_ns
        ):
            raise ValueError("run cannot end before it starts")
        if self.status == RunStatus.PLANNED:
            if self.started_at_ns is not None or self.ended_at_ns is not None:
                raise ValueError("planned run cannot have lifecycle timestamps")
        elif self.status in {RunStatus.RUNNING, RunStatus.PAUSED}:
            if self.started_at_ns is None or self.ended_at_ns is not None:
                raise ValueError("active run requires a start time and no end time")
        elif self.status in {RunStatus.COMPLETED, RunStatus.FAILED}:
            if self.started_at_ns is None or self.ended_at_ns is None:
                raise ValueError("finished run requires start and end times")
        elif self.status == RunStatus.CANCELLED and self.ended_at_ns is None:
            raise ValueError("cancelled run requires an end time")
        return self


class Checkpoint(FrozenModel):
    """Content-addressed training checkpoint and its lineage."""

    schema_version: SchemaVersion = SCHEMA_VERSION
    checkpoint_id: str | None = None
    run_id: str
    step: int = Field(ge=0)
    artifact: ArtifactRef
    parent_checkpoint_id: str | None = None
    bundle_id: str | None = None
    created_at_ns: int = Field(default_factory=now_ns)
    metrics: dict[str, float] = Field(default_factory=dict)
    labels: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def content_address(self) -> Self:
        body = self.model_dump(mode="json", exclude={"checkpoint_id", "created_at_ns"})
        digest = hashlib.sha256(
            json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        expected = f"checkpoint_{digest[:24]}"
        if self.checkpoint_id is not None and self.checkpoint_id != expected:
            raise ValueError(
                "checkpoint_id does not match content: "
                f"expected {expected}, got {self.checkpoint_id}"
            )
        object.__setattr__(self, "checkpoint_id", expected)
        return self


class InferenceBundle(FrozenModel):
    """Immutable description of everything that can affect sampled tokens."""

    schema_version: SchemaVersion = SCHEMA_VERSION
    bundle_id: str | None = None
    target: RuntimeComponent
    tokenizer: RuntimeComponent
    engine: RuntimeComponent
    sampling: dict[str, Any] = Field(default_factory=dict)
    # Optional only so schema-v1 rows written before 0.2 remain readable. New
    # registrations and every production launch require an explicit value.
    policy_step: int | None = Field(default=None, ge=0)
    speculator: RuntimeComponent | None = None
    environment_contract: str | None = None
    reward_contract: str | None = None
    labels: dict[str, str] = Field(default_factory=dict)
    created_at_ns: int = Field(default_factory=now_ns)

    @model_validator(mode="after")
    def content_address(self) -> Self:
        body = self.model_dump(mode="json", exclude={"bundle_id", "created_at_ns"})
        # Pre-0.2 schema-v1 rows did not contain policy_step. Preserve their
        # original content address while refusing to launch/register them.
        if self.policy_step is None:
            body.pop("policy_step", None)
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

    def validate_sampling_contract(self) -> None:
        """Require an explicit, finite request policy for reproducible rollouts.

        The registry calls this for newly published bundles. Older persisted v1
        rows remain readable, but cannot be launched through the production
        adapters until they are republished with an explicit sampling policy.
        """

        if self.policy_step is None:
            raise ValueError("inference bundle requires an explicit policy_step")
        required = {"temperature", "top_p", "logprobs", "max_completion_tokens"}
        missing = required.difference(self.sampling)
        if missing:
            raise ValueError(
                "bundle sampling must explicitly define: " + ", ".join(sorted(missing))
            )
        temperature = self.sampling["temperature"]
        if (
            isinstance(temperature, bool)
            or not isinstance(temperature, Real)
            or not 0 <= float(temperature) <= 2
        ):
            raise ValueError("sampling temperature must be a number between 0 and 2")
        top_p = self.sampling["top_p"]
        if (
            isinstance(top_p, bool)
            or not isinstance(top_p, Real)
            or not 0 < float(top_p) <= 1
        ):
            raise ValueError("sampling top_p must be a number in (0, 1]")
        if self.sampling["logprobs"] is not True:
            raise ValueError("RL inference bundles require logprobs=true")
        maximum = self.sampling["max_completion_tokens"]
        if isinstance(maximum, bool) or not isinstance(maximum, int) or maximum <= 0:
            raise ValueError("sampling max_completion_tokens must be a positive integer")
        if "max_tokens" in self.sampling:
            raise ValueError("use max_completion_tokens instead of the deprecated max_tokens")
        try:
            json.dumps(
                self.sampling,
                allow_nan=False,
                sort_keys=True,
                separators=(",", ":"),
            )
        except (TypeError, ValueError) as error:
            raise ValueError("bundle sampling must contain finite JSON data") from error


class LeaseStatus(StrEnum):
    ACTIVE = "active"
    RELEASED = "released"
    EXPIRED = "expired"


class RolloutLease(FrozenModel):
    schema_version: SchemaVersion = SCHEMA_VERSION
    lease_id: str = Field(default_factory=lambda: new_id("lease"))
    rollout_id: str
    bundle_id: str
    worker_id: str
    acquired_at_ns: int = Field(default_factory=now_ns)
    expires_at_ns: int
    status: LeaseStatus = LeaseStatus.ACTIVE
    run_id: str | None = None
    task_id: str | None = None
    checkpoint_id: str | None = None
    parent_rollout_id: str | None = None
    attempt: int = Field(default=0, ge=0)
    decision_chunk: int = Field(default=0, ge=0)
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
    event_id: str | None = None
    ordinal: int | None = Field(default=None, ge=0)
    run_id: str | None = None
    rollout_id: str | None = None
    bundle_id: str | None = None
    worker_id: str | None = None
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


class InferenceAttestation(FrozenModel):
    """Runtime identity observed for one inference request."""

    target_digest: str
    tokenizer_digest: str
    engine_digest: str
    speculator_digest: str | None = None
    sampling: dict[str, Any] = Field(default_factory=dict)
    request_seed: int | None = None
    # Kept optional at the schema layer for old persisted events. Every new
    # inference completion is rejected by adapters/store unless it is present.
    policy_step: int | None = Field(default=None, ge=0)


class RolloutEvent(FrozenModel):
    schema_version: SchemaVersion = SCHEMA_VERSION
    event_id: str = Field(default_factory=lambda: new_id("event"))
    event_type: EventType
    occurred_at_ns: int = Field(default_factory=now_ns)
    rollout_id: str | None = None
    run_id: str | None = None
    lease_id: str | None = None
    bundle_id: str | None = None
    worker_id: str | None = None
    sequence: int | None = Field(default=None, ge=0)
    payload: dict[str, Any] = Field(default_factory=dict)
    metrics: tuple[MetricPoint, ...] = ()
    verification: VerificationBlock | None = None
    inference: InferenceAttestation | None = None
    artifacts: tuple[ArtifactRef, ...] = ()
    trace_id: str | None = None

    @model_validator(mode="after")
    def inference_event_is_attested(self) -> Self:
        if self.event_type == EventType.INFERENCE_COMPLETED and self.inference is None:
            raise ValueError("inference completion requires runtime attestation")
        return self


class EventPage(FrozenModel):
    items: tuple[RolloutEvent, ...]
    next_cursor: str | None = None


class MetricPage(FrozenModel):
    items: tuple[MetricRecord, ...]
    next_cursor: str | None = None


class RunPage(FrozenModel):
    items: tuple[TrainingRun, ...]
    next_cursor: str | None = None


class CheckpointPage(FrozenModel):
    items: tuple[Checkpoint, ...]
    next_cursor: str | None = None


class LeasePage(FrozenModel):
    items: tuple[RolloutLease, ...]
    next_cursor: str | None = None


class BundlePromotion(FrozenModel):
    promotion_id: int = Field(ge=1)
    alias: str
    bundle_id: str
    candidate_id: str | None = None
    promoted_at_ns: int


class BundlePromotionPage(FrozenModel):
    items: tuple[BundlePromotion, ...]
    next_cursor: str | None = None


class SpeculatorCandidateStatus(StrEnum):
    PROPOSED = "proposed"
    TRAINING = "training"
    EVALUATING = "evaluating"
    READY = "ready"
    PROMOTED = "promoted"
    REJECTED = "rejected"
    STALE = "stale"


class SpeculatorCandidate(FrozenModel):
    candidate_id: str = Field(default_factory=lambda: new_id("speculator"))
    run_id: str
    target_bundle_id: str
    # Alias value observed when training/evaluation began. Promotion is a CAS
    # against this exact value, independently of the target-only bundle.
    expected_alias_bundle_id: str | None = None
    speculator: RuntimeComponent
    trained_from_step: int = Field(ge=0)
    status: SpeculatorCandidateStatus = SpeculatorCandidateStatus.PROPOSED
    parent_candidate_id: str | None = None
    created_at_ns: int = Field(default_factory=now_ns)
    updated_at_ns: int = Field(default_factory=now_ns)
    metadata: dict[str, Any] = Field(default_factory=dict)


class SpeculatorEvaluation(FrozenModel):
    evaluation_id: str = Field(default_factory=lambda: new_id("evaluation"))
    candidate_id: str
    greedy_match_rate: float = Field(ge=0, le=1)
    mean_target_logprob_error: float = Field(ge=0)
    structured_output_validity_delta: float
    target_tokens_per_second_ratio: float = Field(gt=0)
    sample_count: int = Field(ge=1)
    sampling_regime_count: int = Field(default=1, ge=1)
    structured_output_sample_count: int = Field(default=0, ge=0)
    evaluation_protocol: str = Field(min_length=1)
    dataset_digest: str = Field(min_length=1)
    evaluation_seed: int = Field(ge=0)
    evaluator: RuntimeComponent
    evidence_artifact: ArtifactRef
    passed: bool | None = None
    failures: tuple[str, ...] = ()
    evaluated_at_ns: int = Field(default_factory=now_ns)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def evidence_is_content_addressed(self) -> Self:
        if not self.evaluator.digest:
            raise ValueError("speculator evaluator must be pinned by content digest")
        return self


class SpeculatorPromotion(FrozenModel):
    candidate: SpeculatorCandidate
    bundle: InferenceBundle
    alias: str
    promoted_at_ns: int = Field(default_factory=now_ns)


class SpeculatorCandidatePage(FrozenModel):
    items: tuple[SpeculatorCandidate, ...]
    next_cursor: str | None = None


class SpeculatorEvaluationPage(FrozenModel):
    items: tuple[SpeculatorEvaluation, ...]
    next_cursor: str | None = None


class StoreStats(FrozenModel):
    schema_version: int
    runs: int
    running_runs: int
    bundles: int
    active_leases: int
    events: int
    metrics: int
    checkpoints: int
    speculator_candidates: int
    bundle_promotions: int
    database_bytes: int | None = None


class ArchiveEntry(FrozenModel):
    name: str
    digest: str
    size_bytes: int = Field(ge=0)
    records: int = Field(ge=0)


class RunArchiveManifest(FrozenModel):
    format: Literal["rolloutplane-run-archive/v1"] = "rolloutplane-run-archive/v1"
    run_id: str
    producer_version: str
    database_schema_version: int = Field(ge=1)
    exported_at_ns: int
    cutoff_ns: int
    files: tuple[ArchiveEntry, ...]
    artifact_payloads_included: bool = False
