"""Async gRPC client with the same domain models as embedded mode."""

from __future__ import annotations

import json
from collections.abc import Iterable
from typing import Any, TypeVar

import grpc
from pydantic import BaseModel

from rolloutplane.contracts.proto import rolloutplane_pb2 as pb
from rolloutplane.contracts.proto import rolloutplane_pb2_grpc as rpc
from rolloutplane.models import (
    SCHEMA_VERSION,
    BundlePromotionPage,
    Checkpoint,
    CheckpointPage,
    EventPage,
    EventType,
    InferenceBundle,
    LeasePage,
    MetricPage,
    MetricRecord,
    RolloutEvent,
    RolloutLease,
    RunPage,
    RunStatus,
    SpeculatorCandidate,
    SpeculatorCandidatePage,
    SpeculatorCandidateStatus,
    SpeculatorEvaluation,
    SpeculatorEvaluationPage,
    SpeculatorPromotion,
    StoreStats,
    TrainingRun,
)


def _request(body: dict[str, Any]) -> pb.JsonEnvelope:
    return pb.JsonEnvelope(
        schema_version=SCHEMA_VERSION,
        json=json.dumps(body, separators=(",", ":")).encode(),
    )


ModelT = TypeVar("ModelT", bound=BaseModel)


def _response(response: pb.JsonEnvelope, model: type[ModelT]) -> ModelT:
    if response.schema_version != SCHEMA_VERSION:
        raise ValueError(f"unsupported response schema version: {response.schema_version}")
    return model.model_validate_json(response.json)


def _validate_batch(response: pb.JsonBatch) -> pb.JsonBatch:
    if response.schema_version != SCHEMA_VERSION:
        raise ValueError(f"unsupported response schema version: {response.schema_version}")
    return response


class RemoteRolloutPlane:
    def __init__(
        self,
        target: str,
        *,
        root_certificates: bytes | None = None,
        client_private_key: bytes | None = None,
        client_certificate_chain: bytes | None = None,
        secure: bool | None = None,
        server_name_override: str | None = None,
        maximum_message_mib: int = 4,
        rpc_timeout_seconds: float = 30,
        health_timeout_seconds: float = 5,
    ) -> None:
        if (
            rpc_timeout_seconds <= 0
            or health_timeout_seconds <= 0
            or maximum_message_mib <= 0
        ):
            raise ValueError("RPC deadlines must be positive")
        self.rpc_timeout_seconds = rpc_timeout_seconds
        self.health_timeout_seconds = health_timeout_seconds
        options: tuple[tuple[str, int | str], ...] = (
            ("grpc.max_receive_message_length", maximum_message_mib * 1024 * 1024),
            ("grpc.max_send_message_length", maximum_message_mib * 1024 * 1024),
            ("grpc.keepalive_time_ms", 30_000),
            ("grpc.keepalive_timeout_ms", 10_000),
        )
        tls_values = (root_certificates, client_private_key, client_certificate_chain)
        use_tls = any(value is not None for value in tls_values) if secure is None else secure
        if server_name_override is not None:
            if not use_tls:
                raise ValueError("server_name_override requires a secure channel")
            options += (
                ("grpc.ssl_target_name_override", server_name_override),
                ("grpc.default_authority", server_name_override),
            )
        if use_tls:
            if (client_private_key is None) != (client_certificate_chain is None):
                raise ValueError(
                    "client_private_key and client_certificate_chain must be provided together"
                )
            credentials = grpc.ssl_channel_credentials(
                root_certificates=root_certificates,
                private_key=client_private_key,
                certificate_chain=client_certificate_chain,
            )
            self.channel = grpc.aio.secure_channel(target, credentials, options=options)
        else:
            if any(value is not None for value in tls_values):
                raise ValueError("TLS credentials were provided with secure=false")
            self.channel = grpc.aio.insecure_channel(target, options=options)
        self.stub = rpc.RolloutPlaneStub(self.channel)  # type: ignore[no-untyped-call]

    async def _invoke(
        self,
        method: Any,
        request: Any,
        *,
        timeout_seconds: float | None = None,
    ) -> Any:
        return await method(
            request,
            timeout=timeout_seconds or self.rpc_timeout_seconds,
        )

    async def close(self) -> None:
        await self.channel.close()

    async def __aenter__(self) -> RemoteRolloutPlane:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()

    async def health(self) -> tuple[str, str]:
        response = await self._invoke(
            self.stub.Health,
            pb.HealthRequest(),
            timeout_seconds=self.health_timeout_seconds,
        )
        return response.status, response.version

    async def stats(self) -> StoreStats:
        response = await self._invoke(self.stub.GetStats, pb.HealthRequest())
        return _response(response, StoreStats)

    async def register_run(self, run: TrainingRun) -> TrainingRun:
        response = await self._invoke(self.stub.RegisterRun,
            pb.JsonEnvelope(
                schema_version=SCHEMA_VERSION,
                json=run.model_dump_json().encode(),
            )
        )
        return _response(response, TrainingRun)

    async def get_run(self, run_id: str) -> TrainingRun:
        response = await self._invoke(self.stub.GetRun, pb.Identifier(value=run_id))
        return _response(response, TrainingRun)

    async def update_run_status(self, run_id: str, status: RunStatus) -> TrainingRun:
        response = await self._invoke(
            self.stub.UpdateRunStatus, _request({"run_id": run_id, "status": status})
        )
        return _response(response, TrainingRun)

    async def list_runs(
        self,
        *,
        status: RunStatus | None = None,
        limit: int = 100,
        cursor: str | None = None,
    ) -> RunPage:
        response = await self._invoke(self.stub.ListRuns,
            _request({"status": status, "limit": limit, "cursor": cursor})
        )
        return _response(response, RunPage)

    async def register_bundle(self, bundle: InferenceBundle) -> InferenceBundle:
        response = await self._invoke(self.stub.RegisterBundle,
            pb.JsonEnvelope(
                schema_version=SCHEMA_VERSION,
                json=bundle.model_dump_json().encode(),
            )
        )
        return _response(response, InferenceBundle)

    async def get_bundle(self, bundle_id_or_alias: str) -> InferenceBundle:
        response = await self._invoke(
            self.stub.GetBundle, pb.Identifier(value=bundle_id_or_alias)
        )
        return _response(response, InferenceBundle)

    async def promote_bundle(
        self,
        alias: str,
        bundle_id: str,
        *,
        expected_current_bundle_id: str | None = None,
    ) -> InferenceBundle:
        response = await self._invoke(
            self.stub.PromoteBundle,
            _request(
                {
                    "alias": alias,
                    "bundle_id": bundle_id,
                    "expected_current_bundle_id": expected_current_bundle_id,
                }
            ),
        )
        return _response(response, InferenceBundle)

    async def register_checkpoint(self, checkpoint: Checkpoint) -> Checkpoint:
        response = await self._invoke(self.stub.RegisterCheckpoint,
            pb.JsonEnvelope(
                schema_version=SCHEMA_VERSION,
                json=checkpoint.model_dump_json().encode(),
            )
        )
        return _response(response, Checkpoint)

    async def get_checkpoint(self, checkpoint_id: str) -> Checkpoint:
        response = await self._invoke(
            self.stub.GetCheckpoint, pb.Identifier(value=checkpoint_id)
        )
        return _response(response, Checkpoint)

    async def list_checkpoints(
        self, run_id: str, *, limit: int = 100, cursor: str | None = None
    ) -> CheckpointPage:
        response = await self._invoke(self.stub.ListCheckpoints,
            _request({"run_id": run_id, "limit": limit, "cursor": cursor})
        )
        return _response(response, CheckpointPage)

    async def acquire_lease(
        self,
        *,
        rollout_id: str,
        bundle_id_or_alias: str,
        worker_id: str,
        ttl_seconds: float = 3600,
        run_id: str | None = None,
        task_id: str | None = None,
        checkpoint_id: str | None = None,
        parent_rollout_id: str | None = None,
        attempt: int = 0,
        decision_chunk: int = 0,
        labels: dict[str, str] | None = None,
    ) -> RolloutLease:
        response = await self._invoke(self.stub.AcquireLease,
            _request(
                {
                    "rollout_id": rollout_id,
                    "bundle_id_or_alias": bundle_id_or_alias,
                    "worker_id": worker_id,
                    "ttl_seconds": ttl_seconds,
                    "run_id": run_id,
                    "task_id": task_id,
                    "checkpoint_id": checkpoint_id,
                    "parent_rollout_id": parent_rollout_id,
                    "attempt": attempt,
                    "decision_chunk": decision_chunk,
                    "labels": labels or {},
                }
            )
        )
        return _response(response, RolloutLease)

    async def get_lease(self, lease_id: str) -> RolloutLease:
        response = await self._invoke(self.stub.GetLease, pb.Identifier(value=lease_id))
        return _response(response, RolloutLease)

    async def list_leases(
        self,
        *,
        run_id: str | None = None,
        rollout_id: str | None = None,
        worker_id: str | None = None,
        limit: int = 1_000,
        cursor: str | None = None,
    ) -> LeasePage:
        response = await self._invoke(
            self.stub.ListLeases,
            _request(
                {
                    "run_id": run_id,
                    "rollout_id": rollout_id,
                    "worker_id": worker_id,
                    "limit": limit,
                    "cursor": cursor,
                }
            ),
        )
        return _response(response, LeasePage)

    async def renew_lease(self, lease_id: str, *, ttl_seconds: float = 3600) -> RolloutLease:
        response = await self._invoke(self.stub.RenewLease,
            _request({"lease_id": lease_id, "ttl_seconds": ttl_seconds})
        )
        return _response(response, RolloutLease)

    async def release_lease(self, lease_id: str) -> RolloutLease:
        response = await self._invoke(
            self.stub.ReleaseLease, pb.Identifier(value=lease_id)
        )
        return _response(response, RolloutLease)

    async def append_many(self, events: Iterable[RolloutEvent]) -> int:
        response = await self._invoke(self.stub.AppendEvents,
            pb.JsonBatch(
                schema_version=SCHEMA_VERSION,
                json=[event.model_dump_json().encode() for event in events],
            )
        )
        return int(response.value)

    async def list_events(
        self,
        *,
        rollout_id: str | None = None,
        event_type: EventType | None = None,
        limit: int = 1000,
    ) -> list[RolloutEvent]:
        response = await self._invoke(self.stub.ListEvents,
            _request(
                {
                    "rollout_id": rollout_id,
                    "event_type": event_type,
                    "limit": limit,
                }
            )
        )
        response = _validate_batch(response)
        return [RolloutEvent.model_validate_json(item) for item in response.json]

    async def list_events_page(
        self,
        *,
        run_id: str | None = None,
        rollout_id: str | None = None,
        event_type: EventType | None = None,
        bundle_id: str | None = None,
        worker_id: str | None = None,
        from_ns: int | None = None,
        to_ns: int | None = None,
        limit: int = 1_000,
        cursor: str | None = None,
    ) -> EventPage:
        response = await self._invoke(self.stub.ListEventsPage,
            _request(
                {
                    "run_id": run_id,
                    "rollout_id": rollout_id,
                    "event_type": event_type,
                    "bundle_id": bundle_id,
                    "worker_id": worker_id,
                    "from_ns": from_ns,
                    "to_ns": to_ns,
                    "limit": limit,
                    "cursor": cursor,
                }
            )
        )
        return _response(response, EventPage)

    async def query_metrics(
        self,
        *,
        name: str | None = None,
        rollout_id: str | None = None,
        bundle_id: str | None = None,
        worker_id: str | None = None,
        limit: int = 10_000,
    ) -> list[MetricRecord]:
        response = await self._invoke(self.stub.QueryMetrics,
            _request(
                {
                    "name": name,
                    "rollout_id": rollout_id,
                    "bundle_id": bundle_id,
                    "worker_id": worker_id,
                    "limit": limit,
                }
            )
        )
        response = _validate_batch(response)
        return [MetricRecord.model_validate_json(item) for item in response.json]

    async def query_metrics_page(
        self,
        *,
        run_id: str | None = None,
        name: str | None = None,
        rollout_id: str | None = None,
        bundle_id: str | None = None,
        worker_id: str | None = None,
        from_ns: int | None = None,
        to_ns: int | None = None,
        limit: int = 10_000,
        cursor: str | None = None,
    ) -> MetricPage:
        response = await self._invoke(self.stub.QueryMetricsPage,
            _request(
                {
                    "run_id": run_id,
                    "name": name,
                    "rollout_id": rollout_id,
                    "bundle_id": bundle_id,
                    "worker_id": worker_id,
                    "from_ns": from_ns,
                    "to_ns": to_ns,
                    "limit": limit,
                    "cursor": cursor,
                }
            )
        )
        return _response(response, MetricPage)

    async def register_speculator_candidate(
        self, candidate: SpeculatorCandidate
    ) -> SpeculatorCandidate:
        response = await self._invoke(self.stub.RegisterSpeculatorCandidate,
            pb.JsonEnvelope(
                schema_version=SCHEMA_VERSION,
                json=candidate.model_dump_json().encode(),
            )
        )
        return _response(response, SpeculatorCandidate)

    async def get_speculator_candidate(self, candidate_id: str) -> SpeculatorCandidate:
        response = await self._invoke(
            self.stub.GetSpeculatorCandidate, pb.Identifier(value=candidate_id)
        )
        return _response(response, SpeculatorCandidate)

    async def update_speculator_candidate_status(
        self, candidate_id: str, status: SpeculatorCandidateStatus
    ) -> SpeculatorCandidate:
        response = await self._invoke(self.stub.UpdateSpeculatorCandidateStatus,
            _request({"candidate_id": candidate_id, "status": status})
        )
        return _response(response, SpeculatorCandidate)

    async def list_speculator_candidates(
        self,
        run_id: str,
        *,
        status: SpeculatorCandidateStatus | None = None,
        limit: int = 100,
        cursor: str | None = None,
    ) -> SpeculatorCandidatePage:
        response = await self._invoke(self.stub.ListSpeculatorCandidates,
            _request({"run_id": run_id, "status": status, "limit": limit, "cursor": cursor})
        )
        return _response(response, SpeculatorCandidatePage)

    async def record_speculator_evaluation(
        self, evaluation: SpeculatorEvaluation
    ) -> SpeculatorEvaluation:
        response = await self._invoke(self.stub.RecordSpeculatorEvaluation,
            pb.JsonEnvelope(
                schema_version=SCHEMA_VERSION,
                json=evaluation.model_dump_json().encode(),
            )
        )
        return _response(response, SpeculatorEvaluation)

    async def list_speculator_evaluations(
        self, candidate_id: str, *, limit: int = 100, cursor: str | None = None
    ) -> SpeculatorEvaluationPage:
        response = await self._invoke(self.stub.ListSpeculatorEvaluations,
            _request({"candidate_id": candidate_id, "limit": limit, "cursor": cursor})
        )
        return _response(response, SpeculatorEvaluationPage)

    async def promote_speculator_candidate(
        self, candidate_id: str, *, alias: str
    ) -> SpeculatorPromotion:
        response = await self._invoke(self.stub.PromoteSpeculatorCandidate,
            _request({"candidate_id": candidate_id, "alias": alias})
        )
        return _response(response, SpeculatorPromotion)

    async def list_bundle_promotions(
        self,
        *,
        alias: str | None = None,
        bundle_id: str | None = None,
        limit: int = 1_000,
        cursor: str | None = None,
    ) -> BundlePromotionPage:
        response = await self._invoke(
            self.stub.ListBundlePromotions,
            _request(
                {
                    "alias": alias,
                    "bundle_id": bundle_id,
                    "limit": limit,
                    "cursor": cursor,
                }
            ),
        )
        return _response(response, BundlePromotionPage)
