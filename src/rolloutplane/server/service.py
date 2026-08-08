"""Async gRPC service; storage work runs off the event loop."""

from __future__ import annotations

import asyncio
import functools
import json
from collections.abc import Awaitable, Callable, Mapping
from enum import IntEnum
from typing import Any, TypeVar, cast

import grpc

from rolloutplane import __version__
from rolloutplane.contracts.proto import rolloutplane_pb2 as pb
from rolloutplane.contracts.proto import rolloutplane_pb2_grpc as rpc
from rolloutplane.exceptions import ConflictError, InvalidLeaseError, NotFoundError
from rolloutplane.models import (
    SCHEMA_VERSION,
    Checkpoint,
    EventType,
    InferenceBundle,
    RolloutEvent,
    RunStatus,
    SpeculatorCandidate,
    SpeculatorCandidateStatus,
    SpeculatorEvaluation,
    TrainingRun,
)
from rolloutplane.registry import SQLiteStore

MethodT = TypeVar("MethodT", bound=Callable[..., Awaitable[Any]])


class ClientRole(IntEnum):
    READER = 1
    WORKER = 2
    ADMIN = 3


class AuthorizationPolicy:
    """Map mTLS certificate identities to coarse RPC capabilities."""

    def __init__(self, identities: Mapping[str, ClientRole]) -> None:
        if not identities:
            raise ValueError("authorization policy requires at least one client identity")
        self.identities = dict(identities)

    @staticmethod
    def _identities(context: grpc.aio.ServicerContext[Any, Any]) -> set[str]:
        auth_context = context.auth_context()
        values: set[str] = set()
        for key in ("x509_common_name", "x509_subject_alternative_name"):
            for value in auth_context.get(key, ()):
                if isinstance(value, bytes):
                    values.add(value.decode("utf-8", errors="strict"))
                else:
                    values.add(str(value))
        return values

    def role(self, context: grpc.aio.ServicerContext[Any, Any]) -> ClientRole | None:
        roles = [
            self.identities[value]
            for value in self._identities(context)
            if value in self.identities
        ]
        return max(roles, default=None)


def requires(
    role: ClientRole,
) -> Callable[[MethodT], MethodT]:
    def decorate(method: MethodT) -> MethodT:
        @functools.wraps(method)
        async def guarded(
            self: RolloutPlaneService, *args: Any, **kwargs: Any
        ) -> Any:
            context = kwargs.get("context")
            if context is None and len(args) >= 2:
                context = args[1]
            if context is None:
                raise RuntimeError("gRPC context is missing")
            await self._authorize(
                cast(grpc.aio.ServicerContext[Any, Any], context), role
            )
            return await method(self, *args, **kwargs)

        return cast(MethodT, guarded)

    return decorate


def _envelope(model: Any) -> pb.JsonEnvelope:
    return pb.JsonEnvelope(
        schema_version=SCHEMA_VERSION,
        json=model.model_dump_json().encode(),
    )


def _json(request: pb.JsonEnvelope) -> dict[str, Any]:
    if request.schema_version != SCHEMA_VERSION:
        raise ValueError(f"unsupported schema version: {request.schema_version}")
    value = json.loads(request.json)
    if not isinstance(value, dict):
        raise ValueError("request JSON must be an object")
    return value


class RolloutPlaneService(rpc.RolloutPlaneServicer):
    def __init__(
        self,
        store: SQLiteStore,
        *,
        authorization: AuthorizationPolicy | None = None,
        maximum_batch_items: int = 256,
        maximum_batch_bytes: int = 2 * 1024 * 1024,
    ) -> None:
        if maximum_batch_items <= 0 or maximum_batch_bytes <= 0:
            raise ValueError("batch admission limits must be positive")
        self.store = store
        self.authorization = authorization
        self.maximum_batch_items = maximum_batch_items
        self.maximum_batch_bytes = maximum_batch_bytes

    async def _authorize(
        self,
        context: grpc.aio.ServicerContext[Any, Any],
        required: ClientRole,
    ) -> None:
        if self.authorization is None:
            return
        actual = self.authorization.role(context)
        if actual is None:
            await context.abort(grpc.StatusCode.UNAUTHENTICATED, "unrecognized client identity")
        if actual < required:
            await context.abort(grpc.StatusCode.PERMISSION_DENIED, "client role cannot invoke RPC")

    async def _abort(self, context: grpc.aio.ServicerContext[Any, Any], error: Exception) -> None:
        if isinstance(error, NotFoundError):
            code = grpc.StatusCode.NOT_FOUND
        elif isinstance(error, (ConflictError, InvalidLeaseError)):
            code = grpc.StatusCode.FAILED_PRECONDITION
        elif isinstance(error, (KeyError, TypeError, ValueError)):
            code = grpc.StatusCode.INVALID_ARGUMENT
        else:
            code = grpc.StatusCode.INTERNAL
        await context.abort(code, str(error))

    @requires(ClientRole.ADMIN)
    async def RegisterBundle(
        self, request: pb.JsonEnvelope, context: grpc.aio.ServicerContext[Any, Any]
    ) -> pb.JsonEnvelope:
        try:
            bundle = InferenceBundle.model_validate(_json(request))
            result = await asyncio.to_thread(self.store.register_bundle, bundle)
            return _envelope(result)
        except Exception as error:
            await self._abort(context, error)
            raise

    @requires(ClientRole.ADMIN)
    async def RegisterRun(
        self, request: pb.JsonEnvelope, context: grpc.aio.ServicerContext[Any, Any]
    ) -> pb.JsonEnvelope:
        try:
            run = TrainingRun.model_validate(_json(request))
            result = await asyncio.to_thread(self.store.register_run, run)
            return _envelope(result)
        except Exception as error:
            await self._abort(context, error)
            raise

    @requires(ClientRole.READER)
    async def GetRun(
        self, request: pb.Identifier, context: grpc.aio.ServicerContext[Any, Any]
    ) -> pb.JsonEnvelope:
        try:
            result = await asyncio.to_thread(self.store.get_run, request.value)
            return _envelope(result)
        except Exception as error:
            await self._abort(context, error)
            raise

    @requires(ClientRole.ADMIN)
    async def UpdateRunStatus(
        self, request: pb.JsonEnvelope, context: grpc.aio.ServicerContext[Any, Any]
    ) -> pb.JsonEnvelope:
        try:
            body = _json(request)
            result = await asyncio.to_thread(
                self.store.update_run_status,
                str(body["run_id"]),
                RunStatus(body["status"]),
                occurred_at_ns=(
                    int(body["occurred_at_ns"]) if body.get("occurred_at_ns") else None
                ),
            )
            return _envelope(result)
        except Exception as error:
            await self._abort(context, error)
            raise

    @requires(ClientRole.READER)
    async def ListRuns(
        self, request: pb.JsonEnvelope, context: grpc.aio.ServicerContext[Any, Any]
    ) -> pb.JsonEnvelope:
        try:
            body = _json(request)
            result = await asyncio.to_thread(
                self.store.list_runs_page,
                status=RunStatus(body["status"]) if body.get("status") else None,
                limit=int(body.get("limit", 100)),
                cursor=body.get("cursor"),
            )
            return _envelope(result)
        except Exception as error:
            await self._abort(context, error)
            raise

    @requires(ClientRole.READER)
    async def GetBundle(
        self, request: pb.Identifier, context: grpc.aio.ServicerContext[Any, Any]
    ) -> pb.JsonEnvelope:
        try:
            result = await asyncio.to_thread(self.store.get_bundle, request.value)
            return _envelope(result)
        except Exception as error:
            await self._abort(context, error)
            raise

    @requires(ClientRole.ADMIN)
    async def PromoteBundle(
        self, request: pb.JsonEnvelope, context: grpc.aio.ServicerContext[Any, Any]
    ) -> pb.JsonEnvelope:
        try:
            body = _json(request)
            result = await asyncio.to_thread(
                self.store.promote_bundle,
                str(body["alias"]),
                str(body["bundle_id"]),
                expected_current_bundle_id=body.get("expected_current_bundle_id"),
            )
            return _envelope(result)
        except Exception as error:
            await self._abort(context, error)
            raise

    @requires(ClientRole.ADMIN)
    async def RegisterCheckpoint(
        self, request: pb.JsonEnvelope, context: grpc.aio.ServicerContext[Any, Any]
    ) -> pb.JsonEnvelope:
        try:
            checkpoint = Checkpoint.model_validate(_json(request))
            result = await asyncio.to_thread(self.store.register_checkpoint, checkpoint)
            return _envelope(result)
        except Exception as error:
            await self._abort(context, error)
            raise

    @requires(ClientRole.READER)
    async def GetCheckpoint(
        self, request: pb.Identifier, context: grpc.aio.ServicerContext[Any, Any]
    ) -> pb.JsonEnvelope:
        try:
            result = await asyncio.to_thread(self.store.get_checkpoint, request.value)
            return _envelope(result)
        except Exception as error:
            await self._abort(context, error)
            raise

    @requires(ClientRole.READER)
    async def ListCheckpoints(
        self, request: pb.JsonEnvelope, context: grpc.aio.ServicerContext[Any, Any]
    ) -> pb.JsonEnvelope:
        try:
            body = _json(request)
            result = await asyncio.to_thread(
                self.store.list_checkpoints_page,
                str(body["run_id"]),
                limit=int(body.get("limit", 100)),
                cursor=body.get("cursor"),
            )
            return _envelope(result)
        except Exception as error:
            await self._abort(context, error)
            raise

    @requires(ClientRole.WORKER)
    async def AcquireLease(
        self, request: pb.JsonEnvelope, context: grpc.aio.ServicerContext[Any, Any]
    ) -> pb.JsonEnvelope:
        try:
            body = _json(request)
            result = await asyncio.to_thread(
                self.store.acquire_lease,
                rollout_id=str(body["rollout_id"]),
                bundle_id_or_alias=str(body["bundle_id_or_alias"]),
                worker_id=str(body["worker_id"]),
                ttl_seconds=float(body.get("ttl_seconds", 3600)),
                run_id=body.get("run_id"),
                task_id=body.get("task_id"),
                checkpoint_id=body.get("checkpoint_id"),
                parent_rollout_id=body.get("parent_rollout_id"),
                attempt=int(body.get("attempt", 0)),
                decision_chunk=int(body.get("decision_chunk", 0)),
                labels={str(k): str(v) for k, v in body.get("labels", {}).items()},
            )
            return _envelope(result)
        except Exception as error:
            await self._abort(context, error)
            raise

    @requires(ClientRole.READER)
    async def GetLease(
        self, request: pb.Identifier, context: grpc.aio.ServicerContext[Any, Any]
    ) -> pb.JsonEnvelope:
        try:
            result = await asyncio.to_thread(self.store.get_lease, request.value)
            return _envelope(result)
        except Exception as error:
            await self._abort(context, error)
            raise

    @requires(ClientRole.READER)
    async def ListLeases(
        self, request: pb.JsonEnvelope, context: grpc.aio.ServicerContext[Any, Any]
    ) -> pb.JsonEnvelope:
        try:
            body = _json(request)
            result = await asyncio.to_thread(
                self.store.list_leases_page,
                run_id=body.get("run_id"),
                rollout_id=body.get("rollout_id"),
                worker_id=body.get("worker_id"),
                limit=int(body.get("limit", 1_000)),
                cursor=body.get("cursor"),
            )
            return _envelope(result)
        except Exception as error:
            await self._abort(context, error)
            raise

    @requires(ClientRole.WORKER)
    async def RenewLease(
        self, request: pb.JsonEnvelope, context: grpc.aio.ServicerContext[Any, Any]
    ) -> pb.JsonEnvelope:
        try:
            body = _json(request)
            result = await asyncio.to_thread(
                self.store.renew_lease,
                str(body["lease_id"]),
                ttl_seconds=float(body.get("ttl_seconds", 3600)),
            )
            return _envelope(result)
        except Exception as error:
            await self._abort(context, error)
            raise

    @requires(ClientRole.WORKER)
    async def ReleaseLease(
        self, request: pb.Identifier, context: grpc.aio.ServicerContext[Any, Any]
    ) -> pb.JsonEnvelope:
        try:
            result = await asyncio.to_thread(self.store.release_lease, request.value)
            return _envelope(result)
        except Exception as error:
            await self._abort(context, error)
            raise

    @requires(ClientRole.WORKER)
    async def AppendEvents(
        self, request: pb.JsonBatch, context: grpc.aio.ServicerContext[Any, Any]
    ) -> pb.Count:
        try:
            if request.schema_version != SCHEMA_VERSION:
                raise ValueError(f"unsupported schema version: {request.schema_version}")
            if len(request.json) > self.maximum_batch_items:
                raise ValueError("event batch exceeds configured item limit")
            if sum(len(item) for item in request.json) > self.maximum_batch_bytes:
                raise ValueError("event batch exceeds configured decoded-byte limit")
            events = [RolloutEvent.model_validate_json(item) for item in request.json]
            count = await asyncio.to_thread(self.store.append_events, events)
            return pb.Count(value=count)
        except Exception as error:
            await self._abort(context, error)
            raise

    @requires(ClientRole.READER)
    async def ListEvents(
        self, request: pb.JsonEnvelope, context: grpc.aio.ServicerContext[Any, Any]
    ) -> pb.JsonBatch:
        try:
            body = _json(request)
            event_type = EventType(body["event_type"]) if body.get("event_type") else None
            events = await asyncio.to_thread(
                self.store.list_events,
                rollout_id=body.get("rollout_id"),
                event_type=event_type,
                limit=int(body.get("limit", 1000)),
            )
            return pb.JsonBatch(
                schema_version=SCHEMA_VERSION,
                json=[event.model_dump_json().encode() for event in events],
            )
        except Exception as error:
            await self._abort(context, error)
            raise

    @requires(ClientRole.READER)
    async def ListEventsPage(
        self, request: pb.JsonEnvelope, context: grpc.aio.ServicerContext[Any, Any]
    ) -> pb.JsonEnvelope:
        try:
            body = _json(request)
            event_type = EventType(body["event_type"]) if body.get("event_type") else None
            result = await asyncio.to_thread(
                self.store.list_events_page,
                run_id=body.get("run_id"),
                rollout_id=body.get("rollout_id"),
                event_type=event_type,
                bundle_id=body.get("bundle_id"),
                worker_id=body.get("worker_id"),
                from_ns=int(body["from_ns"]) if body.get("from_ns") is not None else None,
                to_ns=int(body["to_ns"]) if body.get("to_ns") is not None else None,
                limit=int(body.get("limit", 1_000)),
                cursor=body.get("cursor"),
            )
            return _envelope(result)
        except Exception as error:
            await self._abort(context, error)
            raise

    @requires(ClientRole.READER)
    async def QueryMetrics(
        self, request: pb.JsonEnvelope, context: grpc.aio.ServicerContext[Any, Any]
    ) -> pb.JsonBatch:
        try:
            body = _json(request)
            page = await asyncio.to_thread(
                self.store.query_metrics_page,
                name=body.get("name"),
                rollout_id=body.get("rollout_id"),
                bundle_id=body.get("bundle_id"),
                worker_id=body.get("worker_id"),
                limit=int(body.get("limit", 10_000)),
            )
            encoded = [record.model_dump_json().encode() for record in page.items]
            return pb.JsonBatch(schema_version=SCHEMA_VERSION, json=encoded)
        except Exception as error:
            await self._abort(context, error)
            raise

    @requires(ClientRole.READER)
    async def QueryMetricsPage(
        self, request: pb.JsonEnvelope, context: grpc.aio.ServicerContext[Any, Any]
    ) -> pb.JsonEnvelope:
        try:
            body = _json(request)
            result = await asyncio.to_thread(
                self.store.query_metrics_page,
                run_id=body.get("run_id"),
                name=body.get("name"),
                rollout_id=body.get("rollout_id"),
                bundle_id=body.get("bundle_id"),
                worker_id=body.get("worker_id"),
                from_ns=int(body["from_ns"]) if body.get("from_ns") is not None else None,
                to_ns=int(body["to_ns"]) if body.get("to_ns") is not None else None,
                limit=int(body.get("limit", 10_000)),
                cursor=body.get("cursor"),
            )
            return _envelope(result)
        except Exception as error:
            await self._abort(context, error)
            raise

    @requires(ClientRole.ADMIN)
    async def RegisterSpeculatorCandidate(
        self, request: pb.JsonEnvelope, context: grpc.aio.ServicerContext[Any, Any]
    ) -> pb.JsonEnvelope:
        try:
            candidate = SpeculatorCandidate.model_validate(_json(request))
            result = await asyncio.to_thread(self.store.register_speculator_candidate, candidate)
            return _envelope(result)
        except Exception as error:
            await self._abort(context, error)
            raise

    @requires(ClientRole.READER)
    async def GetSpeculatorCandidate(
        self, request: pb.Identifier, context: grpc.aio.ServicerContext[Any, Any]
    ) -> pb.JsonEnvelope:
        try:
            result = await asyncio.to_thread(self.store.get_speculator_candidate, request.value)
            return _envelope(result)
        except Exception as error:
            await self._abort(context, error)
            raise

    @requires(ClientRole.ADMIN)
    async def UpdateSpeculatorCandidateStatus(
        self, request: pb.JsonEnvelope, context: grpc.aio.ServicerContext[Any, Any]
    ) -> pb.JsonEnvelope:
        try:
            body = _json(request)
            result = await asyncio.to_thread(
                self.store.update_speculator_candidate_status,
                str(body["candidate_id"]),
                SpeculatorCandidateStatus(body["status"]),
                occurred_at_ns=(
                    int(body["occurred_at_ns"]) if body.get("occurred_at_ns") else None
                ),
            )
            return _envelope(result)
        except Exception as error:
            await self._abort(context, error)
            raise

    @requires(ClientRole.READER)
    async def ListSpeculatorCandidates(
        self, request: pb.JsonEnvelope, context: grpc.aio.ServicerContext[Any, Any]
    ) -> pb.JsonEnvelope:
        try:
            body = _json(request)
            result = await asyncio.to_thread(
                self.store.list_speculator_candidates_page,
                str(body["run_id"]),
                status=(SpeculatorCandidateStatus(body["status"]) if body.get("status") else None),
                limit=int(body.get("limit", 100)),
                cursor=body.get("cursor"),
            )
            return _envelope(result)
        except Exception as error:
            await self._abort(context, error)
            raise

    @requires(ClientRole.ADMIN)
    async def RecordSpeculatorEvaluation(
        self, request: pb.JsonEnvelope, context: grpc.aio.ServicerContext[Any, Any]
    ) -> pb.JsonEnvelope:
        try:
            evaluation = SpeculatorEvaluation.model_validate(_json(request))
            result = await asyncio.to_thread(self.store.record_speculator_evaluation, evaluation)
            return _envelope(result)
        except Exception as error:
            await self._abort(context, error)
            raise

    @requires(ClientRole.READER)
    async def ListSpeculatorEvaluations(
        self, request: pb.JsonEnvelope, context: grpc.aio.ServicerContext[Any, Any]
    ) -> pb.JsonEnvelope:
        try:
            body = _json(request)
            result = await asyncio.to_thread(
                self.store.list_speculator_evaluations_page,
                str(body["candidate_id"]),
                limit=int(body.get("limit", 100)),
                cursor=body.get("cursor"),
            )
            return _envelope(result)
        except Exception as error:
            await self._abort(context, error)
            raise

    @requires(ClientRole.ADMIN)
    async def PromoteSpeculatorCandidate(
        self, request: pb.JsonEnvelope, context: grpc.aio.ServicerContext[Any, Any]
    ) -> pb.JsonEnvelope:
        try:
            body = _json(request)
            result = await asyncio.to_thread(
                self.store.promote_speculator_candidate,
                str(body["candidate_id"]),
                alias=str(body["alias"]),
            )
            return _envelope(result)
        except Exception as error:
            await self._abort(context, error)
            raise

    @requires(ClientRole.READER)
    async def ListBundlePromotions(
        self, request: pb.JsonEnvelope, context: grpc.aio.ServicerContext[Any, Any]
    ) -> pb.JsonEnvelope:
        try:
            body = _json(request)
            result = await asyncio.to_thread(
                self.store.list_bundle_promotions_page,
                alias=body.get("alias"),
                bundle_id=body.get("bundle_id"),
                limit=int(body.get("limit", 1_000)),
                cursor=body.get("cursor"),
            )
            return _envelope(result)
        except Exception as error:
            await self._abort(context, error)
            raise

    @requires(ClientRole.READER)
    async def Health(
        self, request: pb.HealthRequest, context: grpc.aio.ServicerContext[Any, Any]
    ) -> pb.HealthResponse:
        try:
            ready = await asyncio.to_thread(self.store.readiness_check)
            if not ready:
                raise RuntimeError("storage schema is not ready")
            return pb.HealthResponse(status="serving", version=__version__)
        except Exception as error:
            await self._abort(context, error)
            raise

    @requires(ClientRole.READER)
    async def GetStats(
        self, request: pb.HealthRequest, context: grpc.aio.ServicerContext[Any, Any]
    ) -> pb.JsonEnvelope:
        try:
            result = await asyncio.to_thread(self.store.stats)
            return _envelope(result)
        except Exception as error:
            await self._abort(context, error)
            raise
