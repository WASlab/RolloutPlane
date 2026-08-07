"""Async gRPC service; storage work runs off the event loop."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import grpc

from rolloutplane import __version__
from rolloutplane.contracts.proto import rolloutplane_pb2 as pb
from rolloutplane.contracts.proto import rolloutplane_pb2_grpc as rpc
from rolloutplane.exceptions import ConflictError, InvalidLeaseError, NotFoundError
from rolloutplane.models import (
    SCHEMA_VERSION,
    EventType,
    InferenceBundle,
    MetricRecord,
    RolloutEvent,
)
from rolloutplane.registry import SQLiteStore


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
    def __init__(self, store: SQLiteStore) -> None:
        self.store = store

    async def _abort(
        self, context: grpc.aio.ServicerContext[Any, Any], error: Exception
    ) -> None:
        if isinstance(error, NotFoundError):
            code = grpc.StatusCode.NOT_FOUND
        elif isinstance(error, (ConflictError, InvalidLeaseError)):
            code = grpc.StatusCode.FAILED_PRECONDITION
        elif isinstance(error, ValueError):
            code = grpc.StatusCode.INVALID_ARGUMENT
        else:
            code = grpc.StatusCode.INTERNAL
        await context.abort(code, str(error))

    async def RegisterBundle(
        self, request: pb.JsonEnvelope, context: grpc.aio.ServicerContext[Any, Any]
    ) -> pb.JsonEnvelope:
        try:
            bundle = InferenceBundle.model_validate_json(request.json)
            result = await asyncio.to_thread(self.store.register_bundle, bundle)
            return _envelope(result)
        except Exception as error:
            await self._abort(context, error)
            raise

    async def GetBundle(
        self, request: pb.Identifier, context: grpc.aio.ServicerContext[Any, Any]
    ) -> pb.JsonEnvelope:
        try:
            result = await asyncio.to_thread(self.store.get_bundle, request.value)
            return _envelope(result)
        except Exception as error:
            await self._abort(context, error)
            raise

    async def PromoteBundle(
        self, request: pb.JsonEnvelope, context: grpc.aio.ServicerContext[Any, Any]
    ) -> pb.JsonEnvelope:
        try:
            body = _json(request)
            result = await asyncio.to_thread(
                self.store.promote_bundle,
                str(body["alias"]),
                str(body["bundle_id"]),
            )
            return _envelope(result)
        except Exception as error:
            await self._abort(context, error)
            raise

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
                labels={str(k): str(v) for k, v in body.get("labels", {}).items()},
            )
            return _envelope(result)
        except Exception as error:
            await self._abort(context, error)
            raise

    async def ReleaseLease(
        self, request: pb.Identifier, context: grpc.aio.ServicerContext[Any, Any]
    ) -> pb.JsonEnvelope:
        try:
            result = await asyncio.to_thread(self.store.release_lease, request.value)
            return _envelope(result)
        except Exception as error:
            await self._abort(context, error)
            raise

    async def AppendEvents(
        self, request: pb.JsonBatch, context: grpc.aio.ServicerContext[Any, Any]
    ) -> pb.Count:
        try:
            if request.schema_version != SCHEMA_VERSION:
                raise ValueError(f"unsupported schema version: {request.schema_version}")
            events = [RolloutEvent.model_validate_json(item) for item in request.json]
            count = await asyncio.to_thread(self.store.append_events, events)
            return pb.Count(value=count)
        except Exception as error:
            await self._abort(context, error)
            raise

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

    async def QueryMetrics(
        self, request: pb.JsonEnvelope, context: grpc.aio.ServicerContext[Any, Any]
    ) -> pb.JsonBatch:
        try:
            body = _json(request)
            rows = await asyncio.to_thread(
                self.store.query_metrics,
                name=body.get("name"),
                rollout_id=body.get("rollout_id"),
                bundle_id=body.get("bundle_id"),
                limit=int(body.get("limit", 10_000)),
            )
            encoded = [
                MetricRecord(
                    occurred_at_ns=occurred_at_ns,
                    rollout_id=rollout_id,
                    bundle_id=bundle_id,
                    metric=metric,
                )
                .model_dump_json()
                .encode()
                for occurred_at_ns, rollout_id, bundle_id, metric in rows
            ]
            return pb.JsonBatch(schema_version=SCHEMA_VERSION, json=encoded)
        except Exception as error:
            await self._abort(context, error)
            raise

    async def Health(
        self, request: pb.HealthRequest, context: grpc.aio.ServicerContext[Any, Any]
    ) -> pb.HealthResponse:
        return pb.HealthResponse(status="serving", version=__version__)
