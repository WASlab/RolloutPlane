"""Async gRPC client with the same domain models as embedded mode."""

from __future__ import annotations

import json
from collections.abc import Iterable
from typing import Any

import grpc

from rolloutplane.contracts.proto import rolloutplane_pb2 as pb
from rolloutplane.contracts.proto import rolloutplane_pb2_grpc as rpc
from rolloutplane.models import (
    SCHEMA_VERSION,
    EventType,
    InferenceBundle,
    MetricRecord,
    RolloutEvent,
    RolloutLease,
)


def _request(body: dict[str, Any]) -> pb.JsonEnvelope:
    return pb.JsonEnvelope(
        schema_version=SCHEMA_VERSION,
        json=json.dumps(body, separators=(",", ":")).encode(),
    )


class RemoteRolloutPlane:
    def __init__(
        self,
        target: str,
        *,
        root_certificates: bytes | None = None,
        client_private_key: bytes | None = None,
        client_certificate_chain: bytes | None = None,
    ) -> None:
        tls_values = (root_certificates, client_private_key, client_certificate_chain)
        if any(value is not None for value in tls_values):
            if (client_private_key is None) != (client_certificate_chain is None):
                raise ValueError(
                    "client_private_key and client_certificate_chain must be provided together"
                )
            credentials = grpc.ssl_channel_credentials(
                root_certificates=root_certificates,
                private_key=client_private_key,
                certificate_chain=client_certificate_chain,
            )
            self.channel = grpc.aio.secure_channel(target, credentials)
        else:
            self.channel = grpc.aio.insecure_channel(target)
        self.stub = rpc.RolloutPlaneStub(self.channel)  # type: ignore[no-untyped-call]

    async def close(self) -> None:
        await self.channel.close()

    async def __aenter__(self) -> RemoteRolloutPlane:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()

    async def health(self) -> tuple[str, str]:
        response = await self.stub.Health(pb.HealthRequest())
        return response.status, response.version

    async def register_bundle(self, bundle: InferenceBundle) -> InferenceBundle:
        response = await self.stub.RegisterBundle(
            pb.JsonEnvelope(
                schema_version=SCHEMA_VERSION,
                json=bundle.model_dump_json().encode(),
            )
        )
        return InferenceBundle.model_validate_json(response.json)

    async def get_bundle(self, bundle_id_or_alias: str) -> InferenceBundle:
        response = await self.stub.GetBundle(pb.Identifier(value=bundle_id_or_alias))
        return InferenceBundle.model_validate_json(response.json)

    async def promote_bundle(self, alias: str, bundle_id: str) -> InferenceBundle:
        response = await self.stub.PromoteBundle(
            _request({"alias": alias, "bundle_id": bundle_id})
        )
        return InferenceBundle.model_validate_json(response.json)

    async def acquire_lease(
        self,
        *,
        rollout_id: str,
        bundle_id_or_alias: str,
        worker_id: str,
        ttl_seconds: float = 3600,
        labels: dict[str, str] | None = None,
    ) -> RolloutLease:
        response = await self.stub.AcquireLease(
            _request(
                {
                    "rollout_id": rollout_id,
                    "bundle_id_or_alias": bundle_id_or_alias,
                    "worker_id": worker_id,
                    "ttl_seconds": ttl_seconds,
                    "labels": labels or {},
                }
            )
        )
        return RolloutLease.model_validate_json(response.json)

    async def release_lease(self, lease_id: str) -> RolloutLease:
        response = await self.stub.ReleaseLease(pb.Identifier(value=lease_id))
        return RolloutLease.model_validate_json(response.json)

    async def append_many(self, events: Iterable[RolloutEvent]) -> int:
        response = await self.stub.AppendEvents(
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
        response = await self.stub.ListEvents(
            _request(
                {
                    "rollout_id": rollout_id,
                    "event_type": event_type,
                    "limit": limit,
                }
            )
        )
        return [RolloutEvent.model_validate_json(item) for item in response.json]

    async def query_metrics(
        self,
        *,
        name: str | None = None,
        rollout_id: str | None = None,
        bundle_id: str | None = None,
        limit: int = 10_000,
    ) -> list[MetricRecord]:
        response = await self.stub.QueryMetrics(
            _request(
                {
                    "name": name,
                    "rollout_id": rollout_id,
                    "bundle_id": bundle_id,
                    "limit": limit,
                }
            )
        )
        return [MetricRecord.model_validate_json(item) for item in response.json]
