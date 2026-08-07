from __future__ import annotations

import grpc

from rolloutplane.client import RemoteRolloutPlane
from rolloutplane.contracts.proto import rolloutplane_pb2_grpc as rpc
from rolloutplane.models import EventType, InferenceBundle, MetricPoint, RolloutEvent
from rolloutplane.registry import SQLiteStore
from rolloutplane.server.service import RolloutPlaneService


async def test_grpc_roundtrip(bundle: InferenceBundle) -> None:
    store = SQLiteStore()
    server = grpc.aio.server()
    rpc.add_RolloutPlaneServicer_to_server(RolloutPlaneService(store), server)
    port = server.add_insecure_port("127.0.0.1:0")
    await server.start()
    try:
        async with RemoteRolloutPlane(f"127.0.0.1:{port}") as client:
            assert (await client.health())[0] == "serving"
            registered = await client.register_bundle(bundle)
            assert (await client.get_bundle(registered.bundle_id or "")) == registered
            lease = await client.acquire_lease(
                rollout_id="remote-1",
                bundle_id_or_alias=registered.bundle_id or "",
                worker_id="worker-1",
            )
            inserted = await client.append_many(
                [
                    RolloutEvent(
                        event_type=EventType.ROLLOUT_STARTED,
                        rollout_id=lease.rollout_id,
                        lease_id=lease.lease_id,
                        bundle_id=lease.bundle_id,
                        metrics=(MetricPoint(name="rollout.started", value=1),),
                    )
                ]
            )
            assert inserted == 1
            assert len(await client.list_events(rollout_id="remote-1")) == 1
            metrics = await client.query_metrics(name="rollout.started")
            assert len(metrics) == 1
            assert metrics[0].rollout_id == "remote-1"
            await client.release_lease(lease.lease_id)
    finally:
        await server.stop(grace=None)
        store.close()
