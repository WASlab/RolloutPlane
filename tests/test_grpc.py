from __future__ import annotations

import grpc
import pytest

from rolloutplane.adapters import EnvironmentRecorder, InferenceRuntimeCallback
from rolloutplane.client import RemoteRolloutPlane
from rolloutplane.contracts.proto import rolloutplane_pb2_grpc as rpc
from rolloutplane.models import (
    ArtifactRef,
    Checkpoint,
    EventType,
    InferenceBundle,
    MetricPoint,
    RolloutEvent,
    RunStatus,
    TrainingRun,
)
from rolloutplane.registry import SQLiteStore
from rolloutplane.server.service import RolloutPlaneService


async def test_grpc_roundtrip(bundle: InferenceBundle) -> None:
    store = SQLiteStore()
    server = grpc.aio.server()
    rpc.add_RolloutPlaneServicer_to_server(  # type: ignore[no-untyped-call]
        RolloutPlaneService(store), server
    )
    port = server.add_insecure_port("127.0.0.1:0")
    await server.start()
    try:
        async with RemoteRolloutPlane(f"127.0.0.1:{port}") as client:
            assert (await client.health())[0] == "serving"
            run = await client.register_run(
                TrainingRun(
                    name="remote-run",
                    algorithm="grpo",
                    model="Qwen3-4B",
                    environment="factorio/repair-v1",
                )
            )
            run = await client.update_run_status(run.run_id, RunStatus.RUNNING)
            registered = await client.register_bundle(
                bundle.model_copy(update={"bundle_id": None, "speculator": None})
            )
            assert (await client.get_bundle(registered.bundle_id or "")) == registered
            await client.promote_bundle("production", registered.bundle_id or "")
            promotions = await client.list_bundle_promotions(alias="production")
            assert promotions.items[0].bundle_id == registered.bundle_id
            lease = await client.acquire_lease(
                rollout_id="remote-1",
                bundle_id_or_alias="production",
                worker_id="worker-1",
                run_id=run.run_id,
            )
            assert await client.get_lease(lease.lease_id) == lease
            assert (await client.list_leases(run_id=run.run_id)).items == (lease,)
            checkpoint = await client.register_checkpoint(
                Checkpoint(
                    run_id=run.run_id,
                    step=1,
                    artifact=ArtifactRef(uri="memory://step-1", digest="sha256:step-1"),
                    bundle_id=registered.bundle_id,
                )
            )
            assert (await client.get_checkpoint(checkpoint.checkpoint_id or "")) == checkpoint
            assert (await client.list_runs()).items == (run,)
            recorder = EnvironmentRecorder(lease)
            start = recorder.event(
                EventType.ROLLOUT_STARTED,
                metrics=(MetricPoint(name="rollout.started", value=1),),
            )
            inference = InferenceRuntimeCallback(
                registered, recorder=recorder
            ).completed_event(
                observed_target_digest=registered.target.digest or "",
                observed_tokenizer_digest=registered.tokenizer.digest or "",
                observed_engine_digest=registered.engine.digest or "",
                observed_speculator_digest=None,
                effective_sampling=registered.sampling,
                request_seed=17,
                policy_step=registered.policy_step or 0,
                payload={"request_id": "grpc-inference-1"},
            )
            inserted = await client.append_many([start, inference])
            assert inserted == 2
            assert len(await client.list_events(rollout_id="remote-1")) == 2
            metrics = await client.query_metrics(name="rollout.started")
            assert len(metrics) == 1
            assert metrics[0].rollout_id == "remote-1"
            event_page = await client.list_events_page(run_id=run.run_id)
            assert event_page.items[0].run_id == run.run_id
            metric_page = await client.query_metrics_page(run_id=run.run_id)
            assert metric_page.items[0].run_id == run.run_id
            await client.renew_lease(lease.lease_id)
            await client.release_lease(lease.lease_id)
    finally:
        await server.stop(grace=None)
        store.close()


async def test_grpc_rejects_event_batches_over_admission_limit() -> None:
    store = SQLiteStore()
    server = grpc.aio.server()
    rpc.add_RolloutPlaneServicer_to_server(  # type: ignore[no-untyped-call]
        RolloutPlaneService(store, maximum_batch_items=1), server
    )
    port = server.add_insecure_port("127.0.0.1:0")
    await server.start()
    try:
        async with RemoteRolloutPlane(f"127.0.0.1:{port}") as client:
            with pytest.raises(grpc.aio.AioRpcError) as captured:
                await client.append_many(
                    [
                        RolloutEvent(event_type=EventType.CUSTOM),
                        RolloutEvent(event_type=EventType.CUSTOM),
                    ]
                )
            assert captured.value.code() == grpc.StatusCode.INVALID_ARGUMENT
    finally:
        await server.stop(grace=None)
        store.close()
