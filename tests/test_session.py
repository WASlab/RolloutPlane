from __future__ import annotations

from collections.abc import Iterable

import pytest

from rolloutplane.adapters import RolloutSession
from rolloutplane.models import (
    EventType,
    InferenceBundle,
    MetricPoint,
    RolloutEvent,
    RolloutLease,
    RunStatus,
    TrainingRun,
)
from rolloutplane.registry import SQLiteStore


class AsyncStoreClient:
    def __init__(self, store: SQLiteStore) -> None:
        self.store = store
        self.renewals = 0

    async def acquire_lease(self, **kwargs: object) -> RolloutLease:
        return self.store.acquire_lease(**kwargs)  # type: ignore[arg-type]

    async def renew_lease(self, lease_id: str, *, ttl_seconds: float = 3600) -> RolloutLease:
        self.renewals += 1
        return self.store.renew_lease(lease_id, ttl_seconds=ttl_seconds)

    async def release_lease(self, lease_id: str) -> RolloutLease:
        return self.store.release_lease(lease_id)

    async def append_many(self, events: Iterable[RolloutEvent]) -> int:
        return self.store.append_events(events)


class FailingAppendClient(AsyncStoreClient):
    async def append_many(self, events: Iterable[RolloutEvent]) -> int:
        del events
        raise ConnectionError("ledger unavailable")


async def test_rollout_session_records_terminal_lifecycle(bundle: InferenceBundle) -> None:
    with SQLiteStore() as store:
        run = store.register_run(
            TrainingRun(
                name="session",
                algorithm="grpo",
                model="Qwen3-4B",
                environment="factorio/repair-v1",
            )
        )
        run = store.update_run_status(run.run_id, RunStatus.RUNNING)
        registered = store.register_bundle(bundle)
        client = AsyncStoreClient(store)
        async with RolloutSession(
            client,
            rollout_id="session-rollout",
            bundle_id_or_alias=registered.bundle_id or "",
            worker_id="worker-1",
            run_id=run.run_id,
            task_id="repair/reversed-inserter",
            writer_flush_interval_seconds=0.001,
        ) as session:
            await session.record(
                EventType.REWARD_RECORDED,
                metrics=(MetricPoint(name="reward.total", value=1.0),),
            )
            await session.terminate(reason="success", terminal=True, truncated=False)

        page = store.list_events_page(run_id=run.run_id)
        assert [event.event_type for event in page.items] == [
            EventType.ROLLOUT_STARTED,
            EventType.REWARD_RECORDED,
            EventType.TERMINATION_RECORDED,
            EventType.ROLLOUT_COMPLETED,
        ]
        assert store.get_lease(session.lease.lease_id).status == "released"  # type: ignore[union-attr]
        assert session.stats.written == 4


async def test_rollout_session_records_orchestrator_exception(
    bundle: InferenceBundle,
) -> None:
    with SQLiteStore() as store:
        registered = store.register_bundle(bundle)
        client = AsyncStoreClient(store)
        with pytest.raises(RuntimeError, match="agent crashed"):
            async with RolloutSession(
                client,
                rollout_id="failed-rollout",
                bundle_id_or_alias=registered.bundle_id or "",
                worker_id="worker-1",
                writer_flush_interval_seconds=0.001,
            ):
                raise RuntimeError("agent crashed")
        events = store.list_events_page(rollout_id="failed-rollout").items
        assert [event.event_type for event in events] == [
            EventType.ROLLOUT_STARTED,
            EventType.TERMINATION_RECORDED,
            EventType.ROLLOUT_FAILED,
        ]
        termination = next(
            event for event in events if event.event_type == EventType.TERMINATION_RECORDED
        )
        assert termination.payload["reason"] == "orchestrator_exception"
        assert events[-1].payload["error_type"] == "RuntimeError"


async def test_rollout_session_entry_failure_releases_its_lease(
    bundle: InferenceBundle,
) -> None:
    with SQLiteStore() as store:
        registered = store.register_bundle(bundle)
        client = FailingAppendClient(store)
        with pytest.raises(RuntimeError, match="event writer failed"):
            async with RolloutSession(
                client,
                rollout_id="entry-failure",
                bundle_id_or_alias=registered.bundle_id or "",
                worker_id="worker-1",
                writer_flush_interval_seconds=0.001,
                writer_max_attempts=1,
                writer_retry_base_seconds=0,
            ):
                pytest.fail("entry should not succeed")
        leases = store.list_leases_page(rollout_id="entry-failure").items
        assert len(leases) == 1
        assert leases[0].status == "released"
        assert store.stats().events == 0
