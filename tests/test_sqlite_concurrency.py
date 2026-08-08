from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

from rolloutplane.exceptions import ConflictError
from rolloutplane.models import EventType, InferenceBundle, RolloutEvent
from rolloutplane.registry import SQLiteStore


def test_two_process_style_writers_cannot_claim_one_rollout_sequence(
    tmp_path: Path,
    bundle: InferenceBundle,
) -> None:
    database = tmp_path / "concurrent.db"
    first = SQLiteStore(database)
    second = SQLiteStore(database)
    registered = first.register_bundle(bundle)
    lease = first.acquire_lease(
        rollout_id="shared-rollout",
        bundle_id_or_alias=registered.bundle_id or "",
        worker_id="worker-1",
        ttl_seconds=30,
    )
    barrier = Barrier(2)

    def append(store: SQLiteStore, event_id: str) -> str:
        barrier.wait()
        try:
            store.append_events(
                [
                    RolloutEvent(
                        event_id=event_id,
                        event_type=EventType.ROLLOUT_STARTED,
                        rollout_id="shared-rollout",
                        lease_id=lease.lease_id,
                        sequence=0,
                    )
                ]
            )
        except ConflictError:
            return "conflict"
        return "inserted"

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = (
                pool.submit(append, first, "event-a"),
                pool.submit(append, second, "event-b"),
            )
            outcomes = {future.result() for future in futures}
        assert outcomes == {"inserted", "conflict"}
        assert len(first.list_events(rollout_id="shared-rollout")) == 1
    finally:
        first.close()
        second.close()
