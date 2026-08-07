"""Zero-network-overhead facade for colocated rollout producers."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from rolloutplane.models import InferenceBundle, RolloutEvent, RolloutLease
from rolloutplane.registry import SQLiteStore


class EmbeddedRolloutPlane:
    def __init__(self, database: str | Path = ":memory:") -> None:
        self.store = SQLiteStore(database)

    def close(self) -> None:
        self.store.close()

    def __enter__(self) -> EmbeddedRolloutPlane:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def register_bundle(self, bundle: InferenceBundle) -> InferenceBundle:
        return self.store.register_bundle(bundle)

    def promote_bundle(self, alias: str, bundle_id: str) -> InferenceBundle:
        return self.store.promote_bundle(alias, bundle_id)

    def acquire_lease(
        self,
        *,
        rollout_id: str,
        bundle_id_or_alias: str,
        worker_id: str,
        ttl_seconds: float = 3600,
        labels: dict[str, str] | None = None,
    ) -> RolloutLease:
        return self.store.acquire_lease(
            rollout_id=rollout_id,
            bundle_id_or_alias=bundle_id_or_alias,
            worker_id=worker_id,
            ttl_seconds=ttl_seconds,
            labels=labels,
        )

    def release_lease(self, lease_id: str) -> RolloutLease:
        return self.store.release_lease(lease_id)

    def append(self, event: RolloutEvent) -> int:
        return self.store.append_events([event])

    def append_many(self, events: Iterable[RolloutEvent]) -> int:
        return self.store.append_events(events)
