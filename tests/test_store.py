from __future__ import annotations

import pytest

from rolloutplane.exceptions import ConflictError, InvalidLeaseError
from rolloutplane.models import EventType, InferenceBundle, MetricPoint, RolloutEvent
from rolloutplane.registry import SQLiteStore


def test_bundle_lease_event_and_metric_roundtrip(bundle: InferenceBundle) -> None:
    with SQLiteStore() as store:
        registered = store.register_bundle(bundle)
        store.promote_bundle("production", registered.bundle_id or "")
        lease = store.acquire_lease(
            rollout_id="rollout-1",
            bundle_id_or_alias="production",
            worker_id="worker-1",
            ttl_seconds=30,
        )
        event = RolloutEvent(
            event_type=EventType.REWARD_RECORDED,
            rollout_id=lease.rollout_id,
            lease_id=lease.lease_id,
            bundle_id=lease.bundle_id,
            worker_id=lease.worker_id,
            metrics=(MetricPoint(name="reward.total", value=1.0),),
        )
        assert store.append_events([event, event]) == 1
        assert store.list_events(rollout_id="rollout-1") == [event]
        metrics = store.query_metrics(name="reward.total")
        assert len(metrics) == 1
        assert metrics[0][3].value == 1.0


def test_active_rollout_cannot_change_bundle(bundle: InferenceBundle) -> None:
    with SQLiteStore() as store:
        first = store.register_bundle(bundle)
        body = bundle.model_dump(mode="json")
        body["bundle_id"] = None
        body["target"]["version"] = "step-11"
        second = store.register_bundle(InferenceBundle.model_validate(body))
        store.acquire_lease(
            rollout_id="rollout-1",
            bundle_id_or_alias=first.bundle_id or "",
            worker_id="worker-1",
            ttl_seconds=30,
        )
        with pytest.raises(ConflictError):
            store.acquire_lease(
                rollout_id="rollout-1",
                bundle_id_or_alias=second.bundle_id or "",
                worker_id="worker-1",
                ttl_seconds=30,
            )


def test_event_must_match_lease(bundle: InferenceBundle) -> None:
    with SQLiteStore() as store:
        registered = store.register_bundle(bundle)
        lease = store.acquire_lease(
            rollout_id="rollout-1",
            bundle_id_or_alias=registered.bundle_id or "",
            worker_id="worker-1",
            ttl_seconds=30,
        )
        with pytest.raises(InvalidLeaseError):
            store.append_events(
                [
                    RolloutEvent(
                        event_type=EventType.ROLLOUT_COMPLETED,
                        rollout_id="wrong-rollout",
                        lease_id=lease.lease_id,
                        bundle_id=lease.bundle_id,
                    )
                ]
            )
