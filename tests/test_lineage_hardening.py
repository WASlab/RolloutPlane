from __future__ import annotations

import pytest

from rolloutplane.exceptions import ConflictError, InvalidLeaseError
from rolloutplane.models import (
    ArtifactRef,
    Checkpoint,
    EventType,
    InferenceBundle,
    RolloutEvent,
    RunStatus,
    TrainingRun,
)
from rolloutplane.registry import SQLiteStore


def _running_run(store: SQLiteStore, name: str) -> TrainingRun:
    run = store.register_run(
        TrainingRun(
            name=name,
            algorithm="grpo",
            model="Qwen3-4B",
            environment="factorio/repair-v1",
        )
    )
    return store.update_run_status(run.run_id, RunStatus.RUNNING)


def test_checkpoint_derives_run_and_rejects_an_explicit_mismatch(
    bundle: InferenceBundle,
) -> None:
    with SQLiteStore() as store:
        checkpoint_run = _running_run(store, "checkpoint-run")
        other_run = _running_run(store, "other-run")
        registered = store.register_bundle(bundle)
        checkpoint = store.register_checkpoint(
            Checkpoint(
                run_id=checkpoint_run.run_id,
                step=12,
                artifact=ArtifactRef(
                    uri="s3://research/checkpoints/12",
                    digest="sha256:checkpoint-12",
                ),
                bundle_id=registered.bundle_id,
            )
        )

        derived = store.acquire_lease(
            rollout_id="derived-run",
            bundle_id_or_alias=registered.bundle_id or "",
            worker_id="worker-1",
            ttl_seconds=30,
            checkpoint_id=checkpoint.checkpoint_id,
        )
        assert derived.run_id == checkpoint_run.run_id

        with pytest.raises(InvalidLeaseError, match="different run"):
            store.acquire_lease(
                rollout_id="mismatched-run",
                bundle_id_or_alias=registered.bundle_id or "",
                worker_id="worker-1",
                ttl_seconds=30,
                run_id=other_run.run_id,
                checkpoint_id=checkpoint.checkpoint_id,
            )


def test_checkpoint_parent_requires_monotonic_step() -> None:
    with SQLiteStore() as store:
        run = _running_run(store, "checkpoint-lineage")
        parent = store.register_checkpoint(
            Checkpoint(
                run_id=run.run_id,
                step=12,
                artifact=ArtifactRef(
                    uri="s3://research/checkpoints/parent",
                    digest="sha256:checkpoint-parent",
                ),
            )
        )
        with pytest.raises(ConflictError, match="greater than its parent"):
            store.register_checkpoint(
                Checkpoint(
                    run_id=run.run_id,
                    step=12,
                    parent_checkpoint_id=parent.checkpoint_id,
                    artifact=ArtifactRef(
                        uri="s3://research/checkpoints/child",
                        digest="sha256:checkpoint-child",
                    ),
                )
            )


def test_parent_rollout_requires_existing_same_run_and_later_chunk(
    bundle: InferenceBundle,
) -> None:
    with SQLiteStore() as store:
        run = _running_run(store, "lineage-run")
        other_run = _running_run(store, "other-lineage-run")
        registered = store.register_bundle(bundle)
        parent = store.acquire_lease(
            rollout_id="parent",
            bundle_id_or_alias=registered.bundle_id or "",
            worker_id="worker-1",
            ttl_seconds=30,
            run_id=run.run_id,
            decision_chunk=4,
        )

        with pytest.raises(InvalidLeaseError, match="does not exist"):
            store.acquire_lease(
                rollout_id="missing-parent-child",
                bundle_id_or_alias=registered.bundle_id or "",
                worker_id="worker-1",
                ttl_seconds=30,
                run_id=run.run_id,
                parent_rollout_id="missing-parent",
                decision_chunk=5,
            )

        with pytest.raises(InvalidLeaseError, match="different run"):
            store.acquire_lease(
                rollout_id="cross-run-child",
                bundle_id_or_alias=registered.bundle_id or "",
                worker_id="worker-1",
                ttl_seconds=30,
                run_id=other_run.run_id,
                parent_rollout_id=parent.rollout_id,
                decision_chunk=5,
            )

        for decision_chunk in (3, 4):
            with pytest.raises(InvalidLeaseError, match="must be greater"):
                store.acquire_lease(
                    rollout_id=f"nonmonotonic-child-{decision_chunk}",
                    bundle_id_or_alias=registered.bundle_id or "",
                    worker_id="worker-1",
                    ttl_seconds=30,
                    run_id=run.run_id,
                    parent_rollout_id=parent.rollout_id,
                    decision_chunk=decision_chunk,
                )

        child = store.acquire_lease(
            rollout_id="valid-child",
            bundle_id_or_alias=registered.bundle_id or "",
            worker_id="worker-1",
            ttl_seconds=30,
            run_id=run.run_id,
            parent_rollout_id=parent.rollout_id,
            decision_chunk=5,
        )
        assert child.parent_rollout_id == parent.rollout_id
        assert child.run_id == parent.run_id


@pytest.mark.parametrize(
    "terminal_status",
    (RunStatus.COMPLETED, RunStatus.FAILED, RunStatus.CANCELLED),
)
def test_new_lease_backed_event_is_rejected_after_run_is_terminal(
    bundle: InferenceBundle,
    terminal_status: RunStatus,
) -> None:
    with SQLiteStore() as store:
        run = _running_run(store, f"terminal-{terminal_status}")
        registered = store.register_bundle(bundle)
        lease = store.acquire_lease(
            rollout_id=f"rollout-{terminal_status}",
            bundle_id_or_alias=registered.bundle_id or "",
            worker_id="worker-1",
            ttl_seconds=30,
            run_id=run.run_id,
        )
        store.update_run_status(run.run_id, terminal_status)

        with pytest.raises(InvalidLeaseError, match="run is terminal"):
            store.append_events(
                [
                    RolloutEvent(
                        event_type=EventType.TURN_COMPLETED,
                        lease_id=lease.lease_id,
                        rollout_id=lease.rollout_id,
                    )
                ]
            )
        assert store.stats().events == 0


def test_exact_event_retry_remains_idempotent_after_run_is_terminal(
    bundle: InferenceBundle,
) -> None:
    with SQLiteStore() as store:
        run = _running_run(store, "terminal-idempotency")
        registered = store.register_bundle(bundle)
        lease = store.acquire_lease(
            rollout_id="terminal-idempotency-rollout",
            bundle_id_or_alias=registered.bundle_id or "",
            worker_id="worker-1",
            ttl_seconds=30,
            run_id=run.run_id,
        )
        start = RolloutEvent(
            event_id="terminal-idempotency-start",
            event_type=EventType.ROLLOUT_STARTED,
            lease_id=lease.lease_id,
            rollout_id=lease.rollout_id,
            sequence=0,
        )
        event = RolloutEvent(
            event_id="terminal-idempotency-event",
            event_type=EventType.TURN_COMPLETED,
            lease_id=lease.lease_id,
            rollout_id=lease.rollout_id,
            sequence=1,
        )
        assert store.append_events([start]) == 1
        assert store.append_events([event]) == 1
        store.update_run_status(run.run_id, RunStatus.COMPLETED)

        assert store.append_events([event]) == 0
        assert store.stats().events == 2


@pytest.mark.parametrize(
    "event_type",
    (
        EventType.ROLLOUT_STARTED,
        EventType.TURN_COMPLETED,
        EventType.INFERENCE_COMPLETED,
        EventType.ENVIRONMENT_COMPLETED,
        EventType.REWARD_RECORDED,
        EventType.TERMINATION_RECORDED,
        EventType.ROLLOUT_COMPLETED,
        EventType.ROLLOUT_FAILED,
    ),
)
def test_rollout_events_require_a_live_lease(event_type: EventType) -> None:
    values: dict[str, object] = {
        "event_type": event_type,
        "rollout_id": "spoofed-rollout",
        "run_id": "spoofed-run",
        "bundle_id": "spoofed-bundle",
        "worker_id": "spoofed-worker",
    }
    if event_type == EventType.INFERENCE_COMPLETED:
        from rolloutplane.models import InferenceAttestation

        values["inference"] = InferenceAttestation(
            target_digest="sha256:target",
            tokenizer_digest="sha256:tokenizer",
            engine_digest="sha256:engine",
        )
    event = RolloutEvent.model_validate(values)
    with SQLiteStore() as store, pytest.raises(
        InvalidLeaseError, match="require a rollout lease"
    ):
        store.append_events([event])


def test_unleased_coordinator_event_references_must_exist(
    bundle: InferenceBundle,
) -> None:
    with SQLiteStore() as store:
        with pytest.raises(Exception, match="not found"):
            store.append_events(
                [
                    RolloutEvent(
                        event_type=EventType.CUSTOM,
                        run_id="missing-run",
                        bundle_id="missing-bundle",
                    )
                ]
            )

        run = store.register_run(
            TrainingRun(
                name="coordinator-event",
                algorithm="eval",
                model="Qwen3-4B",
                environment="factorio/repair-v1",
            )
        )
        registered = store.register_bundle(bundle)
        assert (
            store.append_events(
                [
                    RolloutEvent(
                        event_type=EventType.CUSTOM,
                        run_id=run.run_id,
                        bundle_id=registered.bundle_id,
                    )
                ]
            )
            == 1
        )


def test_rollout_event_history_is_contiguous_and_closes_once(
    bundle: InferenceBundle,
) -> None:
    with SQLiteStore() as store:
        registered = store.register_bundle(bundle)
        lease = store.acquire_lease(
            rollout_id="strict-history",
            bundle_id_or_alias=registered.bundle_id or "",
            worker_id="worker-1",
            ttl_seconds=30,
        )

        with pytest.raises(ConflictError, match="must begin"):
            store.append_events(
                [
                    RolloutEvent(
                        event_type=EventType.TURN_COMPLETED,
                        lease_id=lease.lease_id,
                        sequence=0,
                    )
                ]
            )
        store.append_events(
            [
                RolloutEvent(
                    event_type=EventType.ROLLOUT_STARTED,
                    lease_id=lease.lease_id,
                    sequence=0,
                ),
                RolloutEvent(
                    event_type=EventType.ROLLOUT_COMPLETED,
                    lease_id=lease.lease_id,
                    sequence=1,
                ),
            ]
        )
        with pytest.raises(ConflictError, match="terminal"):
            store.append_events(
                [
                    RolloutEvent(
                        event_type=EventType.REWARD_RECORDED,
                        lease_id=lease.lease_id,
                        sequence=2,
                    )
                ]
            )


def test_checkpoint_rejects_an_unrelated_leased_bundle(
    bundle: InferenceBundle,
) -> None:
    with SQLiteStore() as store:
        run = _running_run(store, "checkpoint-bundle")
        first = store.register_bundle(
            bundle.model_copy(update={"bundle_id": None, "speculator": None})
        )
        second = store.register_bundle(
            first.model_copy(
                update={
                    "bundle_id": None,
                    "policy_step": 11,
                    "target": first.target.model_copy(
                        update={
                            "version": "step-11",
                            "digest": "sha256:target-step-11",
                        }
                    ),
                }
            )
        )
        checkpoint = store.register_checkpoint(
            Checkpoint(
                run_id=run.run_id,
                step=10,
                bundle_id=first.bundle_id,
                artifact=ArtifactRef(
                    uri="memory://checkpoint-10", digest="sha256:checkpoint-10"
                ),
            )
        )
        with pytest.raises(InvalidLeaseError, match="different inference bundle"):
            store.acquire_lease(
                rollout_id="wrong-checkpoint-bundle",
                bundle_id_or_alias=second.bundle_id or "",
                worker_id="worker-1",
                ttl_seconds=30,
                run_id=run.run_id,
                checkpoint_id=checkpoint.checkpoint_id,
            )
