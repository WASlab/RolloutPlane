from __future__ import annotations

import pytest

from rolloutplane.exceptions import ConflictError, InvalidLeaseError
from rolloutplane.models import (
    ArtifactRef,
    Checkpoint,
    EventType,
    InferenceBundle,
    MetricPoint,
    RolloutEvent,
    RunStatus,
    RuntimeComponent,
    SpeculatorCandidate,
    SpeculatorCandidateStatus,
    SpeculatorEvaluation,
    TrainingRun,
)
from rolloutplane.registry import SQLiteStore
from rolloutplane.speculation import SpeculatorCoordinator


def training_run(name: str = "repair-grpo") -> TrainingRun:
    return TrainingRun(
        name=name,
        algorithm="grpo",
        model="Qwen3-4B",
        environment="factorio/repair-v1",
        labels={"seed": "17"},
    )


def _ready_candidate(
    store: SQLiteStore,
    *,
    run_id: str,
    target: InferenceBundle,
    expected_alias_bundle_id: str,
    suffix: str,
) -> SpeculatorCandidate:
    candidate = store.register_speculator_candidate(
        SpeculatorCandidate(
            candidate_id=f"speculator-{suffix}",
            run_id=run_id,
            target_bundle_id=target.bundle_id or "",
            expected_alias_bundle_id=expected_alias_bundle_id,
            speculator=RuntimeComponent(
                name="dspark-qwen3-4b",
                version=suffix,
                digest=f"sha256:draft-{suffix}",
                metadata={
                    "method": "dspark",
                    "num_speculative_tokens": 7,
                    "rejection_sample_method": "standard",
                },
            ),
            trained_from_step=target.policy_step or 0,
        )
    )
    store.update_speculator_candidate_status(
        candidate.candidate_id, SpeculatorCandidateStatus.TRAINING
    )
    store.update_speculator_candidate_status(
        candidate.candidate_id, SpeculatorCandidateStatus.EVALUATING
    )
    store.record_speculator_evaluation(
        SpeculatorEvaluation(
            evaluation_id=f"evaluation-{suffix}",
            candidate_id=candidate.candidate_id,
            greedy_match_rate=1.0,
            mean_target_logprob_error=1e-5,
            structured_output_validity_delta=0.0,
            target_tokens_per_second_ratio=1.2,
            sample_count=512,
            sampling_regime_count=2,
            structured_output_sample_count=64,
            evaluation_protocol="speculator-parity/v1",
            dataset_digest="sha256:parity-corpus-v1",
            evaluation_seed=17,
            evaluator=RuntimeComponent(
                name="rolloutplane-speculator-evaluator",
                version="0.2.0",
                digest="sha256:evaluator-0.2.0",
            ),
            evidence_artifact=ArtifactRef(
                uri=f"memory://evaluation-{suffix}",
                digest=f"sha256:evaluation-{suffix}",
            ),
        )
    )
    return store.get_speculator_candidate(candidate.candidate_id)


def test_event_batch_rolls_back_as_one_transaction() -> None:
    with SQLiteStore() as store:
        first = RolloutEvent(event_id="duplicate", event_type=EventType.CUSTOM)
        conflicting = RolloutEvent(
            event_id="duplicate", event_type=EventType.CUSTOM, payload={"different": True}
        )
        with pytest.raises(ConflictError):
            store.append_events([first, conflicting])
        assert store.stats().events == 0
        assert store.stats().metrics == 0


def test_expired_leases_are_persisted_for_audit(bundle: InferenceBundle) -> None:
    with SQLiteStore() as store:
        registered = store.register_bundle(bundle)
        lease = store.acquire_lease(
            rollout_id="expires",
            bundle_id_or_alias=registered.bundle_id or "",
            worker_id="worker-1",
            ttl_seconds=30,
        )
        assert store.expire_stale_leases(occurred_at_ns=lease.expires_at_ns + 1) == 1
        assert store.get_lease(lease.lease_id).status == "expired"
        assert store.list_leases_page(rollout_id=lease.rollout_id).items[0].status == "expired"
        assert store.stats().active_leases == 0


def test_run_checkpoint_lease_and_cursor_evidence(bundle: InferenceBundle) -> None:
    with SQLiteStore() as store:
        run = store.register_run(training_run())
        run = store.update_run_status(run.run_id, RunStatus.RUNNING)
        registered = store.register_bundle(
            bundle.model_copy(update={"bundle_id": None, "speculator": None})
        )
        checkpoint = store.register_checkpoint(
            Checkpoint(
                run_id=run.run_id,
                step=42,
                artifact=ArtifactRef(
                    uri="s3://research/checkpoints/42",
                    digest="sha256:checkpoint-42",
                ),
                bundle_id=registered.bundle_id,
            )
        )
        lease = store.acquire_lease(
            rollout_id="rollout-1",
            bundle_id_or_alias=registered.bundle_id or "",
            worker_id="worker-1",
            ttl_seconds=30,
            run_id=run.run_id,
            task_id="repair/reversed-inserter",
            checkpoint_id=checkpoint.checkpoint_id,
            attempt=2,
            decision_chunk=1,
        )
        renewed = store.renew_lease(lease.lease_id, ttl_seconds=60)
        assert renewed.expires_at_ns > lease.expires_at_ns
        events = [
            RolloutEvent(
                event_id=f"event-{index}",
                event_type=EventType.TURN_COMPLETED,
                occurred_at_ns=100 + index,
                rollout_id=lease.rollout_id,
                lease_id=lease.lease_id,
                bundle_id=lease.bundle_id,
                sequence=index + 1,
                metrics=(MetricPoint(name="reward.progress", value=float(index)),),
            )
            for index in range(3)
        ]
        assert (
            store.append_events(
                [
                    RolloutEvent(
                        event_id="event-start",
                        event_type=EventType.ROLLOUT_STARTED,
                        occurred_at_ns=99,
                        rollout_id=lease.rollout_id,
                        lease_id=lease.lease_id,
                        bundle_id=lease.bundle_id,
                        sequence=0,
                    )
                ]
            )
            == 1
        )
        assert store.append_events(events) == 3

        first = store.list_events_page(
            run_id=run.run_id, event_type=EventType.TURN_COMPLETED, limit=2
        )
        assert [event.event_id for event in first.items] == ["event-0", "event-1"]
        assert all(event.run_id == run.run_id for event in first.items)
        assert first.next_cursor
        second = store.list_events_page(
            run_id=run.run_id,
            event_type=EventType.TURN_COMPLETED,
            limit=2,
            cursor=first.next_cursor,
        )
        assert [event.event_id for event in second.items] == ["event-2"]

        metrics = store.query_metrics_page(run_id=run.run_id, name="reward.progress", limit=2)
        assert [record.metric.value for record in metrics.items] == [0.0, 1.0]
        assert metrics.items[0].event_id == "event-0"
        assert metrics.next_cursor
        assert len(store.list_checkpoints_page(run.run_id).items) == 1

        store.update_run_status(run.run_id, RunStatus.COMPLETED)
        with pytest.raises(InvalidLeaseError):
            store.renew_lease(lease.lease_id)


def test_run_and_candidate_state_machines(bundle: InferenceBundle) -> None:
    with SQLiteStore() as store:
        run = store.register_run(training_run())
        registered = store.register_bundle(
            bundle.model_copy(update={"bundle_id": None, "speculator": None})
        )
        with pytest.raises(ConflictError):
            store.update_run_status(run.run_id, RunStatus.COMPLETED)
        run = store.update_run_status(run.run_id, RunStatus.RUNNING)

        candidate = store.register_speculator_candidate(
            SpeculatorCandidate(
                run_id=run.run_id,
                target_bundle_id=registered.bundle_id or "",
                expected_alias_bundle_id=registered.bundle_id,
                speculator=RuntimeComponent(
                    name="dspark-qwen3-4b",
                    version="step-42",
                    digest="sha256:draft-42",
                    metadata={"method": "dspark", "num_speculative_tokens": 7},
                ),
                trained_from_step=10,
            )
        )
        candidate = store.update_speculator_candidate_status(
            candidate.candidate_id, SpeculatorCandidateStatus.TRAINING
        )
        candidate = store.update_speculator_candidate_status(
            candidate.candidate_id, SpeculatorCandidateStatus.EVALUATING
        )
        evaluation = store.record_speculator_evaluation(
            SpeculatorEvaluation(
                candidate_id=candidate.candidate_id,
                greedy_match_rate=1.0,
                mean_target_logprob_error=1e-5,
                structured_output_validity_delta=0.0,
                target_tokens_per_second_ratio=1.14,
                sample_count=512,
                sampling_regime_count=2,
                structured_output_sample_count=64,
                evaluation_protocol="speculator-parity/v1",
                dataset_digest="sha256:parity-corpus-v1",
                evaluation_seed=17,
                evaluator=RuntimeComponent(
                    name="rolloutplane-speculator-evaluator",
                    version="0.2.0",
                    digest="sha256:evaluator-0.2.0",
                ),
                evidence_artifact=ArtifactRef(
                    uri="s3://research/speculator/evaluation-1.json",
                    digest="sha256:evaluation-1",
                    media_type="application/json",
                ),
            )
        )
        assert evaluation.passed
        assert store.get_speculator_candidate(candidate.candidate_id).status == (
            SpeculatorCandidateStatus.READY
        )
        assert store.list_speculator_evaluations_page(candidate.candidate_id).items == (evaluation,)
        with pytest.raises(ConflictError):
            store.update_speculator_candidate_status(
                candidate.candidate_id, SpeculatorCandidateStatus.PROMOTED
            )


def test_candidate_evaluation_and_promotion_preserve_active_lease(
    bundle: InferenceBundle,
) -> None:
    with SQLiteStore() as store:
        run = store.register_run(training_run())
        run = store.update_run_status(run.run_id, RunStatus.RUNNING)
        original = store.register_bundle(
            bundle.model_copy(update={"bundle_id": None, "speculator": None})
        )
        store.promote_bundle("production", original.bundle_id or "")
        active = store.acquire_lease(
            rollout_id="before-promotion",
            bundle_id_or_alias="production",
            worker_id="worker-1",
            ttl_seconds=60,
            run_id=run.run_id,
        )
        candidate = store.register_speculator_candidate(
            SpeculatorCandidate(
                run_id=run.run_id,
                target_bundle_id=original.bundle_id or "",
                expected_alias_bundle_id=original.bundle_id,
                speculator=RuntimeComponent(
                    name="dspark-qwen3-4b",
                    version="step-250",
                    digest="sha256:draft-250",
                    metadata={
                        "method": "dspark",
                        "num_speculative_tokens": 7,
                        "rejection_sample_method": "standard",
                    },
                ),
                trained_from_step=10,
            )
        )
        store.update_speculator_candidate_status(
            candidate.candidate_id, SpeculatorCandidateStatus.TRAINING
        )
        store.update_speculator_candidate_status(
            candidate.candidate_id, SpeculatorCandidateStatus.EVALUATING
        )
        coordinator = SpeculatorCoordinator(store)
        evaluated = coordinator.evaluate(
            SpeculatorEvaluation(
                candidate_id=candidate.candidate_id,
                greedy_match_rate=1.0,
                mean_target_logprob_error=1e-5,
                structured_output_validity_delta=0.0,
                target_tokens_per_second_ratio=1.12,
                sample_count=1_024,
                sampling_regime_count=2,
                structured_output_sample_count=128,
                evaluation_protocol="speculator-parity/v1",
                dataset_digest="sha256:parity-corpus-v1",
                evaluation_seed=23,
                evaluator=RuntimeComponent(
                    name="rolloutplane-speculator-evaluator",
                    version="0.2.0",
                    digest="sha256:evaluator-0.2.0",
                ),
                evidence_artifact=ArtifactRef(
                    uri="s3://research/speculator/evaluation-2.json",
                    digest="sha256:evaluation-2",
                    media_type="application/json",
                ),
            )
        )
        assert evaluated.passed
        assert store.get_speculator_candidate(candidate.candidate_id).status == (
            SpeculatorCandidateStatus.READY
        )
        promotion = coordinator.promote(candidate.candidate_id, alias="production")
        assert promotion.bundle.bundle_id != original.bundle_id
        assert promotion.candidate.status == SpeculatorCandidateStatus.PROMOTED
        assert store.get_lease(active.lease_id).bundle_id == original.bundle_id
        after = store.acquire_lease(
            rollout_id="after-promotion",
            bundle_id_or_alias="production",
            worker_id="worker-1",
            ttl_seconds=60,
            run_id=run.run_id,
        )
        assert after.bundle_id == promotion.bundle.bundle_id


def test_speculator_alias_supports_repeated_refresh_and_detects_target_advance(
    bundle: InferenceBundle,
) -> None:
    with SQLiteStore() as store:
        run = store.update_run_status(
            store.register_run(training_run("repeated-refresh")).run_id,
            RunStatus.RUNNING,
        )
        target = store.register_bundle(
            bundle.model_copy(update={"bundle_id": None, "speculator": None})
        )
        assert target.bundle_id is not None
        store.promote_bundle("production", target.bundle_id)

        first = _ready_candidate(
            store,
            run_id=run.run_id,
            target=target,
            expected_alias_bundle_id=target.bundle_id,
            suffix="refresh-1",
        )
        first_promotion = store.promote_speculator_candidate(
            first.candidate_id, alias="production"
        )
        second = _ready_candidate(
            store,
            run_id=run.run_id,
            target=target,
            expected_alias_bundle_id=first_promotion.bundle.bundle_id or "",
            suffix="refresh-2",
        )
        second_promotion = store.promote_speculator_candidate(
            second.candidate_id, alias="production"
        )
        assert store.get_bundle("production") == second_promotion.bundle

        stale = _ready_candidate(
            store,
            run_id=run.run_id,
            target=target,
            expected_alias_bundle_id=second_promotion.bundle.bundle_id or "",
            suffix="stale",
        )
        advanced = store.register_bundle(
            target.model_copy(
                update={
                    "bundle_id": None,
                    "policy_step": 11,
                    "target": target.target.model_copy(
                        update={
                            "version": "step-11",
                            "digest": "sha256:target-step-11",
                        }
                    ),
                }
            )
        )
        store.promote_bundle(
            "production",
            advanced.bundle_id or "",
            expected_current_bundle_id=second_promotion.bundle.bundle_id,
        )
        with pytest.raises(ConflictError, match="stale"):
            store.promote_speculator_candidate(stale.candidate_id, alias="production")
        assert (
            store.get_speculator_candidate(stale.candidate_id).status
            == SpeculatorCandidateStatus.STALE
        )


def test_invalid_speculator_is_rejected_before_candidate_registration(
    bundle: InferenceBundle,
) -> None:
    with SQLiteStore() as store:
        run = store.update_run_status(
            store.register_run(training_run("invalid-speculator")).run_id,
            RunStatus.RUNNING,
        )
        target = store.register_bundle(
            bundle.model_copy(update={"bundle_id": None, "speculator": None})
        )
        with pytest.raises(ValueError, match="distribution-preserving"):
            store.register_speculator_candidate(
                SpeculatorCandidate(
                    run_id=run.run_id,
                    target_bundle_id=target.bundle_id or "",
                    expected_alias_bundle_id=target.bundle_id,
                    speculator=RuntimeComponent(
                        name="invalid-draft",
                        version="1",
                        digest="sha256:invalid-draft",
                        metadata={
                            "method": "dspark",
                            "num_speculative_tokens": 7,
                            "rejection_sample_method": "typical",
                        },
                    ),
                    trained_from_step=target.policy_step or 0,
                )
            )
