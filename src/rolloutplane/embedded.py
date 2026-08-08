"""Zero-network-overhead facade for colocated rollout producers."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from rolloutplane.models import (
    BundlePromotionPage,
    Checkpoint,
    CheckpointPage,
    EventPage,
    EventType,
    InferenceBundle,
    LeasePage,
    MetricPage,
    MetricRecord,
    RolloutEvent,
    RolloutLease,
    RunPage,
    RunStatus,
    SpeculatorCandidate,
    SpeculatorCandidatePage,
    SpeculatorCandidateStatus,
    SpeculatorEvaluation,
    SpeculatorEvaluationPage,
    SpeculatorPromotion,
    StoreStats,
    TrainingRun,
)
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

    def get_bundle(self, bundle_id_or_alias: str) -> InferenceBundle:
        return self.store.get_bundle(bundle_id_or_alias)

    def stats(self) -> StoreStats:
        return self.store.stats()

    def register_run(self, run: TrainingRun) -> TrainingRun:
        return self.store.register_run(run)

    def get_run(self, run_id: str) -> TrainingRun:
        return self.store.get_run(run_id)

    def update_run_status(self, run_id: str, status: RunStatus) -> TrainingRun:
        return self.store.update_run_status(run_id, status)

    def list_runs(
        self,
        *,
        status: RunStatus | None = None,
        limit: int = 100,
        cursor: str | None = None,
    ) -> RunPage:
        return self.store.list_runs_page(status=status, limit=limit, cursor=cursor)

    def register_checkpoint(self, checkpoint: Checkpoint) -> Checkpoint:
        return self.store.register_checkpoint(checkpoint)

    def get_checkpoint(self, checkpoint_id: str) -> Checkpoint:
        return self.store.get_checkpoint(checkpoint_id)

    def list_checkpoints(
        self, run_id: str, *, limit: int = 100, cursor: str | None = None
    ) -> CheckpointPage:
        return self.store.list_checkpoints_page(run_id, limit=limit, cursor=cursor)

    def promote_bundle(
        self,
        alias: str,
        bundle_id: str,
        *,
        expected_current_bundle_id: str | None = None,
    ) -> InferenceBundle:
        return self.store.promote_bundle(
            alias,
            bundle_id,
            expected_current_bundle_id=expected_current_bundle_id,
        )

    def acquire_lease(
        self,
        *,
        rollout_id: str,
        bundle_id_or_alias: str,
        worker_id: str,
        ttl_seconds: float = 3600,
        run_id: str | None = None,
        task_id: str | None = None,
        checkpoint_id: str | None = None,
        parent_rollout_id: str | None = None,
        attempt: int = 0,
        decision_chunk: int = 0,
        labels: dict[str, str] | None = None,
    ) -> RolloutLease:
        return self.store.acquire_lease(
            rollout_id=rollout_id,
            bundle_id_or_alias=bundle_id_or_alias,
            worker_id=worker_id,
            ttl_seconds=ttl_seconds,
            run_id=run_id,
            task_id=task_id,
            checkpoint_id=checkpoint_id,
            parent_rollout_id=parent_rollout_id,
            attempt=attempt,
            decision_chunk=decision_chunk,
            labels=labels,
        )

    def get_lease(self, lease_id: str) -> RolloutLease:
        return self.store.get_lease(lease_id)

    def list_leases(
        self,
        *,
        run_id: str | None = None,
        rollout_id: str | None = None,
        worker_id: str | None = None,
        limit: int = 1_000,
        cursor: str | None = None,
    ) -> LeasePage:
        return self.store.list_leases_page(
            run_id=run_id,
            rollout_id=rollout_id,
            worker_id=worker_id,
            limit=limit,
            cursor=cursor,
        )

    def renew_lease(self, lease_id: str, *, ttl_seconds: float = 3600) -> RolloutLease:
        return self.store.renew_lease(lease_id, ttl_seconds=ttl_seconds)

    def release_lease(self, lease_id: str) -> RolloutLease:
        return self.store.release_lease(lease_id)

    def append(self, event: RolloutEvent) -> int:
        return self.store.append_events([event])

    def append_many(self, events: Iterable[RolloutEvent]) -> int:
        return self.store.append_events(events)

    def list_events(
        self,
        *,
        rollout_id: str | None = None,
        event_type: EventType | None = None,
        limit: int = 1_000,
    ) -> list[RolloutEvent]:
        return self.store.list_events(
            rollout_id=rollout_id,
            event_type=event_type,
            limit=limit,
        )

    def list_events_page(
        self,
        *,
        run_id: str | None = None,
        rollout_id: str | None = None,
        event_type: EventType | None = None,
        bundle_id: str | None = None,
        worker_id: str | None = None,
        from_ns: int | None = None,
        to_ns: int | None = None,
        limit: int = 1_000,
        cursor: str | None = None,
    ) -> EventPage:
        return self.store.list_events_page(
            run_id=run_id,
            rollout_id=rollout_id,
            event_type=event_type,
            bundle_id=bundle_id,
            worker_id=worker_id,
            from_ns=from_ns,
            to_ns=to_ns,
            limit=limit,
            cursor=cursor,
        )

    def query_metrics(
        self,
        *,
        name: str | None = None,
        rollout_id: str | None = None,
        bundle_id: str | None = None,
        worker_id: str | None = None,
        limit: int = 10_000,
    ) -> list[MetricRecord]:
        page = self.store.query_metrics_page(
            name=name,
            rollout_id=rollout_id,
            bundle_id=bundle_id,
            worker_id=worker_id,
            limit=limit,
        )
        return list(page.items)

    def query_metrics_page(
        self,
        *,
        run_id: str | None = None,
        name: str | None = None,
        rollout_id: str | None = None,
        bundle_id: str | None = None,
        worker_id: str | None = None,
        from_ns: int | None = None,
        to_ns: int | None = None,
        limit: int = 10_000,
        cursor: str | None = None,
    ) -> MetricPage:
        return self.store.query_metrics_page(
            run_id=run_id,
            name=name,
            rollout_id=rollout_id,
            bundle_id=bundle_id,
            worker_id=worker_id,
            from_ns=from_ns,
            to_ns=to_ns,
            limit=limit,
            cursor=cursor,
        )

    def register_speculator_candidate(self, candidate: SpeculatorCandidate) -> SpeculatorCandidate:
        return self.store.register_speculator_candidate(candidate)

    def get_speculator_candidate(self, candidate_id: str) -> SpeculatorCandidate:
        return self.store.get_speculator_candidate(candidate_id)

    def update_speculator_candidate_status(
        self, candidate_id: str, status: SpeculatorCandidateStatus
    ) -> SpeculatorCandidate:
        return self.store.update_speculator_candidate_status(candidate_id, status)

    def list_speculator_candidates(
        self,
        run_id: str,
        *,
        status: SpeculatorCandidateStatus | None = None,
        limit: int = 100,
        cursor: str | None = None,
    ) -> SpeculatorCandidatePage:
        return self.store.list_speculator_candidates_page(
            run_id, status=status, limit=limit, cursor=cursor
        )

    def record_speculator_evaluation(
        self, evaluation: SpeculatorEvaluation
    ) -> SpeculatorEvaluation:
        return self.store.record_speculator_evaluation(evaluation)

    def list_speculator_evaluations(
        self, candidate_id: str, *, limit: int = 100, cursor: str | None = None
    ) -> SpeculatorEvaluationPage:
        return self.store.list_speculator_evaluations_page(candidate_id, limit=limit, cursor=cursor)

    def promote_speculator_candidate(self, candidate_id: str, *, alias: str) -> SpeculatorPromotion:
        return self.store.promote_speculator_candidate(candidate_id, alias=alias)

    def list_bundle_promotions(
        self,
        *,
        alias: str | None = None,
        bundle_id: str | None = None,
        limit: int = 1_000,
        cursor: str | None = None,
    ) -> BundlePromotionPage:
        return self.store.list_bundle_promotions_page(
            alias=alias,
            bundle_id=bundle_id,
            limit=limit,
            cursor=cursor,
        )
