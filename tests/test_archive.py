from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest

from rolloutplane.models import (
    ArtifactRef,
    EventType,
    InferenceBundle,
    MetricPoint,
    RolloutEvent,
    RunArchiveManifest,
    RunStatus,
    RuntimeComponent,
    SpeculatorCandidate,
    SpeculatorCandidateStatus,
    SpeculatorEvaluation,
    TrainingRun,
)
from rolloutplane.registry import SQLiteStore
from rolloutplane.telemetry import RunArchiveExporter, verify_run_archive


def test_run_archive_is_portable_and_digest_verified(
    bundle: InferenceBundle, tmp_path: Path
) -> None:
    with SQLiteStore(tmp_path / "state.db") as store:
        run = store.register_run(
            TrainingRun(
                name="archive",
                algorithm="grpo",
                model="Qwen3-4B",
                environment="factorio/repair-v1",
            )
        )
        run = store.update_run_status(run.run_id, RunStatus.RUNNING)
        registered = store.register_bundle(bundle)
        lease = store.acquire_lease(
            rollout_id="archive-rollout",
            bundle_id_or_alias=registered.bundle_id or "",
            worker_id="worker-1",
            ttl_seconds=60,
            run_id=run.run_id,
        )
        store.append_events(
            [
                RolloutEvent(
                    event_type=EventType.ROLLOUT_STARTED,
                    rollout_id=lease.rollout_id,
                    lease_id=lease.lease_id,
                    bundle_id=lease.bundle_id,
                    sequence=0,
                ),
                RolloutEvent(
                    event_type=EventType.REWARD_RECORDED,
                    rollout_id=lease.rollout_id,
                    lease_id=lease.lease_id,
                    bundle_id=lease.bundle_id,
                    sequence=1,
                    metrics=(MetricPoint(name="reward.total", value=0.75),),
                )
            ]
        )
        destination = tmp_path / "run.zip"
        manifest = RunArchiveExporter(store).export(run.run_id, destination)
        verified = verify_run_archive(destination)
        assert verified == manifest
        assert {entry.name for entry in manifest.files} >= {
            "run.jsonl",
            "events.jsonl",
            "metrics.jsonl",
            "bundles.jsonl",
        }
        assert store.stats().events == 2
        backup = store.backup(tmp_path / "backup.db")
        with SQLiteStore(backup) as restored:
            assert restored.stats().events == 2
            assert restored.get_run(run.run_id) == run


def test_archive_verifier_detects_tampering(
    bundle: InferenceBundle, tmp_path: Path
) -> None:
    with SQLiteStore() as store:
        run = store.register_run(
            TrainingRun(
                name="tamper",
                algorithm="eval",
                model="Qwen3-4B",
                environment="factorio/repair-v1",
            )
        )
        destination = tmp_path / "run.zip"
        RunArchiveExporter(store).export(run.run_id, destination)

    with zipfile.ZipFile(destination) as archive:
        contents = {name: archive.read(name) for name in archive.namelist()}
    contents["run.jsonl"] = b"tampered\n"
    corrupted = tmp_path / "corrupted.zip"
    with zipfile.ZipFile(corrupted, "w") as archive:
        for name, body in contents.items():
            archive.writestr(name, body)
    with pytest.raises(ValueError, match="(size|digest) mismatch"):
        verify_run_archive(corrupted)


def test_archive_verifier_rejects_manifest_only_and_bounded_members(
    tmp_path: Path,
) -> None:
    manifest_only = tmp_path / "manifest-only.zip"
    manifest = RunArchiveManifest(
        run_id="run-empty",
        producer_version="0.2.0",
        database_schema_version=3,
        exported_at_ns=1,
        cutoff_ns=1,
        files=(),
    )
    with zipfile.ZipFile(manifest_only, "w") as archive:
        archive.writestr("manifest.json", manifest.model_dump_json())
    with pytest.raises(ValueError, match="required run evidence"):
        verify_run_archive(manifest_only)

    oversized = tmp_path / "oversized.zip"
    with zipfile.ZipFile(oversized, "w") as archive:
        archive.writestr("manifest.json", b"{}")
        for name in (
            "run.jsonl",
            "leases.jsonl",
            "checkpoints.jsonl",
            "speculator_candidates.jsonl",
            "speculator_evaluations.jsonl",
            "events.jsonl",
            "metrics.jsonl",
            "bundle_promotions.jsonl",
            "bundles.jsonl",
        ):
            archive.writestr(name, b"x" * 32)
    with pytest.raises(ValueError, match="member exceeds configured limit"):
        verify_run_archive(oversized, max_member_bytes=16)


def test_archive_closes_over_cross_run_speculator_evidence(
    bundle: InferenceBundle,
    tmp_path: Path,
) -> None:
    with SQLiteStore() as store:
        source_run = store.update_run_status(
            store.register_run(
                TrainingRun(
                    name="speculator-source",
                    algorithm="distill",
                    model="Qwen3-4B",
                    environment="factorio/repair-v1",
                )
            ).run_id,
            RunStatus.RUNNING,
        )
        consumer_run = store.update_run_status(
            store.register_run(
                TrainingRun(
                    name="speculator-consumer",
                    algorithm="grpo",
                    model="Qwen3-4B",
                    environment="factorio/repair-v1",
                )
            ).run_id,
            RunStatus.RUNNING,
        )
        target = store.register_bundle(
            bundle.model_copy(update={"bundle_id": None, "speculator": None})
        )
        store.promote_bundle("production", target.bundle_id or "")
        candidate = store.register_speculator_candidate(
            SpeculatorCandidate(
                run_id=source_run.run_id,
                target_bundle_id=target.bundle_id or "",
                expected_alias_bundle_id=target.bundle_id,
                speculator=RuntimeComponent(
                    name="cross-run-dspark",
                    version="1",
                    digest="sha256:cross-run-dspark-1",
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
        evaluation = store.record_speculator_evaluation(
            SpeculatorEvaluation(
                candidate_id=candidate.candidate_id,
                greedy_match_rate=1.0,
                mean_target_logprob_error=1e-5,
                structured_output_validity_delta=0.0,
                target_tokens_per_second_ratio=1.2,
                sample_count=512,
                sampling_regime_count=2,
                structured_output_sample_count=64,
                evaluation_protocol="speculator-parity/v1",
                dataset_digest="sha256:cross-run-parity",
                evaluation_seed=7,
                evaluator=RuntimeComponent(
                    name="rolloutplane-evaluator",
                    version="0.2.0",
                    digest="sha256:rolloutplane-evaluator-0.2.0",
                ),
                evidence_artifact=ArtifactRef(
                    uri="memory://cross-run-evidence",
                    digest="sha256:cross-run-evidence",
                ),
            )
        )
        promoted = store.promote_speculator_candidate(
            candidate.candidate_id, alias="production"
        )
        lease = store.acquire_lease(
            rollout_id="consumer-rollout",
            bundle_id_or_alias=promoted.bundle.bundle_id or "",
            worker_id="worker-1",
            ttl_seconds=30,
            run_id=consumer_run.run_id,
        )
        store.append_events(
            [
                RolloutEvent(
                    event_type=EventType.ROLLOUT_STARTED,
                    lease_id=lease.lease_id,
                    sequence=0,
                )
            ]
        )
        destination = tmp_path / "consumer.zip"
        RunArchiveExporter(store).export(consumer_run.run_id, destination)

    verify_run_archive(destination)
    with zipfile.ZipFile(destination) as archive:
        candidates = [
            json.loads(line)
            for line in archive.read("speculator_candidates.jsonl").splitlines()
        ]
        evaluations = [
            json.loads(line)
            for line in archive.read("speculator_evaluations.jsonl").splitlines()
        ]
    assert {row["candidate_id"] for row in candidates} == {candidate.candidate_id}
    assert {row["evaluation_id"] for row in evaluations} == {evaluation.evaluation_id}


def test_snapshot_excludes_commit_after_established_boundary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    database = tmp_path / "source.db"
    snapshot_path = tmp_path / "snapshot.db"
    with SQLiteStore(database) as store, SQLiteStore(database) as writer:
        first = store.register_run(
            TrainingRun(name="first", algorithm="eval", model="m", environment="e")
        )
        original_backup = store._backup_locked  # noqa: SLF001 - boundary injection

        def interleaved_backup(destination: Path) -> None:
            writer.register_run(
                TrainingRun(name="later", algorithm="eval", model="m", environment="e")
            )
            original_backup(destination)

        monkeypatch.setattr(store, "_backup_locked", interleaved_backup)
        store.snapshot(snapshot_path)
        assert len(store.list_runs_page().items) == 2

    with SQLiteStore(snapshot_path) as snapshot:
        assert [run.run_id for run in snapshot.list_runs_page().items] == [first.run_id]
