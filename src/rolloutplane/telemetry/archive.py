"""Portable, snapshot-consistent, digest-verified run evidence archives."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
import time
import uuid
import zipfile
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any, Protocol, TypeVar

from pydantic import BaseModel

from rolloutplane import __version__
from rolloutplane.models import (
    ArchiveEntry,
    BundlePromotion,
    Checkpoint,
    EventType,
    InferenceBundle,
    MetricRecord,
    RolloutEvent,
    RolloutLease,
    RunArchiveManifest,
    SpeculatorCandidate,
    SpeculatorEvaluation,
    TrainingRun,
)
from rolloutplane.registry import SQLiteStore
from rolloutplane.registry.sqlite import DATABASE_SCHEMA_VERSION

REQUIRED_ARCHIVE_DATA_FILES = frozenset(
    {
        "run.jsonl",
        "leases.jsonl",
        "checkpoints.jsonl",
        "speculator_candidates.jsonl",
        "speculator_evaluations.jsonl",
        "events.jsonl",
        "metrics.jsonl",
        "bundle_promotions.jsonl",
        "bundles.jsonl",
    }
)
DEFAULT_MAX_MANIFEST_BYTES = 1 * 1024 * 1024
DEFAULT_MAX_MEMBER_BYTES = 256 * 1024 * 1024
DEFAULT_MAX_TOTAL_UNCOMPRESSED_BYTES = 1 * 1024 * 1024 * 1024
DEFAULT_MAX_RECORD_BYTES = 16 * 1024 * 1024

_ROLLOUT_EVENT_TYPES = frozenset(
    {
        EventType.ROLLOUT_STARTED,
        EventType.TURN_COMPLETED,
        EventType.INFERENCE_COMPLETED,
        EventType.ENVIRONMENT_COMPLETED,
        EventType.REWARD_RECORDED,
        EventType.TERMINATION_RECORDED,
        EventType.ROLLOUT_COMPLETED,
        EventType.ROLLOUT_FAILED,
    }
)


def _canonical_line(value: Any) -> bytes:
    if hasattr(value, "model_dump"):
        value = value.model_dump(mode="json")
    return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()


def _write_jsonl(path: Path, values: Iterable[Any]) -> ArchiveEntry:
    digest = hashlib.sha256()
    records = 0
    with path.open("wb") as stream:
        for value in values:
            line = _canonical_line(value)
            stream.write(line)
            digest.update(line)
            records += 1
        stream.flush()
        os.fsync(stream.fileno())
    return ArchiveEntry(
        name=path.name,
        digest=f"sha256:{digest.hexdigest()}",
        size_bytes=path.stat().st_size,
        records=records,
    )


ItemT = TypeVar("ItemT")


class _Page(Protocol[ItemT]):
    items: tuple[ItemT, ...]
    next_cursor: str | None


def _paged(fetch: Callable[[str | None], _Page[ItemT]]) -> Iterator[ItemT]:
    cursor = None
    while True:
        page = fetch(cursor)
        yield from page.items
        if page.next_cursor is None:
            return
        cursor = page.next_cursor


class RunArchiveExporter:
    def __init__(self, store: SQLiteStore) -> None:
        self.store = store

    def export(
        self,
        run_id: str,
        destination: str | Path,
        *,
        overwrite: bool = False,
    ) -> RunArchiveManifest:
        destination = Path(destination)
        self.store.validate_external_destination(destination)
        if destination.exists() and not overwrite:
            raise FileExistsError(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)

        with tempfile.TemporaryDirectory(prefix="rolloutplane-export-") as temporary:
            root = Path(temporary)
            snapshot_path, cutoff_ns = self.store.snapshot(root / "snapshot.db")
            with SQLiteStore(snapshot_path) as snapshot:
                manifest = self._materialize(snapshot, root, run_id, cutoff_ns)

            manifest_path = root / "manifest.json"
            manifest_path.write_text(
                json.dumps(manifest.model_dump(mode="json"), sort_keys=True, indent=2) + "\n",
                encoding="utf-8",
                newline="\n",
            )
            temporary_archive = destination.with_name(
                f".{destination.name}.{os.getpid()}.{threading.get_ident()}."
                f"{uuid.uuid4().hex}.tmp"
            )
            try:
                with zipfile.ZipFile(
                    temporary_archive,
                    "w",
                    compression=zipfile.ZIP_DEFLATED,
                    compresslevel=6,
                ) as archive:
                    for entry in manifest.files:
                        archive.write(root / entry.name, arcname=entry.name)
                    archive.write(manifest_path, arcname="manifest.json")
                # Windows requires a writable descriptor for FlushFileBuffers,
                # which is what os.fsync delegates to here.
                with temporary_archive.open("r+b") as stream:
                    os.fsync(stream.fileno())
                os.replace(temporary_archive, destination)
            except BaseException:
                temporary_archive.unlink(missing_ok=True)
                raise
        return manifest

    def _materialize(
        self,
        store: SQLiteStore,
        root: Path,
        run_id: str,
        cutoff_ns: int,
    ) -> RunArchiveManifest:
        integrity = store.integrity_check()
        if integrity != "ok":
            raise RuntimeError(f"snapshot integrity check failed: {integrity}")
        run = store.get_run(run_id)
        bundle_ids: set[str] = set()

        leases = list(
            _paged(
                lambda cursor: store.list_leases_page(
                    run_id=run_id,
                    limit=10_000,
                    cursor=cursor,
                    as_of_ns=cutoff_ns,
                )
            )
        )
        bundle_ids.update(lease.bundle_id for lease in leases)

        checkpoints = list(
            _paged(
                lambda cursor: store.list_checkpoints_page(
                    run_id, limit=1_000, cursor=cursor
                )
            )
        )
        bundle_ids.update(
            checkpoint.bundle_id
            for checkpoint in checkpoints
            if checkpoint.bundle_id is not None
        )

        run_candidates = list(
            _paged(
                lambda cursor: store.list_speculator_candidates_page(
                    run_id, limit=1_000, cursor=cursor
                )
            )
        )
        candidates_by_id = {
            candidate.candidate_id: candidate for candidate in run_candidates
        }

        def events() -> Iterator[RolloutEvent]:
            for event in _paged(
                lambda cursor: store.list_events_page(
                    run_id=run_id,
                    limit=10_000,
                    cursor=cursor,
                )
            ):
                if event.bundle_id is not None:
                    bundle_ids.add(event.bundle_id)
                yield event

        # Run-sized streams are written once and never retained in memory.
        event_entry = _write_jsonl(root / "events.jsonl", events())
        metric_entry = _write_jsonl(
            root / "metrics.jsonl",
            _paged(
                lambda cursor: store.query_metrics_page(
                    run_id=run_id,
                    limit=10_000,
                    cursor=cursor,
                )
            ),
        )

        all_promotions = list(
            _paged(
                lambda cursor: store.list_bundle_promotions_page(
                    limit=10_000, cursor=cursor
                )
            )
        )
        promotions_by_id: dict[int, BundlePromotion] = {}

        # A run can consume a speculator promoted by another run. Close over
        # every referenced promotion, candidate, candidate parent, and target
        # bundle so the resulting archive contains the complete evidence chain.
        changed = True
        while changed:
            changed = False
            for candidate in list(candidates_by_id.values()):
                if candidate.target_bundle_id not in bundle_ids:
                    bundle_ids.add(candidate.target_bundle_id)
                    changed = True
                if (
                    candidate.expected_alias_bundle_id
                    and candidate.expected_alias_bundle_id not in bundle_ids
                ):
                    bundle_ids.add(candidate.expected_alias_bundle_id)
                    changed = True
                if (
                    candidate.parent_candidate_id
                    and candidate.parent_candidate_id not in candidates_by_id
                ):
                    parent = store.get_speculator_candidate(candidate.parent_candidate_id)
                    candidates_by_id[parent.candidate_id] = parent
                    changed = True
            for promotion in all_promotions:
                if promotion.promotion_id in promotions_by_id:
                    continue
                if (
                    promotion.bundle_id not in bundle_ids
                    and promotion.candidate_id not in candidates_by_id
                ):
                    continue
                promotions_by_id[promotion.promotion_id] = promotion
                bundle_ids.add(promotion.bundle_id)
                if (
                    promotion.candidate_id
                    and promotion.candidate_id not in candidates_by_id
                ):
                    candidate = store.get_speculator_candidate(promotion.candidate_id)
                    candidates_by_id[candidate.candidate_id] = candidate
                changed = True

        candidates = sorted(
            candidates_by_id.values(),
            key=lambda candidate: (candidate.created_at_ns, candidate.candidate_id),
        )
        evaluations_by_id: dict[str, SpeculatorEvaluation] = {}
        for candidate in candidates:

            def fetch_evaluations(
                cursor: str | None,
                *,
                candidate_id: str = candidate.candidate_id,
            ) -> _Page[SpeculatorEvaluation]:
                return store.list_speculator_evaluations_page(
                    candidate_id, limit=1_000, cursor=cursor
                )

            for evaluation in _paged(fetch_evaluations):
                evaluations_by_id[evaluation.evaluation_id] = evaluation

        evaluations = sorted(
            evaluations_by_id.values(),
            key=lambda evaluation: (evaluation.evaluated_at_ns, evaluation.evaluation_id),
        )
        promotions = sorted(
            promotions_by_id.values(), key=lambda promotion: promotion.promotion_id
        )
        bundles = [store.get_bundle(bundle_id) for bundle_id in sorted(bundle_ids)]
        entries = [
            _write_jsonl(root / "run.jsonl", [run]),
            _write_jsonl(root / "leases.jsonl", leases),
            _write_jsonl(root / "checkpoints.jsonl", checkpoints),
            _write_jsonl(root / "speculator_candidates.jsonl", candidates),
            _write_jsonl(root / "speculator_evaluations.jsonl", evaluations),
            event_entry,
            metric_entry,
            _write_jsonl(root / "bundle_promotions.jsonl", promotions),
            _write_jsonl(root / "bundles.jsonl", bundles),
        ]
        return RunArchiveManifest(
            run_id=run_id,
            producer_version=__version__,
            database_schema_version=DATABASE_SCHEMA_VERSION,
            exported_at_ns=time.time_ns(),
            cutoff_ns=cutoff_ns,
            files=tuple(sorted(entries, key=lambda entry: entry.name)),
        )


ModelT = TypeVar("ModelT", bound=BaseModel)


def _positive_limit(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _read_bounded_member(
    archive: zipfile.ZipFile,
    info: zipfile.ZipInfo,
    *,
    limit: int,
) -> bytes:
    chunks: list[bytes] = []
    consumed = 0
    with archive.open(info, "r") as stream:
        while True:
            chunk = stream.read(min(64 * 1024, limit - consumed + 1))
            if not chunk:
                break
            consumed += len(chunk)
            if consumed > limit:
                raise ValueError(f"archive member exceeds configured limit: {info.filename}")
            chunks.append(chunk)
    if consumed != info.file_size:
        raise ValueError(f"archive size changed while reading {info.filename}")
    return b"".join(chunks)


def _verify_jsonl_member(
    archive: zipfile.ZipFile,
    info: zipfile.ZipInfo,
    entry: ArchiveEntry,
    model: type[ModelT],
    *,
    max_record_bytes: int,
    on_record: Callable[[ModelT], None] | None = None,
    collect: bool = True,
) -> list[ModelT]:
    digest = hashlib.sha256()
    records: list[ModelT] = []
    record_count = 0
    consumed = 0
    with archive.open(info, "r") as stream:
        while True:
            line = stream.readline(max_record_bytes + 1)
            if not line:
                break
            consumed += len(line)
            if consumed > entry.size_bytes:
                raise ValueError(f"archive member exceeds declared size: {entry.name}")
            if len(line) > max_record_bytes:
                raise ValueError(f"archive JSONL record exceeds configured limit: {entry.name}")
            digest.update(line)
            if not line.strip():
                raise ValueError(f"archive contains a blank JSONL record: {entry.name}")
            value = model.model_validate_json(line)
            record_count += 1
            if on_record is not None:
                on_record(value)
            if collect:
                records.append(value)
    if consumed != entry.size_bytes or consumed != info.file_size:
        raise ValueError(f"archive size mismatch for {entry.name}")
    actual = f"sha256:{digest.hexdigest()}"
    if actual != entry.digest:
        raise ValueError(f"archive digest mismatch for {entry.name}")
    if record_count != entry.records:
        raise ValueError(f"archive record count mismatch for {entry.name}")
    return records


def _assert_unique(values: Iterable[object], label: str) -> None:
    seen: set[object] = set()
    for value in values:
        if value in seen:
            raise ValueError(f"archive contains duplicate {label}: {value}")
        seen.add(value)


def _required_id(value: str | None, label: str) -> str:
    if value is None:
        raise ValueError(f"archive {label} is missing its content-addressed id")
    return value


def _verify_archive_relationships(
    manifest: RunArchiveManifest,
    runs: list[TrainingRun],
    leases: list[RolloutLease],
    checkpoints: list[Checkpoint],
    candidates: list[SpeculatorCandidate],
    evaluations: list[SpeculatorEvaluation],
    events: list[RolloutEvent],
    metrics: list[MetricRecord],
    promotions: list[BundlePromotion],
    bundles: list[InferenceBundle],
) -> None:
    if len(runs) != 1:
        raise ValueError("archive must contain exactly one manifest run")
    run = runs[0]
    if run.run_id != manifest.run_id:
        raise ValueError("archive run does not match manifest run_id")

    bundle_ids = [_required_id(bundle.bundle_id, "bundle") for bundle in bundles]
    checkpoint_ids = [
        _required_id(checkpoint.checkpoint_id, "checkpoint") for checkpoint in checkpoints
    ]
    _assert_unique(bundle_ids, "bundle_id")
    _assert_unique(checkpoint_ids, "checkpoint_id")
    _assert_unique((lease.lease_id for lease in leases), "lease_id")
    _assert_unique((lease.rollout_id for lease in leases), "rollout_id")
    _assert_unique((candidate.candidate_id for candidate in candidates), "candidate_id")
    _assert_unique((evaluation.evaluation_id for evaluation in evaluations), "evaluation_id")
    _assert_unique((event.event_id for event in events), "event_id")
    _assert_unique((promotion.promotion_id for promotion in promotions), "promotion_id")

    bundles_by_id = dict(zip(bundle_ids, bundles, strict=True))
    checkpoints_by_id = dict(zip(checkpoint_ids, checkpoints, strict=True))
    leases_by_id = {lease.lease_id: lease for lease in leases}
    leases_by_rollout = {lease.rollout_id: lease for lease in leases}
    candidates_by_id = {candidate.candidate_id: candidate for candidate in candidates}
    events_by_id = {event.event_id: event for event in events}

    for checkpoint in checkpoints:
        if checkpoint.run_id != manifest.run_id:
            raise ValueError("archive checkpoint belongs to a different run")
        if checkpoint.bundle_id and checkpoint.bundle_id not in bundles_by_id:
            raise ValueError("archive checkpoint references a missing bundle")
        if checkpoint.parent_checkpoint_id:
            checkpoint_parent = checkpoints_by_id.get(checkpoint.parent_checkpoint_id)
            if checkpoint_parent is None:
                raise ValueError("archive checkpoint references a missing parent")
            if (
                checkpoint_parent.run_id != checkpoint.run_id
                or checkpoint_parent.step >= checkpoint.step
            ):
                raise ValueError("archive checkpoint parent lineage is inconsistent")

    for lease in leases:
        if lease.run_id != manifest.run_id:
            raise ValueError("archive lease belongs to a different run")
        if lease.bundle_id not in bundles_by_id:
            raise ValueError("archive lease references a missing bundle")
        if lease.checkpoint_id:
            lease_checkpoint = checkpoints_by_id.get(lease.checkpoint_id)
            if lease_checkpoint is None:
                raise ValueError("archive lease references a missing checkpoint")
            if lease_checkpoint.run_id != lease.run_id:
                raise ValueError("archive lease/checkpoint run lineage is inconsistent")
        if lease.parent_rollout_id:
            parent_lease = leases_by_rollout.get(lease.parent_rollout_id)
            if parent_lease is None:
                raise ValueError("archive lease references a missing parent rollout")
            if (
                parent_lease.run_id != lease.run_id
                or parent_lease.decision_chunk >= lease.decision_chunk
            ):
                raise ValueError("archive parent rollout lineage is inconsistent")

    candidate_referrers = {
        candidate.parent_candidate_id
        for candidate in candidates
        if candidate.parent_candidate_id is not None
    } | {
        promotion.candidate_id
        for promotion in promotions
        if promotion.candidate_id is not None
    }
    for candidate in candidates:
        if candidate.target_bundle_id not in bundles_by_id:
            raise ValueError("archive candidate references a missing target bundle")
        target_bundle = bundles_by_id[candidate.target_bundle_id]
        if target_bundle.speculator is not None:
            raise ValueError("archive candidate target bundle is not target-only")
        if (
            candidate.expected_alias_bundle_id is None
            or candidate.expected_alias_bundle_id not in bundles_by_id
        ):
            raise ValueError("archive candidate references a missing expected alias bundle")
        expected_alias_bundle = bundles_by_id[candidate.expected_alias_bundle_id]
        if not SQLiteStore._same_base_bundle(target_bundle, expected_alias_bundle):
            raise ValueError("archive candidate expected alias carries a different policy")
        if candidate.trained_from_step != target_bundle.policy_step:
            raise ValueError("archive candidate policy step is inconsistent")
        if (
            candidate.run_id != manifest.run_id
            and candidate.candidate_id not in candidate_referrers
        ):
            raise ValueError("archive contains unrelated external candidate evidence")
        if candidate.parent_candidate_id:
            candidate_parent = candidates_by_id.get(candidate.parent_candidate_id)
            if candidate_parent is None:
                raise ValueError("archive candidate references a missing parent")
            if (
                candidate_parent.run_id != candidate.run_id
                or candidate_parent.target_bundle_id != candidate.target_bundle_id
            ):
                raise ValueError("archive candidate parent lineage is inconsistent")

    for evaluation in evaluations:
        if evaluation.candidate_id not in candidates_by_id:
            raise ValueError("archive evaluation references a missing candidate")

    for promotion in promotions:
        promoted_bundle = bundles_by_id.get(promotion.bundle_id)
        if promoted_bundle is None:
            raise ValueError("archive promotion references a missing bundle")
        if promotion.candidate_id is None:
            continue
        promotion_candidate = candidates_by_id.get(promotion.candidate_id)
        if promotion_candidate is None:
            raise ValueError("archive promotion references a missing candidate")
        target_bundle = bundles_by_id[promotion_candidate.target_bundle_id]
        if (
            promoted_bundle.speculator != promotion_candidate.speculator
            or promoted_bundle.target != target_bundle.target
            or promoted_bundle.tokenizer != target_bundle.tokenizer
            or promoted_bundle.engine != target_bundle.engine
            or promoted_bundle.sampling != target_bundle.sampling
            or promoted_bundle.policy_step != target_bundle.policy_step
            or promoted_bundle.environment_contract != target_bundle.environment_contract
            or promoted_bundle.reward_contract != target_bundle.reward_contract
        ):
            raise ValueError("archive promotion bundle does not match candidate evidence")

    sequence_keys = [
        (event.rollout_id, event.sequence)
        for event in events
        if event.rollout_id is not None and event.sequence is not None
    ]
    _assert_unique(sequence_keys, "rollout sequence")
    for event in events:
        if event.run_id != manifest.run_id:
            raise ValueError("archive event belongs to a different run")
        if event.bundle_id and event.bundle_id not in bundles_by_id:
            raise ValueError("archive event references a missing bundle")
        if event.lease_id:
            event_lease = leases_by_id.get(event.lease_id)
            if event_lease is None:
                raise ValueError("archive event references a missing lease")
            if (
                event.rollout_id != event_lease.rollout_id
                or event.run_id != event_lease.run_id
                or event.bundle_id != event_lease.bundle_id
                or event.worker_id != event_lease.worker_id
            ):
                raise ValueError("archive event identity does not match its lease")
        elif (
            event.event_type in _ROLLOUT_EVENT_TYPES
            or event.rollout_id is not None
            or event.worker_id is not None
            or event.sequence is not None
            or event.inference is not None
        ):
            raise ValueError("archive rollout-scoped event has no lease")
        if event.inference is not None:
            if event.bundle_id is None:
                raise ValueError("archive inference event has no bundle")
            bundle = bundles_by_id[event.bundle_id]
            expected_speculator = bundle.speculator.digest if bundle.speculator else None
            if (
                event.inference.target_digest != bundle.target.digest
                or event.inference.tokenizer_digest != bundle.tokenizer.digest
                or event.inference.engine_digest != bundle.engine.digest
                or event.inference.speculator_digest != expected_speculator
                or event.inference.sampling != bundle.sampling
                or event.inference.policy_step != bundle.policy_step
            ):
                raise ValueError("archive inference attestation does not match its bundle")

    rollout_histories: dict[str, list[RolloutEvent]] = {}
    for event in events:
        if event.event_type in _ROLLOUT_EVENT_TYPES:
            assert event.rollout_id is not None
            rollout_histories.setdefault(event.rollout_id, []).append(event)
    terminal_types = {EventType.ROLLOUT_COMPLETED, EventType.ROLLOUT_FAILED}
    for rollout_id, history in rollout_histories.items():
        if any(event.sequence is None for event in history):
            raise ValueError(f"archive rollout has an unsequenced event: {rollout_id}")
        ordered = sorted(history, key=lambda event: int(event.sequence or 0))
        if [event.sequence for event in ordered] != list(range(len(ordered))):
            raise ValueError(f"archive rollout sequence is not contiguous: {rollout_id}")
        if ordered[0].event_type != EventType.ROLLOUT_STARTED:
            raise ValueError(f"archive rollout does not begin with start: {rollout_id}")
        terminals = [
            index
            for index, event in enumerate(ordered)
            if event.event_type in terminal_types
        ]
        if len(terminals) > 1 or (terminals and terminals[0] != len(ordered) - 1):
            raise ValueError(f"archive rollout terminal lifecycle is invalid: {rollout_id}")

    expected_metrics = {
        (event.event_id, ordinal): (event, metric)
        for event in events
        for ordinal, metric in enumerate(event.metrics)
    }
    observed_metrics: dict[tuple[str, int], MetricRecord] = {}
    for metric_record in metrics:
        if metric_record.run_id != manifest.run_id:
            raise ValueError("archive metric belongs to a different run")
        if metric_record.bundle_id and metric_record.bundle_id not in bundles_by_id:
            raise ValueError("archive metric references a missing bundle")
        if metric_record.event_id is None or metric_record.ordinal is None:
            raise ValueError("archive metric has no source event identity")
        key = (metric_record.event_id, metric_record.ordinal)
        if key in observed_metrics:
            raise ValueError(f"archive contains duplicate metric identity: {key}")
        observed_metrics[key] = metric_record
        expected = expected_metrics.get(key)
        if expected is None:
            raise ValueError("archive metric references a missing event or ordinal")
        event, metric = expected
        if (
            metric_record.occurred_at_ns != event.occurred_at_ns
            or metric_record.run_id != event.run_id
            or metric_record.rollout_id != event.rollout_id
            or metric_record.bundle_id != event.bundle_id
            or metric_record.worker_id != event.worker_id
            or metric_record.metric != metric
        ):
            raise ValueError("archive metric does not match its source event")
    if set(observed_metrics) != set(expected_metrics):
        raise ValueError("archive metric/event coverage is incomplete")

    # Keep the lookup live through all checks and make missing event references
    # explicit rather than relying only on the expected-metric map.
    if any(event_id not in events_by_id for event_id, _ in observed_metrics):
        raise ValueError("archive metric references a missing event")


def verify_run_archive(
    archive_path: str | Path,
    *,
    max_manifest_bytes: int = DEFAULT_MAX_MANIFEST_BYTES,
    max_member_bytes: int = DEFAULT_MAX_MEMBER_BYTES,
    max_total_uncompressed_bytes: int = DEFAULT_MAX_TOTAL_UNCOMPRESSED_BYTES,
    max_record_bytes: int = DEFAULT_MAX_RECORD_BYTES,
) -> RunArchiveManifest:
    max_manifest_bytes = _positive_limit("max_manifest_bytes", max_manifest_bytes)
    max_member_bytes = _positive_limit("max_member_bytes", max_member_bytes)
    max_total_uncompressed_bytes = _positive_limit(
        "max_total_uncompressed_bytes", max_total_uncompressed_bytes
    )
    max_record_bytes = _positive_limit("max_record_bytes", max_record_bytes)

    with zipfile.ZipFile(archive_path) as archive:
        infos = archive.infolist()
        listed = [info.filename for info in infos]
        names = set(listed)
        if len(names) != len(listed):
            raise ValueError("archive contains duplicate paths")
        required_names = REQUIRED_ARCHIVE_DATA_FILES | {"manifest.json"}
        if names != required_names:
            raise ValueError("archive does not contain the required run evidence file set")
        if any(Path(name).name != name for name in names):
            raise ValueError("archive contains an unsafe path")

        infos_by_name = {info.filename: info for info in infos}
        total_size = 0
        for info in infos:
            if info.flag_bits & 0x1:
                raise ValueError("archive contains an encrypted member")
            if info.file_size > max_member_bytes:
                raise ValueError(f"archive member exceeds configured limit: {info.filename}")
            total_size += info.file_size
            if total_size > max_total_uncompressed_bytes:
                raise ValueError("archive exceeds configured aggregate uncompressed limit")
        manifest_info = infos_by_name["manifest.json"]
        if manifest_info.file_size > max_manifest_bytes:
            raise ValueError("archive manifest exceeds configured limit")

        manifest_body = _read_bounded_member(
            archive, manifest_info, limit=max_manifest_bytes
        )
        manifest = RunArchiveManifest.model_validate_json(manifest_body)
        if manifest.database_schema_version > DATABASE_SCHEMA_VERSION:
            raise ValueError("archive database schema is newer than this verifier")
        manifest_names = [entry.name for entry in manifest.files]
        _assert_unique(manifest_names, "manifest file entry")
        if set(manifest_names) != REQUIRED_ARCHIVE_DATA_FILES:
            raise ValueError("archive manifest does not list the required evidence file set")
        if names != set(manifest_names) | {"manifest.json"}:
            raise ValueError("archive file set does not match its manifest")
        entries = {entry.name: entry for entry in manifest.files}
        for entry in manifest.files:
            info = infos_by_name[entry.name]
            if info.file_size != entry.size_bytes:
                raise ValueError(f"archive size mismatch for {entry.name}")

        runs = _verify_jsonl_member(
            archive,
            infos_by_name["run.jsonl"],
            entries["run.jsonl"],
            TrainingRun,
            max_record_bytes=max_record_bytes,
        )
        leases = _verify_jsonl_member(
            archive,
            infos_by_name["leases.jsonl"],
            entries["leases.jsonl"],
            RolloutLease,
            max_record_bytes=max_record_bytes,
        )
        checkpoints = _verify_jsonl_member(
            archive,
            infos_by_name["checkpoints.jsonl"],
            entries["checkpoints.jsonl"],
            Checkpoint,
            max_record_bytes=max_record_bytes,
        )
        candidates = _verify_jsonl_member(
            archive,
            infos_by_name["speculator_candidates.jsonl"],
            entries["speculator_candidates.jsonl"],
            SpeculatorCandidate,
            max_record_bytes=max_record_bytes,
        )
        evaluations = _verify_jsonl_member(
            archive,
            infos_by_name["speculator_evaluations.jsonl"],
            entries["speculator_evaluations.jsonl"],
            SpeculatorEvaluation,
            max_record_bytes=max_record_bytes,
        )
        promotions = _verify_jsonl_member(
            archive,
            infos_by_name["bundle_promotions.jsonl"],
            entries["bundle_promotions.jsonl"],
            BundlePromotion,
            max_record_bytes=max_record_bytes,
        )
        bundles = _verify_jsonl_member(
            archive,
            infos_by_name["bundles.jsonl"],
            entries["bundles.jsonl"],
            InferenceBundle,
            max_record_bytes=max_record_bytes,
        )
        _verify_archive_relationships(
            manifest,
            runs,
            leases,
            checkpoints,
            candidates,
            evaluations,
            [],
            [],
            promotions,
            bundles,
        )

        bundles_by_id = {
            _required_id(bundle.bundle_id, "bundle"): bundle for bundle in bundles
        }
        leases_by_id = {lease.lease_id: lease for lease in leases}
        seen_event_ids: set[str] = set()
        rollout_next_sequence: dict[str, int] = {}
        closed_rollouts: set[str] = set()
        expected_metrics: dict[tuple[str, int], tuple[object, ...]] = {}
        terminal_types = {EventType.ROLLOUT_COMPLETED, EventType.ROLLOUT_FAILED}

        def verify_event(event: RolloutEvent) -> None:
            if event.event_id in seen_event_ids:
                raise ValueError(f"archive contains duplicate event_id: {event.event_id}")
            seen_event_ids.add(event.event_id)
            if event.run_id != manifest.run_id:
                raise ValueError("archive event belongs to a different run")
            if event.bundle_id and event.bundle_id not in bundles_by_id:
                raise ValueError("archive event references a missing bundle")
            if event.lease_id:
                lease = leases_by_id.get(event.lease_id)
                if lease is None:
                    raise ValueError("archive event references a missing lease")
                if (
                    event.rollout_id != lease.rollout_id
                    or event.run_id != lease.run_id
                    or event.bundle_id != lease.bundle_id
                    or event.worker_id != lease.worker_id
                ):
                    raise ValueError("archive event identity does not match its lease")
                if event.sequence is None:
                    raise ValueError("archive rollout event has no sequence")
                expected_sequence = rollout_next_sequence.get(lease.rollout_id, 0)
                if event.sequence != expected_sequence:
                    raise ValueError(
                        f"archive rollout sequence is not contiguous: {lease.rollout_id}"
                    )
                if lease.rollout_id in closed_rollouts:
                    raise ValueError(
                        f"archive rollout has evidence after terminal: {lease.rollout_id}"
                    )
                if expected_sequence == 0 and event.event_type != EventType.ROLLOUT_STARTED:
                    raise ValueError(
                        f"archive rollout does not begin with start: {lease.rollout_id}"
                    )
                if expected_sequence > 0 and event.event_type == EventType.ROLLOUT_STARTED:
                    raise ValueError("archive rollout contains multiple start events")
                rollout_next_sequence[lease.rollout_id] = expected_sequence + 1
                if event.event_type in terminal_types:
                    closed_rollouts.add(lease.rollout_id)
            elif (
                event.event_type in _ROLLOUT_EVENT_TYPES
                or event.rollout_id is not None
                or event.worker_id is not None
                or event.sequence is not None
                or event.inference is not None
            ):
                raise ValueError("archive rollout-scoped event has no lease")
            if event.inference is not None:
                if event.bundle_id is None:
                    raise ValueError("archive inference event has no bundle")
                bundle = bundles_by_id[event.bundle_id]
                expected_speculator = bundle.speculator.digest if bundle.speculator else None
                if (
                    event.inference.target_digest != bundle.target.digest
                    or event.inference.tokenizer_digest != bundle.tokenizer.digest
                    or event.inference.engine_digest != bundle.engine.digest
                    or event.inference.speculator_digest != expected_speculator
                    or event.inference.sampling != bundle.sampling
                    or event.inference.policy_step != bundle.policy_step
                ):
                    raise ValueError(
                        "archive inference attestation does not match its bundle"
                    )
            for ordinal, metric in enumerate(event.metrics):
                key = (event.event_id, ordinal)
                expected_metrics[key] = (
                    event.occurred_at_ns,
                    event.run_id,
                    event.rollout_id,
                    event.bundle_id,
                    event.worker_id,
                    metric,
                )

        _verify_jsonl_member(
            archive,
            infos_by_name["events.jsonl"],
            entries["events.jsonl"],
            RolloutEvent,
            max_record_bytes=max_record_bytes,
            on_record=verify_event,
            collect=False,
        )

        def verify_metric(metric_record: MetricRecord) -> None:
            if metric_record.event_id is None or metric_record.ordinal is None:
                raise ValueError("archive metric has no source event identity")
            key = (metric_record.event_id, metric_record.ordinal)
            expected = expected_metrics.pop(key, None)
            if expected is None:
                raise ValueError("archive metric references a missing event or ordinal")
            actual = (
                metric_record.occurred_at_ns,
                metric_record.run_id,
                metric_record.rollout_id,
                metric_record.bundle_id,
                metric_record.worker_id,
                metric_record.metric,
            )
            if actual != expected:
                raise ValueError("archive metric does not match its source event")

        _verify_jsonl_member(
            archive,
            infos_by_name["metrics.jsonl"],
            entries["metrics.jsonl"],
            MetricRecord,
            max_record_bytes=max_record_bytes,
            on_record=verify_metric,
            collect=False,
        )
        if expected_metrics:
            raise ValueError("archive metric/event coverage is incomplete")
        return manifest
