"""Fast local registry and append-only event ledger backed by SQLite WAL."""

from __future__ import annotations

import json
import os
import sqlite3
import threading
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path

from rolloutplane.exceptions import ConflictError, InvalidLeaseError, NotFoundError
from rolloutplane.models import (
    BundlePromotion,
    BundlePromotionPage,
    Checkpoint,
    CheckpointPage,
    EventPage,
    EventType,
    InferenceBundle,
    LeasePage,
    LeaseStatus,
    MetricPage,
    MetricPoint,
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
    now_ns,
)
from rolloutplane.pagination import decode_cursor, encode_cursor
from rolloutplane.promotion import PromotionGate, PromotionReport

DATABASE_SCHEMA_VERSION = 3


class SQLiteStore:
    """Thread-safe SQLite store optimized for small transactional batches."""

    def __init__(self, database: str | Path = ":memory:") -> None:
        self.database = str(database)
        if self.database != ":memory:":
            Path(self.database).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._connection = sqlite3.connect(
            self.database,
            check_same_thread=False,
            # Transactions begin explicitly before state-machine reads so a
            # second process cannot race a stale read with our write.
            isolation_level=None,
            timeout=5.0,
        )
        self._connection.row_factory = sqlite3.Row
        try:
            self._configure()
            self._migrate()
        except BaseException:
            self._connection.close()
            raise

    @contextmanager
    def _transaction(self) -> Iterator[None]:
        with self._lock:
            if self._connection.in_transaction:
                yield
                return
            self._connection.execute("BEGIN IMMEDIATE")
            try:
                yield
            except BaseException:
                self._connection.rollback()
                raise
            else:
                self._connection.commit()

    def _configure(self) -> None:
        with self._connection:
            self._connection.execute("PRAGMA foreign_keys=ON")
            self._connection.execute("PRAGMA busy_timeout=5000")
            if self.database != ":memory:":
                journal_mode = str(
                    self._connection.execute("PRAGMA journal_mode=WAL").fetchone()[0]
                ).lower()
                if journal_mode != "wal":
                    raise RuntimeError(
                        "SQLite storage does not support WAL; use a tested local/block filesystem"
                    )
                self._connection.execute("PRAGMA synchronous=NORMAL")

    def _migrate(self) -> None:
        with self._lock:
            version = int(self._connection.execute("PRAGMA user_version").fetchone()[0])
        if version > DATABASE_SCHEMA_VERSION:
            raise RuntimeError(
                f"database schema {version} is newer than supported schema "
                f"{DATABASE_SCHEMA_VERSION}"
            )
        if version == DATABASE_SCHEMA_VERSION:
            return
        with self._transaction():
            if version == 0:
                self._create_v1_schema()
            # This routine is deliberately idempotent. Early 0.2 development
            # databases reported user_version=2 before promotion history and
            # worker provenance landed; running the complete ensure-set repairs
            # those databases before advancing them to schema 3.
            self._upgrade_v1_to_v2()
            self._connection.execute(f"PRAGMA user_version={DATABASE_SCHEMA_VERSION}")

    def _execute_statements(self, statements: Iterable[str]) -> None:
        for statement in statements:
            self._connection.execute(statement)

    def _create_v1_schema(self) -> None:
        self._execute_statements(
            (
                """CREATE TABLE IF NOT EXISTS bundles (
                    bundle_id TEXT PRIMARY KEY,
                    created_at_ns INTEGER NOT NULL,
                    body_json TEXT NOT NULL
                )""",
                """CREATE TABLE IF NOT EXISTS bundle_aliases (
                    alias TEXT PRIMARY KEY,
                    bundle_id TEXT NOT NULL REFERENCES bundles(bundle_id),
                    promoted_at_ns INTEGER NOT NULL
                )""",
                """CREATE TABLE IF NOT EXISTS leases (
                    lease_id TEXT PRIMARY KEY,
                    rollout_id TEXT NOT NULL UNIQUE,
                    bundle_id TEXT NOT NULL REFERENCES bundles(bundle_id),
                    worker_id TEXT NOT NULL,
                    acquired_at_ns INTEGER NOT NULL,
                    expires_at_ns INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    body_json TEXT NOT NULL
                )""",
                """CREATE TABLE IF NOT EXISTS events (
                    event_id TEXT PRIMARY KEY,
                    event_type TEXT NOT NULL,
                    occurred_at_ns INTEGER NOT NULL,
                    rollout_id TEXT,
                    lease_id TEXT,
                    bundle_id TEXT,
                    worker_id TEXT,
                    sequence INTEGER,
                    body_json TEXT NOT NULL
                )""",
                """CREATE TABLE IF NOT EXISTS metrics (
                    event_id TEXT NOT NULL REFERENCES events(event_id),
                    ordinal INTEGER NOT NULL,
                    occurred_at_ns INTEGER NOT NULL,
                    rollout_id TEXT,
                    bundle_id TEXT,
                    name TEXT NOT NULL,
                    value REAL NOT NULL,
                    unit TEXT NOT NULL,
                    step INTEGER,
                    dimensions_json TEXT NOT NULL,
                    PRIMARY KEY(event_id, ordinal)
                )""",
                "CREATE INDEX IF NOT EXISTS leases_status_expiry ON leases(status, expires_at_ns)",
                (
                    "CREATE INDEX IF NOT EXISTS events_rollout_time "
                    "ON events(rollout_id, occurred_at_ns)"
                ),
                "CREATE INDEX IF NOT EXISTS events_type_time ON events(event_type, occurred_at_ns)",
                "CREATE INDEX IF NOT EXISTS metrics_name_time ON metrics(name, occurred_at_ns)",
            )
        )

    def _upgrade_v1_to_v2(self) -> None:
        self._execute_statements(
            (
                """CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    created_at_ns INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    body_json TEXT NOT NULL
                )""",
                """CREATE TABLE IF NOT EXISTS checkpoints (
                    checkpoint_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL REFERENCES runs(run_id),
                    step INTEGER NOT NULL,
                    created_at_ns INTEGER NOT NULL,
                    body_json TEXT NOT NULL
                )""",
                """CREATE TABLE IF NOT EXISTS speculator_candidates (
                    candidate_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL REFERENCES runs(run_id),
                    target_bundle_id TEXT NOT NULL REFERENCES bundles(bundle_id),
                    status TEXT NOT NULL,
                    created_at_ns INTEGER NOT NULL,
                    updated_at_ns INTEGER NOT NULL,
                    body_json TEXT NOT NULL
                )""",
                """CREATE TABLE IF NOT EXISTS speculator_evaluations (
                    evaluation_id TEXT PRIMARY KEY,
                    candidate_id TEXT NOT NULL REFERENCES speculator_candidates(candidate_id),
                    evaluated_at_ns INTEGER NOT NULL,
                    body_json TEXT NOT NULL
                )""",
                """CREATE TABLE IF NOT EXISTS bundle_promotions (
                    promotion_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    alias TEXT NOT NULL,
                    bundle_id TEXT NOT NULL REFERENCES bundles(bundle_id),
                    candidate_id TEXT,
                    promoted_at_ns INTEGER NOT NULL
                )""",
            )
        )
        self._ensure_column("leases", "run_id", "TEXT")
        self._ensure_column("events", "run_id", "TEXT")
        self._ensure_column("metrics", "run_id", "TEXT")
        self._ensure_column("metrics", "worker_id", "TEXT")
        self._execute_statements(
            (
                (
                    "CREATE INDEX IF NOT EXISTS runs_status_created "
                    "ON runs(status, created_at_ns DESC)"
                ),
                (
                    "CREATE INDEX IF NOT EXISTS leases_run_status "
                    "ON leases(run_id, status, expires_at_ns)"
                ),
                (
                    "CREATE INDEX IF NOT EXISTS events_run_time "
                    "ON events(run_id, occurred_at_ns, event_id)"
                ),
                (
                    "CREATE INDEX IF NOT EXISTS events_rollout_sequence "
                    "ON events(rollout_id, sequence)"
                ),
                (
                    "CREATE INDEX IF NOT EXISTS metrics_run_name_time "
                    "ON metrics(run_id, name, occurred_at_ns)"
                ),
                (
                    "CREATE INDEX IF NOT EXISTS checkpoints_run_step "
                    "ON checkpoints(run_id, step DESC, created_at_ns DESC)"
                ),
                (
                    "CREATE INDEX IF NOT EXISTS candidates_run_status "
                    "ON speculator_candidates(run_id, status, updated_at_ns DESC)"
                ),
                (
                    "CREATE INDEX IF NOT EXISTS evaluations_candidate_time "
                    "ON speculator_evaluations(candidate_id, evaluated_at_ns DESC)"
                ),
                (
                    "CREATE INDEX IF NOT EXISTS promotions_alias_time "
                    "ON bundle_promotions(alias, promoted_at_ns DESC)"
                ),
            )
        )

    def _ensure_column(self, table: str, column: str, declaration: str) -> None:
        columns = {
            str(row["name"])
            for row in self._connection.execute(f"PRAGMA table_info({table})").fetchall()
        }
        if column not in columns:
            self._connection.execute(f"ALTER TABLE {table} ADD COLUMN {column} {declaration}")

    def close(self) -> None:
        with self._lock:
            self._connection.close()

    def __enter__(self) -> SQLiteStore:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def stats(self) -> StoreStats:
        current = now_ns()
        self.expire_stale_leases(occurred_at_ns=current)
        queries = {
            "runs": "SELECT COUNT(*) FROM runs",
            "running_runs": "SELECT COUNT(*) FROM runs WHERE status='running'",
            "bundles": "SELECT COUNT(*) FROM bundles",
            "active_leases": (
                "SELECT COUNT(*) FROM leases WHERE status='active' AND expires_at_ns>?"
            ),
            "events": "SELECT COUNT(*) FROM events",
            "metrics": "SELECT COUNT(*) FROM metrics",
            "checkpoints": "SELECT COUNT(*) FROM checkpoints",
            "speculator_candidates": "SELECT COUNT(*) FROM speculator_candidates",
            "bundle_promotions": "SELECT COUNT(*) FROM bundle_promotions",
        }
        counts: dict[str, int] = {}
        with self._lock:
            for name, query in queries.items():
                params = (current,) if name == "active_leases" else ()
                counts[name] = int(self._connection.execute(query, params).fetchone()[0])
            schema_version = int(self._connection.execute("PRAGMA user_version").fetchone()[0])
        database_bytes = None
        if self.database != ":memory:":
            path = Path(self.database)
            database_bytes = path.stat().st_size if path.exists() else 0
        return StoreStats(
            schema_version=schema_version,
            database_bytes=database_bytes,
            **counts,
        )

    def integrity_check(self) -> str:
        with self._lock:
            return str(self._connection.execute("PRAGMA quick_check").fetchone()[0])

    def readiness_check(self) -> bool:
        # BEGIN IMMEDIATE plus a no-op UPDATE verifies that the primary database
        # is write-capable and that its locking semantics work. The committed
        # predicate is false, so the probe changes no rows.
        with self._transaction():
            version = int(self._connection.execute("PRAGMA user_version").fetchone()[0])
            self._connection.execute("SELECT 1 FROM runs LIMIT 1").fetchone()
            self._connection.execute("UPDATE runs SET status=status WHERE 0")
        return version == DATABASE_SCHEMA_VERSION

    def backup(self, destination: str | Path, *, overwrite: bool = False) -> Path:
        destination = Path(destination)
        self.validate_external_destination(destination)
        if destination.exists() and not overwrite:
            raise FileExistsError(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(
            f".{destination.name}.{os.getpid()}.{threading.get_ident()}.tmp"
        )
        try:
            with self._lock:
                self._backup_locked(temporary)
            os.replace(temporary, destination)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
        return destination

    def snapshot(self, destination: str | Path) -> tuple[Path, int]:
        """Create a consistent database snapshot and return its source-time cutoff."""
        destination = Path(destination)
        self.validate_external_destination(destination)
        if destination.exists():
            raise FileExistsError(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        try:
            with self._lock:
                # Pin an actual SQLite read snapshot before recording the
                # cutoff. Concurrent WAL writers may continue, but their later
                # commits cannot leak into this evidence boundary.
                self._connection.execute("BEGIN")
                try:
                    self._connection.execute("SELECT COUNT(*) FROM runs").fetchone()
                    cutoff_ns = now_ns()
                    self._backup_locked(destination)
                finally:
                    self._connection.execute("ROLLBACK")
        except BaseException:
            destination.unlink(missing_ok=True)
            raise
        return destination, cutoff_ns

    def _backup_locked(self, destination: Path) -> None:
        target = sqlite3.connect(destination)
        try:
            self._connection.backup(target)
            if str(target.execute("PRAGMA quick_check").fetchone()[0]) != "ok":
                raise RuntimeError("backup integrity check failed")
        finally:
            target.close()

    def validate_external_destination(self, destination: str | Path) -> None:
        if self.database == ":memory:":
            return
        source = Path(self.database).resolve()
        candidate = Path(destination).resolve()
        protected = {
            os.path.normcase(str(source)),
            os.path.normcase(f"{source}-wal"),
            os.path.normcase(f"{source}-shm"),
        }
        if os.path.normcase(str(candidate)) in protected:
            raise ValueError("destination must not replace the live SQLite database or sidecars")

    def register_run(self, run: TrainingRun) -> TrainingRun:
        # Pydantic's frozen models are shallow; snapshot and revalidate mutable
        # nested mappings before any identifiers or JSON reach durable storage.
        run = TrainingRun.model_validate(run.model_dump())
        if run.parent_run_id:
            self.get_run(run.parent_run_id)
        body = run.model_dump_json()
        with self._transaction():
            row = self._connection.execute(
                "SELECT body_json FROM runs WHERE run_id=?", (run.run_id,)
            ).fetchone()
            if row:
                existing = TrainingRun.model_validate_json(row["body_json"])
                if existing != run:
                    raise ConflictError(f"run id already exists: {run.run_id}")
                return existing
            self._connection.execute(
                "INSERT INTO runs(run_id, created_at_ns, status, body_json) VALUES (?, ?, ?, ?)",
                (run.run_id, run.created_at_ns, run.status, body),
            )
        return run

    def get_run(self, run_id: str) -> TrainingRun:
        with self._lock:
            row = self._connection.execute(
                "SELECT body_json FROM runs WHERE run_id=?", (run_id,)
            ).fetchone()
        if not row:
            raise NotFoundError(f"run not found: {run_id}")
        return TrainingRun.model_validate_json(row["body_json"])

    def update_run_status(
        self,
        run_id: str,
        status: RunStatus,
        *,
        occurred_at_ns: int | None = None,
    ) -> TrainingRun:
        with self._transaction():
            run = self.get_run(run_id)
            if run.status == status:
                return run
            allowed = {
                RunStatus.PLANNED: {RunStatus.RUNNING, RunStatus.CANCELLED},
                RunStatus.RUNNING: {
                    RunStatus.PAUSED,
                    RunStatus.COMPLETED,
                    RunStatus.FAILED,
                    RunStatus.CANCELLED,
                },
                RunStatus.PAUSED: {RunStatus.RUNNING, RunStatus.FAILED, RunStatus.CANCELLED},
                RunStatus.COMPLETED: set(),
                RunStatus.FAILED: set(),
                RunStatus.CANCELLED: set(),
            }
            if status not in allowed[run.status]:
                raise ConflictError(f"invalid run transition: {run.status} -> {status}")
            changed_at = occurred_at_ns or now_ns()
            updates: dict[str, object] = {"status": status}
            if status == RunStatus.RUNNING and run.started_at_ns is None:
                updates["started_at_ns"] = changed_at
            if status in {RunStatus.COMPLETED, RunStatus.FAILED, RunStatus.CANCELLED}:
                updates["ended_at_ns"] = changed_at
            updated = run.model_copy(update=updates)
            # Revalidate lifecycle invariants after model_copy.
            updated = TrainingRun.model_validate(updated.model_dump())
            self._connection.execute(
                "UPDATE runs SET status=?, body_json=? WHERE run_id=?",
                (updated.status, updated.model_dump_json(), run_id),
            )
        return updated

    def list_runs_page(
        self,
        *,
        status: RunStatus | None = None,
        limit: int = 100,
        cursor: str | None = None,
    ) -> RunPage:
        if not 1 <= limit <= 1_000:
            raise ValueError("limit must be between 1 and 1000")
        scope = {"status": status}
        clauses: list[str] = []
        params: list[object] = []
        if status is not None:
            clauses.append("status=?")
            params.append(status)
        if cursor:
            created_at_ns, run_id = decode_cursor(cursor, "runs", 2, scope=scope)
            clauses.append("(created_at_ns < ? OR (created_at_ns = ? AND run_id < ?))")
            params.extend([int(created_at_ns), int(created_at_ns), str(run_id)])
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit + 1)
        with self._lock:
            rows = self._connection.execute(
                f"""
                SELECT run_id, created_at_ns, body_json FROM runs
                {where}
                ORDER BY created_at_ns DESC, run_id DESC
                LIMIT ?
                """,
                params,
            ).fetchall()
        has_more = len(rows) > limit
        visible = rows[:limit]
        next_cursor = (
            encode_cursor("runs", visible[-1]["created_at_ns"], visible[-1]["run_id"], scope=scope)
            if has_more
            else None
        )
        return RunPage(
            items=tuple(TrainingRun.model_validate_json(row["body_json"]) for row in visible),
            next_cursor=next_cursor,
        )

    def register_checkpoint(self, checkpoint: Checkpoint) -> Checkpoint:
        checkpoint = Checkpoint.model_validate(checkpoint.model_dump())
        assert checkpoint.checkpoint_id is not None
        self.get_run(checkpoint.run_id)
        if checkpoint.parent_checkpoint_id:
            parent = self.get_checkpoint(checkpoint.parent_checkpoint_id)
            if parent.run_id != checkpoint.run_id:
                raise ConflictError("checkpoint parent belongs to a different run")
            if checkpoint.step <= parent.step:
                raise ConflictError("checkpoint step must be greater than its parent step")
        if checkpoint.bundle_id:
            self.get_bundle(checkpoint.bundle_id)
        with self._transaction():
            row = self._connection.execute(
                "SELECT body_json FROM checkpoints WHERE checkpoint_id=?",
                (checkpoint.checkpoint_id,),
            ).fetchone()
            if row:
                existing = Checkpoint.model_validate_json(row["body_json"])
                if existing.model_dump(exclude={"created_at_ns"}) != checkpoint.model_dump(
                    exclude={"created_at_ns"}
                ):
                    raise ConflictError(f"checkpoint id collision: {checkpoint.checkpoint_id}")
                return existing
            self._connection.execute(
                """
                INSERT INTO checkpoints(checkpoint_id, run_id, step, created_at_ns, body_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    checkpoint.checkpoint_id,
                    checkpoint.run_id,
                    checkpoint.step,
                    checkpoint.created_at_ns,
                    checkpoint.model_dump_json(),
                ),
            )
        return checkpoint

    def get_checkpoint(self, checkpoint_id: str) -> Checkpoint:
        with self._lock:
            row = self._connection.execute(
                "SELECT body_json FROM checkpoints WHERE checkpoint_id=?", (checkpoint_id,)
            ).fetchone()
        if not row:
            raise NotFoundError(f"checkpoint not found: {checkpoint_id}")
        return Checkpoint.model_validate_json(row["body_json"])

    def list_checkpoints_page(
        self,
        run_id: str,
        *,
        limit: int = 100,
        cursor: str | None = None,
    ) -> CheckpointPage:
        self.get_run(run_id)
        if not 1 <= limit <= 1_000:
            raise ValueError("limit must be between 1 and 1000")
        scope = {"run_id": run_id}
        clauses = ["run_id=?"]
        params: list[object] = [run_id]
        if cursor:
            step, created_at_ns, checkpoint_id = decode_cursor(
                cursor, "checkpoints", 3, scope=scope
            )
            clauses.append(
                "(step < ? OR (step = ? AND created_at_ns < ?) "
                "OR (step = ? AND created_at_ns = ? AND checkpoint_id < ?))"
            )
            params.extend(
                [
                    int(step),
                    int(step),
                    int(created_at_ns),
                    int(step),
                    int(created_at_ns),
                    str(checkpoint_id),
                ]
            )
        params.append(limit + 1)
        with self._lock:
            rows = self._connection.execute(
                f"""
                SELECT checkpoint_id, step, created_at_ns, body_json FROM checkpoints
                WHERE {" AND ".join(clauses)}
                ORDER BY step DESC, created_at_ns DESC, checkpoint_id DESC
                LIMIT ?
                """,
                params,
            ).fetchall()
        has_more = len(rows) > limit
        visible = rows[:limit]
        next_cursor = (
            encode_cursor(
                "checkpoints",
                visible[-1]["step"],
                visible[-1]["created_at_ns"],
                visible[-1]["checkpoint_id"],
                scope=scope,
            )
            if has_more
            else None
        )
        return CheckpointPage(
            items=tuple(Checkpoint.model_validate_json(row["body_json"]) for row in visible),
            next_cursor=next_cursor,
        )

    def register_bundle(self, bundle: InferenceBundle) -> InferenceBundle:
        bundle = InferenceBundle.model_validate(bundle.model_dump())
        bundle.validate_sampling_contract()
        for component, label in (
            (bundle.target, "target"),
            (bundle.tokenizer, "tokenizer"),
            (bundle.engine, "engine"),
            (bundle.speculator, "speculator"),
        ):
            if component is not None and not component.digest:
                raise ValueError(f"{label} component requires an immutable content digest")
        assert bundle.bundle_id is not None
        body = bundle.model_dump_json()
        with self._transaction():
            row = self._connection.execute(
                "SELECT body_json FROM bundles WHERE bundle_id=?",
                (bundle.bundle_id,),
            ).fetchone()
            if row:
                existing = InferenceBundle.model_validate_json(row["body_json"])
                if existing.model_dump(exclude={"created_at_ns"}) != bundle.model_dump(
                    exclude={"created_at_ns"}
                ):
                    raise ConflictError(f"bundle id collision: {bundle.bundle_id}")
                return existing
            self._connection.execute(
                "INSERT INTO bundles(bundle_id, created_at_ns, body_json) VALUES (?, ?, ?)",
                (bundle.bundle_id, bundle.created_at_ns, body),
            )
        return bundle

    @staticmethod
    def _same_base_bundle(left: InferenceBundle, right: InferenceBundle) -> bool:
        """Compare policy/runtime identity while permitting a draft replacement.

        Promotion adds an audit label and a speculator to a target-only bundle;
        neither changes the underlying policy generation or request contract.
        Every other content-addressed field must remain identical.
        """

        def base(bundle: InferenceBundle) -> dict[str, object]:
            body = bundle.model_dump(mode="json")
            for key in ("bundle_id", "created_at_ns", "labels", "speculator"):
                body.pop(key, None)
            return body

        return base(left) == base(right)

    def get_bundle(self, bundle_id_or_alias: str) -> InferenceBundle:
        with self._lock:
            row = self._connection.execute(
                """
                SELECT b.body_json
                FROM bundles b
                LEFT JOIN bundle_aliases a ON a.bundle_id=b.bundle_id
                WHERE b.bundle_id=? OR a.alias=?
                ORDER BY CASE WHEN b.bundle_id=? THEN 0 ELSE 1 END
                LIMIT 1
                """,
                (bundle_id_or_alias, bundle_id_or_alias, bundle_id_or_alias),
            ).fetchone()
        if not row:
            raise NotFoundError(f"bundle not found: {bundle_id_or_alias}")
        return InferenceBundle.model_validate_json(row["body_json"])

    def promote_bundle(
        self,
        alias: str,
        bundle_id: str,
        *,
        expected_current_bundle_id: str | None = None,
    ) -> InferenceBundle:
        if not alias.strip():
            raise ValueError("promotion alias must not be empty")
        bundle = self.get_bundle(bundle_id)
        if bundle.speculator is not None:
            raise ConflictError(
                "speculator-bearing bundles require evidence-gated candidate promotion"
            )
        with self._transaction():
            current = self._connection.execute(
                "SELECT bundle_id FROM bundle_aliases WHERE alias=?", (alias,)
            ).fetchone()
            if current is not None:
                current_bundle_id = str(current["bundle_id"])
                if current_bundle_id == bundle_id:
                    return bundle
                if expected_current_bundle_id is None:
                    raise ConflictError(
                        "updating an existing alias requires expected_current_bundle_id"
                    )
                if current_bundle_id != expected_current_bundle_id:
                    raise ConflictError(
                        "bundle alias changed before promotion: expected "
                        f"{expected_current_bundle_id}, found {current_bundle_id}"
                    )
            elif expected_current_bundle_id is not None:
                raise ConflictError("bundle alias does not yet exist")
            promoted_at = now_ns()
            self._connection.execute(
                """
                INSERT INTO bundle_aliases(alias, bundle_id, promoted_at_ns)
                VALUES (?, ?, ?)
                ON CONFLICT(alias) DO UPDATE SET
                    bundle_id=excluded.bundle_id,
                    promoted_at_ns=excluded.promoted_at_ns
                """,
                (alias, bundle_id, promoted_at),
            )
            self._connection.execute(
                """
                INSERT INTO bundle_promotions(alias, bundle_id, candidate_id, promoted_at_ns)
                VALUES (?, ?, NULL, ?)
                """,
                (alias, bundle_id, promoted_at),
            )
        return bundle

    def register_speculator_candidate(self, candidate: SpeculatorCandidate) -> SpeculatorCandidate:
        candidate = SpeculatorCandidate.model_validate(candidate.model_dump())
        if candidate.status != SpeculatorCandidateStatus.PROPOSED:
            raise ConflictError("new speculator candidate must start as proposed")
        self.get_run(candidate.run_id)
        target_bundle = self.get_bundle(candidate.target_bundle_id)
        if target_bundle.speculator is not None:
            raise ConflictError("a speculator candidate must reference a target-only bundle")
        if candidate.expected_alias_bundle_id is None:
            raise ConflictError("speculator candidate must pin expected_alias_bundle_id")
        expected_alias_bundle = self.get_bundle(candidate.expected_alias_bundle_id)
        if not self._same_base_bundle(target_bundle, expected_alias_bundle):
            raise ConflictError(
                "expected alias bundle does not carry the candidate target policy"
            )
        if candidate.trained_from_step != target_bundle.policy_step:
            raise ConflictError(
                "candidate trained_from_step does not match target policy_step"
            )
        if not candidate.speculator.digest:
            raise ValueError("speculator candidate requires an immutable content digest")
        candidate_bundle = target_bundle.model_copy(
            update={
                "bundle_id": None,
                "speculator": candidate.speculator,
                "created_at_ns": now_ns(),
            }
        )
        from rolloutplane.adapters.vllm import VLLMAdapter

        VLLMAdapter.validate(InferenceBundle.model_validate(candidate_bundle.model_dump()))
        if candidate.parent_candidate_id:
            parent = self.get_speculator_candidate(candidate.parent_candidate_id)
            if parent.run_id != candidate.run_id:
                raise ConflictError("candidate parent belongs to a different run")
            if parent.target_bundle_id != candidate.target_bundle_id:
                raise ConflictError("candidate parent targets a different policy bundle")
        with self._transaction():
            row = self._connection.execute(
                "SELECT body_json FROM speculator_candidates WHERE candidate_id=?",
                (candidate.candidate_id,),
            ).fetchone()
            if row:
                existing = SpeculatorCandidate.model_validate_json(row["body_json"])
                if existing != candidate:
                    raise ConflictError(f"candidate id already exists: {candidate.candidate_id}")
                return existing
            self._connection.execute(
                """
                INSERT INTO speculator_candidates(
                    candidate_id, run_id, target_bundle_id, status,
                    created_at_ns, updated_at_ns, body_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    candidate.candidate_id,
                    candidate.run_id,
                    candidate.target_bundle_id,
                    candidate.status,
                    candidate.created_at_ns,
                    candidate.updated_at_ns,
                    candidate.model_dump_json(),
                ),
            )
        return candidate

    def get_speculator_candidate(self, candidate_id: str) -> SpeculatorCandidate:
        with self._lock:
            row = self._connection.execute(
                "SELECT body_json FROM speculator_candidates WHERE candidate_id=?",
                (candidate_id,),
            ).fetchone()
        if not row:
            raise NotFoundError(f"speculator candidate not found: {candidate_id}")
        return SpeculatorCandidate.model_validate_json(row["body_json"])

    def update_speculator_candidate_status(
        self,
        candidate_id: str,
        status: SpeculatorCandidateStatus,
        *,
        occurred_at_ns: int | None = None,
    ) -> SpeculatorCandidate:
        with self._transaction():
            candidate = self.get_speculator_candidate(candidate_id)
            if candidate.status == status:
                return candidate
            allowed = {
                SpeculatorCandidateStatus.PROPOSED: {
                    SpeculatorCandidateStatus.TRAINING,
                    SpeculatorCandidateStatus.REJECTED,
                    SpeculatorCandidateStatus.STALE,
                },
                SpeculatorCandidateStatus.TRAINING: {
                    SpeculatorCandidateStatus.EVALUATING,
                    SpeculatorCandidateStatus.REJECTED,
                    SpeculatorCandidateStatus.STALE,
                },
                SpeculatorCandidateStatus.EVALUATING: {
                    SpeculatorCandidateStatus.REJECTED,
                    SpeculatorCandidateStatus.STALE,
                },
                SpeculatorCandidateStatus.READY: {
                    SpeculatorCandidateStatus.REJECTED,
                    SpeculatorCandidateStatus.STALE,
                },
                SpeculatorCandidateStatus.PROMOTED: {SpeculatorCandidateStatus.STALE},
                SpeculatorCandidateStatus.REJECTED: set(),
                SpeculatorCandidateStatus.STALE: set(),
            }
            if status not in allowed[candidate.status]:
                raise ConflictError(
                    f"invalid speculator transition: {candidate.status} -> {status}"
                )
            updated = candidate.model_copy(
                update={"status": status, "updated_at_ns": occurred_at_ns or now_ns()}
            )
            self._connection.execute(
                """
                UPDATE speculator_candidates SET status=?, updated_at_ns=?, body_json=?
                WHERE candidate_id=?
                """,
                (
                    updated.status,
                    updated.updated_at_ns,
                    updated.model_dump_json(),
                    candidate_id,
                ),
            )
        return updated

    def list_speculator_candidates_page(
        self,
        run_id: str,
        *,
        status: SpeculatorCandidateStatus | None = None,
        limit: int = 100,
        cursor: str | None = None,
    ) -> SpeculatorCandidatePage:
        self.get_run(run_id)
        if not 1 <= limit <= 1_000:
            raise ValueError("limit must be between 1 and 1000")
        scope = {"run_id": run_id, "status": status}
        clauses = ["run_id=?"]
        params: list[object] = [run_id]
        if status is not None:
            clauses.append("status=?")
            params.append(status)
        if cursor:
            last_rowid, highwater = decode_cursor(cursor, "candidates", 2, scope=scope)
            last_rowid = int(last_rowid)
            highwater = int(highwater)
        else:
            with self._lock:
                highwater = int(
                    self._connection.execute(
                        "SELECT COALESCE(MAX(rowid), 0) FROM speculator_candidates"
                    ).fetchone()[0]
                )
            last_rowid = highwater + 1
        clauses.extend(("rowid<?", "rowid<=?"))
        params.extend((last_rowid, highwater))
        params.append(limit + 1)
        with self._lock:
            rows = self._connection.execute(
                f"""
                SELECT rowid AS ingestion_id, body_json FROM speculator_candidates
                WHERE {" AND ".join(clauses)}
                ORDER BY rowid DESC
                LIMIT ?
                """,
                params,
            ).fetchall()
        has_more = len(rows) > limit
        visible = rows[:limit]
        next_cursor = (
            encode_cursor(
                "candidates",
                visible[-1]["ingestion_id"],
                highwater,
                scope=scope,
            )
            if has_more
            else None
        )
        return SpeculatorCandidatePage(
            items=tuple(
                SpeculatorCandidate.model_validate_json(row["body_json"]) for row in visible
            ),
            next_cursor=next_cursor,
        )

    def record_speculator_evaluation(
        self,
        evaluation: SpeculatorEvaluation,
        *,
        gate: PromotionGate | None = None,
    ) -> SpeculatorEvaluation:
        evaluation = SpeculatorEvaluation.model_validate(evaluation.model_dump())
        gate = gate or PromotionGate()
        report = PromotionReport(
            greedy_match_rate=evaluation.greedy_match_rate,
            mean_target_logprob_error=evaluation.mean_target_logprob_error,
            structured_output_validity_delta=evaluation.structured_output_validity_delta,
            target_tokens_per_second_ratio=evaluation.target_tokens_per_second_ratio,
            sample_count=evaluation.sample_count,
            sampling_regime_count=evaluation.sampling_regime_count,
            structured_output_sample_count=evaluation.structured_output_sample_count,
        )
        failures = gate.failures(report)
        evaluation = evaluation.model_copy(
            update={
                "passed": not failures,
                "failures": failures,
                "metadata": {
                    **evaluation.metadata,
                    "gate": {
                        "minimum_greedy_match_rate": gate.minimum_greedy_match_rate,
                        "maximum_mean_target_logprob_error": (
                            gate.maximum_mean_target_logprob_error
                        ),
                        "minimum_structured_output_validity_delta": (
                            gate.minimum_structured_output_validity_delta
                        ),
                        "minimum_target_tokens_per_second_ratio": (
                            gate.minimum_target_tokens_per_second_ratio
                        ),
                        "minimum_sample_count": gate.minimum_sample_count,
                        "minimum_sampling_regime_count": gate.minimum_sampling_regime_count,
                        "minimum_structured_output_sample_count": (
                            gate.minimum_structured_output_sample_count
                        ),
                    },
                },
            }
        )
        with self._transaction():
            row = self._connection.execute(
                "SELECT body_json FROM speculator_evaluations WHERE evaluation_id=?",
                (evaluation.evaluation_id,),
            ).fetchone()
            if row:
                existing = SpeculatorEvaluation.model_validate_json(row["body_json"])
                if existing != evaluation:
                    raise ConflictError(f"evaluation id already exists: {evaluation.evaluation_id}")
                return existing
            candidate = self.get_speculator_candidate(evaluation.candidate_id)
            if candidate.status != SpeculatorCandidateStatus.EVALUATING:
                raise ConflictError("candidate must be evaluating before evidence is recorded")
            self._connection.execute(
                """
                INSERT INTO speculator_evaluations(
                    evaluation_id, candidate_id, evaluated_at_ns, body_json
                ) VALUES (?, ?, ?, ?)
                """,
                (
                    evaluation.evaluation_id,
                    evaluation.candidate_id,
                    evaluation.evaluated_at_ns,
                    evaluation.model_dump_json(),
                ),
            )
            if evaluation.passed is not None:
                status = (
                    SpeculatorCandidateStatus.READY
                    if evaluation.passed
                    else SpeculatorCandidateStatus.REJECTED
                )
                updated = candidate.model_copy(
                    update={"status": status, "updated_at_ns": evaluation.evaluated_at_ns}
                )
                self._connection.execute(
                    """
                    UPDATE speculator_candidates SET status=?, updated_at_ns=?, body_json=?
                    WHERE candidate_id=?
                    """,
                    (
                        updated.status,
                        updated.updated_at_ns,
                        updated.model_dump_json(),
                        updated.candidate_id,
                    ),
                )
        return evaluation

    def promote_speculator_candidate(self, candidate_id: str, *, alias: str) -> SpeculatorPromotion:
        if not alias.strip():
            raise ValueError("promotion alias must not be empty")
        result: SpeculatorPromotion | None = None
        stale_message: str | None = None
        with self._transaction():
            candidate = self.get_speculator_candidate(candidate_id)
            if candidate.status == SpeculatorCandidateStatus.PROMOTED:
                promotion = candidate.metadata.get("promotion")
                if not isinstance(promotion, dict):
                    raise ConflictError("promoted candidate is missing promotion metadata")
                promoted_alias = str(promotion.get("alias", ""))
                if promoted_alias != alias:
                    raise ConflictError(
                        f"candidate was already promoted under alias {promoted_alias!r}"
                    )
                promoted_bundle = self.get_bundle(str(promotion["bundle_id"]))
                return SpeculatorPromotion(
                    candidate=candidate,
                    bundle=promoted_bundle,
                    alias=alias,
                    promoted_at_ns=int(promotion["promoted_at_ns"]),
                )
            if candidate.status != SpeculatorCandidateStatus.READY:
                raise ConflictError("only a ready speculator candidate can be promoted")
            passing_evidence = self._connection.execute(
                """
                SELECT body_json FROM speculator_evaluations
                WHERE candidate_id=? ORDER BY evaluated_at_ns DESC, evaluation_id DESC
                """,
                (candidate_id,),
            ).fetchall()
            if not any(
                SpeculatorEvaluation.model_validate_json(row["body_json"]).passed
                for row in passing_evidence
            ):
                raise ConflictError("candidate has no passing promotion evidence")
            alias_row = self._connection.execute(
                "SELECT bundle_id FROM bundle_aliases WHERE alias=?", (alias,)
            ).fetchone()
            expected_alias_bundle_id = candidate.expected_alias_bundle_id
            if expected_alias_bundle_id is None:
                raise ConflictError("candidate does not pin an expected alias bundle")
            if not alias_row or alias_row["bundle_id"] != expected_alias_bundle_id:
                changed_at = now_ns()
                stale_candidate = candidate.model_copy(
                    update={
                        "status": SpeculatorCandidateStatus.STALE,
                        "updated_at_ns": changed_at,
                        "metadata": {
                            **candidate.metadata,
                            "stale_reason": "target alias advanced before promotion",
                            "observed_alias_bundle_id": (
                                alias_row["bundle_id"] if alias_row else None
                            ),
                        },
                    }
                )
                self._connection.execute(
                    """
                    UPDATE speculator_candidates SET status=?, updated_at_ns=?, body_json=?
                    WHERE candidate_id=?
                    """,
                    (
                        stale_candidate.status,
                        stale_candidate.updated_at_ns,
                        stale_candidate.model_dump_json(),
                        stale_candidate.candidate_id,
                    ),
                )
                stale_message = (
                    "speculator target is stale: alias now points to "
                    f"{alias_row['bundle_id'] if alias_row else None}"
                )
            else:
                result = self._promote_speculator_candidate_locked(candidate, alias)
        if stale_message is not None:
            raise ConflictError(stale_message)
        assert result is not None
        return result

    def _promote_speculator_candidate_locked(
        self, candidate: SpeculatorCandidate, alias: str
    ) -> SpeculatorPromotion:
        target_bundle = self.get_bundle(candidate.target_bundle_id)
        body = target_bundle.model_dump(mode="json")
        body.update(
            {
                "bundle_id": None,
                "speculator": candidate.speculator.model_dump(mode="json"),
                "created_at_ns": now_ns(),
                "labels": {
                    **target_bundle.labels,
                    "speculator_candidate_id": candidate.candidate_id,
                },
            }
        )
        promoted_bundle = InferenceBundle.model_validate(body)
        # Validate every launch-time semantic before inserting the bundle or
        # moving the alias. The local import avoids coupling the registry
        # module's import graph to adapter/session initialization.
        from rolloutplane.adapters.vllm import VLLMAdapter

        VLLMAdapter.validate(promoted_bundle)
        assert promoted_bundle.bundle_id is not None
        promoted_at = now_ns()
        promoted_candidate = candidate.model_copy(
            update={
                "status": SpeculatorCandidateStatus.PROMOTED,
                "updated_at_ns": promoted_at,
                "metadata": {
                    **candidate.metadata,
                    "promotion": {
                        "alias": alias,
                        "bundle_id": promoted_bundle.bundle_id,
                        "promoted_at_ns": promoted_at,
                    },
                },
            }
        )
        existing_bundle = self._connection.execute(
            "SELECT body_json FROM bundles WHERE bundle_id=?",
            (promoted_bundle.bundle_id,),
        ).fetchone()
        if existing_bundle:
            existing = InferenceBundle.model_validate_json(existing_bundle["body_json"])
            if existing.model_dump(exclude={"created_at_ns"}) != promoted_bundle.model_dump(
                exclude={"created_at_ns"}
            ):
                raise ConflictError(f"bundle id collision: {promoted_bundle.bundle_id}")
            promoted_bundle = existing
        else:
            self._connection.execute(
                "INSERT INTO bundles(bundle_id, created_at_ns, body_json) VALUES (?, ?, ?)",
                (
                    promoted_bundle.bundle_id,
                    promoted_bundle.created_at_ns,
                    promoted_bundle.model_dump_json(),
                ),
            )
        self._connection.execute(
            """
            INSERT INTO bundle_aliases(alias, bundle_id, promoted_at_ns)
            VALUES (?, ?, ?)
            ON CONFLICT(alias) DO UPDATE SET
                bundle_id=excluded.bundle_id,
                promoted_at_ns=excluded.promoted_at_ns
            """,
            (alias, promoted_bundle.bundle_id, promoted_at),
        )
        self._connection.execute(
            """
            INSERT INTO bundle_promotions(alias, bundle_id, candidate_id, promoted_at_ns)
            VALUES (?, ?, ?, ?)
            """,
            (alias, promoted_bundle.bundle_id, candidate.candidate_id, promoted_at),
        )
        self._connection.execute(
            """
            UPDATE speculator_candidates SET status=?, updated_at_ns=?, body_json=?
            WHERE candidate_id=?
            """,
            (
                promoted_candidate.status,
                promoted_candidate.updated_at_ns,
                promoted_candidate.model_dump_json(),
                promoted_candidate.candidate_id,
            ),
        )
        return SpeculatorPromotion(
            candidate=promoted_candidate,
            bundle=promoted_bundle,
            alias=alias,
            promoted_at_ns=promoted_at,
        )

    def list_speculator_evaluations_page(
        self,
        candidate_id: str,
        *,
        limit: int = 100,
        cursor: str | None = None,
    ) -> SpeculatorEvaluationPage:
        self.get_speculator_candidate(candidate_id)
        if not 1 <= limit <= 1_000:
            raise ValueError("limit must be between 1 and 1000")
        scope = {"candidate_id": candidate_id}
        clauses = ["candidate_id=?"]
        params: list[object] = [candidate_id]
        if cursor:
            last_rowid, highwater = decode_cursor(cursor, "evaluations", 2, scope=scope)
            last_rowid = int(last_rowid)
            highwater = int(highwater)
        else:
            with self._lock:
                highwater = int(
                    self._connection.execute(
                        "SELECT COALESCE(MAX(rowid), 0) FROM speculator_evaluations"
                    ).fetchone()[0]
                )
            last_rowid = highwater + 1
        clauses.extend(("rowid<?", "rowid<=?"))
        params.extend((last_rowid, highwater))
        params.append(limit + 1)
        with self._lock:
            rows = self._connection.execute(
                f"""
                SELECT rowid AS ingestion_id, body_json
                FROM speculator_evaluations
                WHERE {" AND ".join(clauses)}
                ORDER BY rowid DESC
                LIMIT ?
                """,
                params,
            ).fetchall()
        has_more = len(rows) > limit
        visible = rows[:limit]
        next_cursor = (
            encode_cursor(
                "evaluations",
                visible[-1]["ingestion_id"],
                highwater,
                scope=scope,
            )
            if has_more
            else None
        )
        return SpeculatorEvaluationPage(
            items=tuple(
                SpeculatorEvaluation.model_validate_json(row["body_json"]) for row in visible
            ),
            next_cursor=next_cursor,
        )

    def acquire_lease(
        self,
        *,
        rollout_id: str,
        bundle_id_or_alias: str,
        worker_id: str,
        ttl_seconds: float,
        run_id: str | None = None,
        task_id: str | None = None,
        checkpoint_id: str | None = None,
        parent_rollout_id: str | None = None,
        attempt: int = 0,
        decision_chunk: int = 0,
        labels: dict[str, str] | None = None,
    ) -> RolloutLease:
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")
        conflict: str | None = None
        with self._transaction():
            bundle = self.get_bundle(bundle_id_or_alias)
            if checkpoint_id:
                checkpoint = self.get_checkpoint(checkpoint_id)
                if run_id is None:
                    run_id = checkpoint.run_id
                elif checkpoint.run_id != run_id:
                    raise InvalidLeaseError("checkpoint belongs to a different run")
                if checkpoint.bundle_id is not None:
                    checkpoint_bundle = self.get_bundle(checkpoint.bundle_id)
                    if not self._same_base_bundle(checkpoint_bundle, bundle):
                        raise InvalidLeaseError(
                            "checkpoint is pinned to a different inference bundle"
                        )
            if run_id:
                run = self.get_run(run_id)
                if run.status != RunStatus.RUNNING:
                    raise InvalidLeaseError(f"run is not active: {run_id}")
            if parent_rollout_id:
                parent_row = self._connection.execute(
                    "SELECT body_json FROM leases WHERE rollout_id=?",
                    (parent_rollout_id,),
                ).fetchone()
                if not parent_row:
                    raise InvalidLeaseError(f"parent rollout does not exist: {parent_rollout_id}")
                parent = RolloutLease.model_validate_json(parent_row["body_json"])
                if parent.run_id != run_id:
                    raise InvalidLeaseError("parent rollout belongs to a different run")
                if decision_chunk <= parent.decision_chunk:
                    raise InvalidLeaseError(
                        "child decision_chunk must be greater than the parent decision_chunk"
                    )
            assert bundle.bundle_id is not None
            current = now_ns()
            lease = RolloutLease(
                rollout_id=rollout_id,
                bundle_id=bundle.bundle_id,
                worker_id=worker_id,
                expires_at_ns=current + int(ttl_seconds * 1_000_000_000),
                run_id=run_id,
                task_id=task_id,
                checkpoint_id=checkpoint_id,
                parent_rollout_id=parent_rollout_id,
                attempt=attempt,
                decision_chunk=decision_chunk,
                labels=labels or {},
            )
            row = self._connection.execute(
                "SELECT body_json, status, expires_at_ns FROM leases WHERE rollout_id=?",
                (rollout_id,),
            ).fetchone()
            if row:
                existing = RolloutLease.model_validate_json(row["body_json"])
                if row["status"] == LeaseStatus.ACTIVE and row["expires_at_ns"] > current:
                    if (
                        existing.bundle_id == bundle.bundle_id
                        and existing.worker_id == worker_id
                        and existing.run_id == run_id
                        and existing.task_id == task_id
                        and existing.checkpoint_id == checkpoint_id
                        and existing.parent_rollout_id == parent_rollout_id
                        and existing.attempt == attempt
                        and existing.decision_chunk == decision_chunk
                        and existing.labels == (labels or {})
                    ):
                        return existing
                    raise ConflictError(f"rollout already has an active lease: {rollout_id}")
                if row["status"] == LeaseStatus.ACTIVE:
                    expired = existing.model_copy(update={"status": LeaseStatus.EXPIRED})
                    self._connection.execute(
                        "UPDATE leases SET status=?, body_json=? WHERE lease_id=?",
                        (
                            LeaseStatus.EXPIRED,
                            expired.model_dump_json(),
                            existing.lease_id,
                        ),
                    )
                conflict = (
                    f"rollout already has a finalized lease; use a new rollout_id: {rollout_id}"
                )
            else:
                self._connection.execute(
                    """
                    INSERT INTO leases(
                        lease_id, rollout_id, bundle_id, worker_id, acquired_at_ns,
                        expires_at_ns, status, run_id, body_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        lease.lease_id,
                        lease.rollout_id,
                        lease.bundle_id,
                        lease.worker_id,
                        lease.acquired_at_ns,
                        lease.expires_at_ns,
                        lease.status,
                        lease.run_id,
                        lease.model_dump_json(),
                    ),
                )
        if conflict is not None:
            raise ConflictError(conflict)
        return lease

    def renew_lease(self, lease_id: str, *, ttl_seconds: float = 3600) -> RolloutLease:
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")
        with self._transaction():
            lease = self.get_lease(lease_id, require_active=True)
            if lease.run_id and self.get_run(lease.run_id).status != RunStatus.RUNNING:
                raise InvalidLeaseError(f"run is not active: {lease.run_id}")
            renewed = lease.model_copy(
                update={"expires_at_ns": now_ns() + int(ttl_seconds * 1_000_000_000)}
            )
            self._connection.execute(
                "UPDATE leases SET expires_at_ns=?, body_json=? WHERE lease_id=?",
                (renewed.expires_at_ns, renewed.model_dump_json(), lease_id),
            )
        return renewed

    def get_lease(self, lease_id: str, *, require_active: bool = False) -> RolloutLease:
        with self._lock:
            row = self._connection.execute(
                "SELECT body_json, status, expires_at_ns FROM leases WHERE lease_id=?",
                (lease_id,),
            ).fetchone()
        if not row:
            raise NotFoundError(f"lease not found: {lease_id}")
        lease = RolloutLease.model_validate_json(row["body_json"])
        current = now_ns()
        if row["status"] == LeaseStatus.ACTIVE and row["expires_at_ns"] <= current:
            with self._transaction():
                fresh = self._connection.execute(
                    "SELECT body_json, status, expires_at_ns FROM leases WHERE lease_id=?",
                    (lease_id,),
                ).fetchone()
                assert fresh is not None
                lease = RolloutLease.model_validate_json(fresh["body_json"])
                if fresh["status"] == LeaseStatus.ACTIVE and fresh["expires_at_ns"] <= current:
                    lease = lease.model_copy(update={"status": LeaseStatus.EXPIRED})
                    self._connection.execute(
                        "UPDATE leases SET status=?, body_json=? WHERE lease_id=?",
                        (LeaseStatus.EXPIRED, lease.model_dump_json(), lease_id),
                    )
        if require_active and lease.status != LeaseStatus.ACTIVE:
            raise InvalidLeaseError(f"lease is not active: {lease_id}")
        return lease

    def expire_stale_leases(self, *, occurred_at_ns: int | None = None) -> int:
        """Persist wall-clock lease expiry and return the number transitioned."""

        current = now_ns() if occurred_at_ns is None else occurred_at_ns
        transitioned = 0
        with self._transaction():
            rows = self._connection.execute(
                """
                SELECT lease_id, body_json FROM leases
                WHERE status=? AND expires_at_ns<=?
                """,
                (LeaseStatus.ACTIVE, current),
            ).fetchall()
            for row in rows:
                lease = RolloutLease.model_validate_json(row["body_json"])
                expired = lease.model_copy(update={"status": LeaseStatus.EXPIRED})
                self._connection.execute(
                    "UPDATE leases SET status=?, body_json=? WHERE lease_id=?",
                    (LeaseStatus.EXPIRED, expired.model_dump_json(), row["lease_id"]),
                )
                transitioned += 1
        return transitioned

    def list_leases_page(
        self,
        *,
        run_id: str | None = None,
        rollout_id: str | None = None,
        worker_id: str | None = None,
        limit: int = 1_000,
        cursor: str | None = None,
        as_of_ns: int | None = None,
    ) -> LeasePage:
        if as_of_ns is None:
            self.expire_stale_leases()
        if not 1 <= limit <= 10_000:
            raise ValueError("limit must be between 1 and 10000")
        scope = {"run_id": run_id, "rollout_id": rollout_id, "worker_id": worker_id}
        clauses: list[str] = []
        params: list[object] = []
        for column, value in (
            ("run_id", run_id),
            ("rollout_id", rollout_id),
            ("worker_id", worker_id),
        ):
            if value is not None:
                clauses.append(f"{column}=?")
                params.append(value)
        if cursor:
            acquired_at_ns, lease_id = decode_cursor(cursor, "leases", 2, scope=scope)
            clauses.append("(acquired_at_ns > ? OR (acquired_at_ns = ? AND lease_id > ?))")
            params.extend([int(acquired_at_ns), int(acquired_at_ns), str(lease_id)])
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit + 1)
        with self._lock:
            rows = self._connection.execute(
                f"""
                SELECT lease_id, acquired_at_ns, body_json FROM leases
                {where}
                ORDER BY acquired_at_ns ASC, lease_id ASC
                LIMIT ?
                """,
                params,
            ).fetchall()
        visible = rows[:limit]
        next_cursor = (
            encode_cursor(
                "leases",
                visible[-1]["acquired_at_ns"],
                visible[-1]["lease_id"],
                scope=scope,
            )
            if len(rows) > limit
            else None
        )
        leases: list[RolloutLease] = []
        for row in visible:
            lease = RolloutLease.model_validate_json(row["body_json"])
            if (
                as_of_ns is not None
                and lease.status == LeaseStatus.ACTIVE
                and lease.expires_at_ns <= as_of_ns
            ):
                lease = lease.model_copy(update={"status": LeaseStatus.EXPIRED})
            leases.append(lease)
        return LeasePage(
            items=tuple(leases),
            next_cursor=next_cursor,
        )

    def list_bundle_promotions_page(
        self,
        *,
        alias: str | None = None,
        bundle_id: str | None = None,
        limit: int = 1_000,
        cursor: str | None = None,
    ) -> BundlePromotionPage:
        if not 1 <= limit <= 10_000:
            raise ValueError("limit must be between 1 and 10000")
        scope = {"alias": alias, "bundle_id": bundle_id}
        clauses: list[str] = []
        params: list[object] = []
        if alias is not None:
            clauses.append("alias=?")
            params.append(alias)
        if bundle_id is not None:
            clauses.append("bundle_id=?")
            params.append(bundle_id)
        if cursor:
            (promotion_id,) = decode_cursor(cursor, "promotions", 1, scope=scope)
            clauses.append("promotion_id>?")
            params.append(int(promotion_id))
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit + 1)
        with self._lock:
            rows = self._connection.execute(
                f"""
                SELECT promotion_id, alias, bundle_id, candidate_id, promoted_at_ns
                FROM bundle_promotions {where}
                ORDER BY promotion_id ASC LIMIT ?
                """,
                params,
            ).fetchall()
        visible = rows[:limit]
        next_cursor = (
            encode_cursor("promotions", visible[-1]["promotion_id"], scope=scope)
            if len(rows) > limit
            else None
        )
        return BundlePromotionPage(
            items=tuple(
                BundlePromotion(
                    promotion_id=row["promotion_id"],
                    alias=row["alias"],
                    bundle_id=row["bundle_id"],
                    candidate_id=row["candidate_id"],
                    promoted_at_ns=row["promoted_at_ns"],
                )
                for row in visible
            ),
            next_cursor=next_cursor,
        )

    def release_lease(self, lease_id: str) -> RolloutLease:
        with self._transaction():
            lease = self.get_lease(lease_id)
            if lease.status != LeaseStatus.ACTIVE:
                return lease
            released = lease.model_copy(update={"status": LeaseStatus.RELEASED})
            self._connection.execute(
                "UPDATE leases SET status=?, body_json=? WHERE lease_id=?",
                (LeaseStatus.RELEASED, released.model_dump_json(), lease_id),
            )
        return released

    def append_events(self, events: Iterable[RolloutEvent]) -> int:
        event_list = [RolloutEvent.model_validate(event.model_dump()) for event in events]
        if not event_list:
            return 0
        inserted = 0
        # Cache the validated history frontier once per rollout for this
        # transaction. Re-reading the complete history for every event makes a
        # normal batched append quadratic in the number of decision records.
        rollout_states: dict[str, tuple[int, bool, bool]] = {}
        with self._transaction():
            for incoming in event_list:
                event = incoming
                terminal_run_id: str | None = None
                rollout_event_types = {
                    EventType.ROLLOUT_STARTED,
                    EventType.TURN_COMPLETED,
                    EventType.INFERENCE_COMPLETED,
                    EventType.ENVIRONMENT_COMPLETED,
                    EventType.REWARD_RECORDED,
                    EventType.TERMINATION_RECORDED,
                    EventType.ROLLOUT_COMPLETED,
                    EventType.ROLLOUT_FAILED,
                }
                if not event.lease_id and (
                    event.event_type in rollout_event_types
                    or event.rollout_id is not None
                    or event.worker_id is not None
                    or event.sequence is not None
                    or event.inference is not None
                ):
                    raise InvalidLeaseError(
                        "rollout-scoped events and fields require a rollout lease"
                    )
                if event.lease_id:
                    lease = self.get_lease(event.lease_id, require_active=True)
                    if event.rollout_id and event.rollout_id != lease.rollout_id:
                        raise InvalidLeaseError("event rollout_id does not match lease")
                    if event.bundle_id and event.bundle_id != lease.bundle_id:
                        raise InvalidLeaseError("event bundle_id does not match lease")
                    if event.run_id and event.run_id != lease.run_id:
                        raise InvalidLeaseError("event run_id does not match lease")
                    if event.worker_id and event.worker_id != lease.worker_id:
                        raise InvalidLeaseError("event worker_id does not match lease")
                    event = event.model_copy(
                        update={
                            "rollout_id": lease.rollout_id,
                            "run_id": lease.run_id,
                            "bundle_id": lease.bundle_id,
                            "worker_id": lease.worker_id,
                        }
                    )
                    if lease.run_id:
                        run = self.get_run(lease.run_id)
                        if run.status in {
                            RunStatus.COMPLETED,
                            RunStatus.FAILED,
                            RunStatus.CANCELLED,
                        }:
                            terminal_run_id = lease.run_id
                    if event.inference is not None:
                        bundle = self.get_bundle(lease.bundle_id)
                        expected_speculator = (
                            bundle.speculator.digest if bundle.speculator else None
                        )
                        actual = event.inference
                        if (
                            actual.target_digest != bundle.target.digest
                            or actual.tokenizer_digest != bundle.tokenizer.digest
                            or actual.engine_digest != bundle.engine.digest
                            or actual.speculator_digest != expected_speculator
                            or actual.sampling != bundle.sampling
                            or actual.policy_step is None
                            or actual.policy_step != bundle.policy_step
                        ):
                            raise InvalidLeaseError(
                                "inference runtime attestation does not match the pinned bundle"
                            )
                else:
                    # Coordinator events may be scoped to a run or bundle, but
                    # those references must resolve. Worker/rollout identity is
                    # only authoritative when it is derived from a live lease.
                    if event.run_id is not None:
                        run = self.get_run(event.run_id)
                        if run.status in {
                            RunStatus.COMPLETED,
                            RunStatus.FAILED,
                            RunStatus.CANCELLED,
                        }:
                            terminal_run_id = run.run_id
                    if event.bundle_id is not None:
                        self.get_bundle(event.bundle_id)
                body = event.model_dump_json()
                row = self._connection.execute(
                    "SELECT body_json FROM events WHERE event_id=?",
                    (event.event_id,),
                ).fetchone()
                if row:
                    if row["body_json"] != body:
                        raise ConflictError(f"event id already exists: {event.event_id}")
                    continue
                if terminal_run_id is not None:
                    raise InvalidLeaseError(f"run is terminal: {terminal_run_id}")
                if event.rollout_id is not None and event.sequence is not None:
                    sequence_row = self._connection.execute(
                        "SELECT event_id FROM events WHERE rollout_id=? AND sequence=?",
                        (event.rollout_id, event.sequence),
                    ).fetchone()
                    if sequence_row:
                        raise ConflictError(
                            f"rollout sequence already exists: {event.rollout_id}/{event.sequence}"
                        )
                if event.lease_id is not None:
                    assert event.rollout_id is not None
                    if event.sequence is None:
                        raise ConflictError("rollout events require a sequence")
                    state = rollout_states.get(event.rollout_id)
                    if state is None:
                        history = self._connection.execute(
                            """
                            SELECT
                                COUNT(*) AS event_count,
                                SUM(CASE WHEN sequence IS NULL THEN 1 ELSE 0 END)
                                    AS legacy_count,
                                MIN(sequence) AS min_sequence,
                                MAX(sequence) AS max_sequence,
                                SUM(CASE WHEN event_type IN (?, ?) THEN 1 ELSE 0 END)
                                    AS terminal_count,
                                SUM(CASE WHEN event_type=? THEN 1 ELSE 0 END)
                                    AS started_count
                            FROM events WHERE rollout_id=?
                            """,
                            (
                                EventType.ROLLOUT_COMPLETED,
                                EventType.ROLLOUT_FAILED,
                                EventType.ROLLOUT_STARTED,
                                event.rollout_id,
                            ),
                        ).fetchone()
                        assert history is not None
                        event_count = int(history["event_count"])
                        legacy_count = int(history["legacy_count"] or 0)
                        terminal_count = int(history["terminal_count"] or 0)
                        started_count = int(history["started_count"] or 0)
                        if legacy_count:
                            raise ConflictError(
                                "cannot extend a legacy rollout with unsequenced events"
                            )
                        if event_count and (
                            history["min_sequence"] != 0
                            or history["max_sequence"] != event_count - 1
                        ):
                            raise ConflictError(
                                "cannot extend a rollout with non-contiguous history"
                            )
                        if started_count != (1 if event_count else 0):
                            raise ConflictError(
                                "cannot extend a rollout with invalid start history"
                            )
                        if terminal_count > 1:
                            raise ConflictError(
                                "cannot extend a rollout with multiple terminal events"
                            )
                        state = (event_count, terminal_count == 1, started_count == 1)
                        rollout_states[event.rollout_id] = state
                    expected_sequence, has_terminal, has_started = state
                    if event.sequence != expected_sequence:
                        raise ConflictError(
                            "rollout sequence must be contiguous: expected "
                            f"{expected_sequence}, got {event.sequence}"
                        )
                    terminal_types = {
                        EventType.ROLLOUT_COMPLETED,
                        EventType.ROLLOUT_FAILED,
                    }
                    if has_terminal:
                        raise ConflictError("rollout already has a terminal event")
                    if not has_started and event.event_type != EventType.ROLLOUT_STARTED:
                        raise ConflictError("rollout history must begin with rollout.started")
                    if has_started and event.event_type == EventType.ROLLOUT_STARTED:
                        raise ConflictError("rollout.started may only be recorded once")
                self._connection.execute(
                    """
                    INSERT INTO events(
                        event_id, event_type, occurred_at_ns, rollout_id, run_id, lease_id,
                        bundle_id, worker_id, sequence, body_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        event.event_id,
                        event.event_type,
                        event.occurred_at_ns,
                        event.rollout_id,
                        event.run_id,
                        event.lease_id,
                        event.bundle_id,
                        event.worker_id,
                        event.sequence,
                        body,
                    ),
                )
                for ordinal, metric in enumerate(event.metrics):
                    self._connection.execute(
                        """
                        INSERT INTO metrics(
                            event_id, ordinal, occurred_at_ns, rollout_id, run_id, bundle_id,
                            worker_id, name, value, unit, step, dimensions_json
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            event.event_id,
                            ordinal,
                            event.occurred_at_ns,
                            event.rollout_id,
                            event.run_id,
                            event.bundle_id,
                            event.worker_id,
                            metric.name,
                            metric.value,
                            metric.unit,
                            metric.step,
                            json.dumps(metric.dimensions, sort_keys=True),
                        ),
                    )
                if event.lease_id is not None:
                    assert event.rollout_id is not None
                    rollout_states[event.rollout_id] = (
                        expected_sequence + 1,
                        has_terminal or event.event_type in terminal_types,
                        has_started or event.event_type == EventType.ROLLOUT_STARTED,
                    )
                inserted += 1
        return inserted

    def list_events(
        self,
        *,
        rollout_id: str | None = None,
        event_type: EventType | None = None,
        limit: int = 1000,
    ) -> list[RolloutEvent]:
        if not 1 <= limit <= 100_000:
            raise ValueError("limit must be between 1 and 100000")
        clauses: list[str] = []
        params: list[object] = []
        if rollout_id:
            clauses.append("rollout_id=?")
            params.append(rollout_id)
        if event_type:
            clauses.append("event_type=?")
            params.append(event_type)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)
        with self._lock:
            rows = self._connection.execute(
                f"""
                SELECT body_json FROM events
                {where}
                ORDER BY occurred_at_ns ASC, event_id ASC
                LIMIT ?
                """,
                params,
            ).fetchall()
        return [RolloutEvent.model_validate_json(row["body_json"]) for row in rows]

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
        if not 1 <= limit <= 10_000:
            raise ValueError("limit must be between 1 and 10000")
        if from_ns is not None and to_ns is not None and from_ns > to_ns:
            raise ValueError("from_ns must not exceed to_ns")
        scope = {
            "run_id": run_id,
            "rollout_id": rollout_id,
            "event_type": event_type,
            "bundle_id": bundle_id,
            "worker_id": worker_id,
            "from_ns": from_ns,
            "to_ns": to_ns,
        }
        clauses: list[str] = []
        params: list[object] = []
        for column, value in (
            ("run_id", run_id),
            ("rollout_id", rollout_id),
            ("event_type", event_type),
            ("bundle_id", bundle_id),
            ("worker_id", worker_id),
        ):
            if value is not None:
                clauses.append(f"{column}=?")
                params.append(value)
        if from_ns is not None:
            clauses.append("occurred_at_ns>=?")
            params.append(from_ns)
        if to_ns is not None:
            clauses.append("occurred_at_ns<=?")
            params.append(to_ns)
        if cursor:
            last_rowid, highwater = decode_cursor(cursor, "events", 2, scope=scope)
            last_rowid = int(last_rowid)
            highwater = int(highwater)
        else:
            last_rowid = 0
            with self._lock:
                highwater = int(
                    self._connection.execute(
                        "SELECT COALESCE(MAX(rowid), 0) FROM events"
                    ).fetchone()[0]
                )
        clauses.extend(("rowid>?", "rowid<=?"))
        params.extend((last_rowid, highwater))
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit + 1)
        with self._lock:
            rows = self._connection.execute(
                f"""
                SELECT rowid AS ingestion_id, event_id, body_json FROM events
                {where}
                ORDER BY rowid ASC
                LIMIT ?
                """,
                params,
            ).fetchall()
        has_more = len(rows) > limit
        visible = rows[:limit]
        next_cursor = (
            encode_cursor("events", visible[-1]["ingestion_id"], highwater, scope=scope)
            if has_more
            else None
        )
        return EventPage(
            items=tuple(RolloutEvent.model_validate_json(row["body_json"]) for row in visible),
            next_cursor=next_cursor,
        )

    def query_metrics(
        self,
        *,
        name: str | None = None,
        rollout_id: str | None = None,
        bundle_id: str | None = None,
        worker_id: str | None = None,
        limit: int = 10_000,
    ) -> list[tuple[int, str | None, str | None, MetricPoint]]:
        if not 1 <= limit <= 100_000:
            raise ValueError("limit must be between 1 and 100000")
        clauses: list[str] = []
        params: list[object] = []
        for column, value in (
            ("name", name),
            ("rollout_id", rollout_id),
            ("bundle_id", bundle_id),
            ("worker_id", worker_id),
        ):
            if value is not None:
                clauses.append(f"{column}=?")
                params.append(value)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)
        with self._lock:
            rows = self._connection.execute(
                f"""
                SELECT occurred_at_ns, rollout_id, bundle_id, name, value, unit,
                       step, dimensions_json
                FROM metrics
                {where}
                ORDER BY occurred_at_ns ASC
                LIMIT ?
                """,
                params,
            ).fetchall()
        return [
            (
                row["occurred_at_ns"],
                row["rollout_id"],
                row["bundle_id"],
                MetricPoint(
                    name=row["name"],
                    value=row["value"],
                    unit=row["unit"],
                    step=row["step"],
                    dimensions=json.loads(row["dimensions_json"]),
                ),
            )
            for row in rows
        ]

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
        if not 1 <= limit <= 10_000:
            raise ValueError("limit must be between 1 and 10000")
        if from_ns is not None and to_ns is not None and from_ns > to_ns:
            raise ValueError("from_ns must not exceed to_ns")
        scope = {
            "run_id": run_id,
            "name": name,
            "rollout_id": rollout_id,
            "bundle_id": bundle_id,
            "worker_id": worker_id,
            "from_ns": from_ns,
            "to_ns": to_ns,
        }
        clauses: list[str] = []
        params: list[object] = []
        for column, value in (
            ("run_id", run_id),
            ("name", name),
            ("rollout_id", rollout_id),
            ("bundle_id", bundle_id),
            ("worker_id", worker_id),
        ):
            if value is not None:
                clauses.append(f"{column}=?")
                params.append(value)
        if from_ns is not None:
            clauses.append("occurred_at_ns>=?")
            params.append(from_ns)
        if to_ns is not None:
            clauses.append("occurred_at_ns<=?")
            params.append(to_ns)
        if cursor:
            last_rowid, highwater = decode_cursor(cursor, "metrics", 2, scope=scope)
            last_rowid = int(last_rowid)
            highwater = int(highwater)
        else:
            last_rowid = 0
            with self._lock:
                highwater = int(
                    self._connection.execute(
                        "SELECT COALESCE(MAX(rowid), 0) FROM metrics"
                    ).fetchone()[0]
                )
        clauses.extend(("rowid>?", "rowid<=?"))
        params.extend((last_rowid, highwater))
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit + 1)
        with self._lock:
            rows = self._connection.execute(
                f"""
                SELECT rowid AS ingestion_id, event_id, ordinal, occurred_at_ns,
                       run_id, rollout_id, bundle_id, worker_id,
                       name, value, unit, step, dimensions_json
                FROM metrics
                {where}
                ORDER BY rowid ASC
                LIMIT ?
                """,
                params,
            ).fetchall()
        has_more = len(rows) > limit
        visible = rows[:limit]
        next_cursor = (
            encode_cursor(
                "metrics",
                visible[-1]["ingestion_id"],
                highwater,
                scope=scope,
            )
            if has_more
            else None
        )
        return MetricPage(
            items=tuple(
                MetricRecord(
                    occurred_at_ns=row["occurred_at_ns"],
                    event_id=row["event_id"],
                    ordinal=row["ordinal"],
                    run_id=row["run_id"],
                    rollout_id=row["rollout_id"],
                    bundle_id=row["bundle_id"],
                    worker_id=row["worker_id"],
                    metric=MetricPoint(
                        name=row["name"],
                        value=row["value"],
                        unit=row["unit"],
                        step=row["step"],
                        dimensions=json.loads(row["dimensions_json"]),
                    ),
                )
                for row in visible
            ),
            next_cursor=next_cursor,
        )
