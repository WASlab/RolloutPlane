"""Fast local registry and append-only event ledger backed by SQLite WAL."""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterable
from pathlib import Path

from rolloutplane.exceptions import ConflictError, InvalidLeaseError, NotFoundError
from rolloutplane.models import (
    EventType,
    InferenceBundle,
    LeaseStatus,
    MetricPoint,
    RolloutEvent,
    RolloutLease,
    now_ns,
)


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
            isolation_level=None,
            timeout=5.0,
        )
        self._connection.row_factory = sqlite3.Row
        self._configure()
        self._migrate()

    def _configure(self) -> None:
        with self._connection:
            self._connection.execute("PRAGMA foreign_keys=ON")
            self._connection.execute("PRAGMA busy_timeout=5000")
            if self.database != ":memory:":
                self._connection.execute("PRAGMA journal_mode=WAL")
                self._connection.execute("PRAGMA synchronous=NORMAL")

    def _migrate(self) -> None:
        schema = """
        CREATE TABLE IF NOT EXISTS bundles (
            bundle_id TEXT PRIMARY KEY,
            created_at_ns INTEGER NOT NULL,
            body_json TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS bundle_aliases (
            alias TEXT PRIMARY KEY,
            bundle_id TEXT NOT NULL REFERENCES bundles(bundle_id),
            promoted_at_ns INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS leases (
            lease_id TEXT PRIMARY KEY,
            rollout_id TEXT NOT NULL UNIQUE,
            bundle_id TEXT NOT NULL REFERENCES bundles(bundle_id),
            worker_id TEXT NOT NULL,
            acquired_at_ns INTEGER NOT NULL,
            expires_at_ns INTEGER NOT NULL,
            status TEXT NOT NULL,
            body_json TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS leases_status_expiry
            ON leases(status, expires_at_ns);
        CREATE TABLE IF NOT EXISTS events (
            event_id TEXT PRIMARY KEY,
            event_type TEXT NOT NULL,
            occurred_at_ns INTEGER NOT NULL,
            rollout_id TEXT,
            lease_id TEXT,
            bundle_id TEXT,
            worker_id TEXT,
            sequence INTEGER,
            body_json TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS events_rollout_time
            ON events(rollout_id, occurred_at_ns);
        CREATE INDEX IF NOT EXISTS events_type_time
            ON events(event_type, occurred_at_ns);
        CREATE TABLE IF NOT EXISTS metrics (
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
        );
        CREATE INDEX IF NOT EXISTS metrics_name_time
            ON metrics(name, occurred_at_ns);
        """
        with self._lock, self._connection:
            self._connection.executescript(schema)

    def close(self) -> None:
        with self._lock:
            self._connection.close()

    def __enter__(self) -> SQLiteStore:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def register_bundle(self, bundle: InferenceBundle) -> InferenceBundle:
        assert bundle.bundle_id is not None
        body = bundle.model_dump_json()
        with self._lock, self._connection:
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

    def promote_bundle(self, alias: str, bundle_id: str) -> InferenceBundle:
        bundle = self.get_bundle(bundle_id)
        with self._lock, self._connection:
            self._connection.execute(
                """
                INSERT INTO bundle_aliases(alias, bundle_id, promoted_at_ns)
                VALUES (?, ?, ?)
                ON CONFLICT(alias) DO UPDATE SET
                    bundle_id=excluded.bundle_id,
                    promoted_at_ns=excluded.promoted_at_ns
                """,
                (alias, bundle_id, now_ns()),
            )
        return bundle

    def acquire_lease(
        self,
        *,
        rollout_id: str,
        bundle_id_or_alias: str,
        worker_id: str,
        ttl_seconds: float,
        labels: dict[str, str] | None = None,
    ) -> RolloutLease:
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")
        bundle = self.get_bundle(bundle_id_or_alias)
        assert bundle.bundle_id is not None
        current = now_ns()
        lease = RolloutLease(
            rollout_id=rollout_id,
            bundle_id=bundle.bundle_id,
            worker_id=worker_id,
            expires_at_ns=current + int(ttl_seconds * 1_000_000_000),
            labels=labels or {},
        )
        with self._lock, self._connection:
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
                    ):
                        return existing
                    raise ConflictError(f"rollout already has an active lease: {rollout_id}")
                self._connection.execute(
                    "DELETE FROM leases WHERE rollout_id=?",
                    (rollout_id,),
                )
            self._connection.execute(
                """
                INSERT INTO leases(
                    lease_id, rollout_id, bundle_id, worker_id, acquired_at_ns,
                    expires_at_ns, status, body_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    lease.lease_id,
                    lease.rollout_id,
                    lease.bundle_id,
                    lease.worker_id,
                    lease.acquired_at_ns,
                    lease.expires_at_ns,
                    lease.status,
                    lease.model_dump_json(),
                ),
            )
        return lease

    def get_lease(self, lease_id: str, *, require_active: bool = False) -> RolloutLease:
        with self._lock:
            row = self._connection.execute(
                "SELECT body_json, status, expires_at_ns FROM leases WHERE lease_id=?",
                (lease_id,),
            ).fetchone()
        if not row:
            raise NotFoundError(f"lease not found: {lease_id}")
        lease = RolloutLease.model_validate_json(row["body_json"])
        if require_active and (
            row["status"] != LeaseStatus.ACTIVE or row["expires_at_ns"] <= now_ns()
        ):
            raise InvalidLeaseError(f"lease is not active: {lease_id}")
        return lease

    def release_lease(self, lease_id: str) -> RolloutLease:
        lease = self.get_lease(lease_id)
        released = lease.model_copy(update={"status": LeaseStatus.RELEASED})
        with self._lock, self._connection:
            self._connection.execute(
                "UPDATE leases SET status=?, body_json=? WHERE lease_id=?",
                (LeaseStatus.RELEASED, released.model_dump_json(), lease_id),
            )
        return released

    def append_events(self, events: Iterable[RolloutEvent]) -> int:
        event_list = list(events)
        if not event_list:
            return 0
        inserted = 0
        with self._lock, self._connection:
            for event in event_list:
                if event.lease_id:
                    lease = self.get_lease(event.lease_id, require_active=True)
                    if event.rollout_id and event.rollout_id != lease.rollout_id:
                        raise InvalidLeaseError("event rollout_id does not match lease")
                    if event.bundle_id and event.bundle_id != lease.bundle_id:
                        raise InvalidLeaseError("event bundle_id does not match lease")
                body = event.model_dump_json()
                row = self._connection.execute(
                    "SELECT body_json FROM events WHERE event_id=?",
                    (event.event_id,),
                ).fetchone()
                if row:
                    if row["body_json"] != body:
                        raise ConflictError(f"event id already exists: {event.event_id}")
                    continue
                self._connection.execute(
                    """
                    INSERT INTO events(
                        event_id, event_type, occurred_at_ns, rollout_id, lease_id,
                        bundle_id, worker_id, sequence, body_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        event.event_id,
                        event.event_type,
                        event.occurred_at_ns,
                        event.rollout_id,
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
                            event_id, ordinal, occurred_at_ns, rollout_id, bundle_id,
                            name, value, unit, step, dimensions_json
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            event.event_id,
                            ordinal,
                            event.occurred_at_ns,
                            event.rollout_id,
                            event.bundle_id,
                            metric.name,
                            metric.value,
                            metric.unit,
                            metric.step,
                            json.dumps(metric.dimensions, sort_keys=True),
                        ),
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

    def query_metrics(
        self,
        *,
        name: str | None = None,
        rollout_id: str | None = None,
        bundle_id: str | None = None,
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

