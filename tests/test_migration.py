from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from rolloutplane.models import InferenceBundle, RuntimeComponent
from rolloutplane.registry import SQLiteStore


def test_v1_database_is_migrated_in_place(tmp_path: Path) -> None:
    database = tmp_path / "v1.db"
    connection = sqlite3.connect(database)
    connection.executescript(
        """
        CREATE TABLE bundles (
            bundle_id TEXT PRIMARY KEY, created_at_ns INTEGER NOT NULL, body_json TEXT NOT NULL
        );
        CREATE TABLE bundle_aliases (
            alias TEXT PRIMARY KEY, bundle_id TEXT NOT NULL REFERENCES bundles(bundle_id),
            promoted_at_ns INTEGER NOT NULL
        );
        CREATE TABLE leases (
            lease_id TEXT PRIMARY KEY, rollout_id TEXT NOT NULL UNIQUE,
            bundle_id TEXT NOT NULL REFERENCES bundles(bundle_id), worker_id TEXT NOT NULL,
            acquired_at_ns INTEGER NOT NULL, expires_at_ns INTEGER NOT NULL,
            status TEXT NOT NULL, body_json TEXT NOT NULL
        );
        CREATE TABLE events (
            event_id TEXT PRIMARY KEY, event_type TEXT NOT NULL, occurred_at_ns INTEGER NOT NULL,
            rollout_id TEXT, lease_id TEXT, bundle_id TEXT, worker_id TEXT,
            sequence INTEGER, body_json TEXT NOT NULL
        );
        CREATE TABLE metrics (
            event_id TEXT NOT NULL REFERENCES events(event_id), ordinal INTEGER NOT NULL,
            occurred_at_ns INTEGER NOT NULL, rollout_id TEXT, bundle_id TEXT,
            name TEXT NOT NULL, value REAL NOT NULL, unit TEXT NOT NULL, step INTEGER,
            dimensions_json TEXT NOT NULL, PRIMARY KEY(event_id, ordinal)
        );
        PRAGMA user_version=1;
        """
    )
    legacy_bundle = InferenceBundle(
        target=RuntimeComponent(name="legacy-target", version="1"),
        tokenizer=RuntimeComponent(name="legacy-tokenizer", version="1"),
        engine=RuntimeComponent(name="legacy-engine", version="1"),
    )
    legacy_body = legacy_bundle.model_dump(mode="json")
    legacy_body.pop("policy_step")
    connection.execute(
        "INSERT INTO bundles(bundle_id, created_at_ns, body_json) VALUES (?, ?, ?)",
        (
            legacy_bundle.bundle_id,
            legacy_bundle.created_at_ns,
            json.dumps(legacy_body, sort_keys=True, separators=(",", ":")),
        ),
    )
    connection.commit()
    connection.close()

    with SQLiteStore(database) as store:
        assert store.stats().schema_version == 3
        assert store.get_bundle(legacy_bundle.bundle_id or "") == legacy_bundle
        for table in ("leases", "events", "metrics"):
            columns = {
                row[1]
                for row in store._connection.execute(  # noqa: SLF001 - migration assertion
                    f"PRAGMA table_info({table})"
                ).fetchall()
            }
            assert "run_id" in columns


def test_future_schema_is_rejected_without_mutation(tmp_path: Path) -> None:
    database = tmp_path / "future.db"
    connection = sqlite3.connect(database)
    connection.execute("CREATE TABLE sentinel(value TEXT NOT NULL)")
    connection.execute("INSERT INTO sentinel(value) VALUES ('untouched')")
    connection.execute("PRAGMA user_version=4")
    connection.commit()
    connection.close()

    with pytest.raises(RuntimeError, match="newer than supported"):
        SQLiteStore(database)

    connection = sqlite3.connect(database)
    try:
        assert connection.execute("PRAGMA user_version").fetchone()[0] == 4
        assert connection.execute("SELECT value FROM sentinel").fetchone()[0] == "untouched"
    finally:
        connection.close()


def test_early_v2_database_is_repaired_before_advancing_to_v3(tmp_path: Path) -> None:
    database = tmp_path / "early-v2.db"
    with SQLiteStore(database):
        pass
    connection = sqlite3.connect(database)
    connection.execute("DROP TABLE bundle_promotions")
    connection.execute("PRAGMA user_version=2")
    connection.commit()
    connection.close()

    with SQLiteStore(database) as store:
        assert store.stats().schema_version == 3
        tables = {
            row[0]
            for row in store._connection.execute(  # noqa: SLF001 - migration assertion
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        assert "bundle_promotions" in tables


def test_new_unpinned_bundle_is_rejected_after_migration(tmp_path: Path) -> None:
    with SQLiteStore(tmp_path / "fresh.db") as store:
        bundle = InferenceBundle(
            target=RuntimeComponent(name="target", version="1"),
            tokenizer=RuntimeComponent(name="tokenizer", version="1"),
            engine=RuntimeComponent(name="engine", version="1"),
            policy_step=0,
            sampling={
                "temperature": 1.0,
                "top_p": 1.0,
                "logprobs": True,
                "max_completion_tokens": 128,
            },
        )
        with pytest.raises(ValueError, match="content digest"):
            store.register_bundle(bundle)
