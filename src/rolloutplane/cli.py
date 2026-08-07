"""Small operational CLI; automation should use the Python or gRPC API."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import typer

from rolloutplane.client import RemoteRolloutPlane
from rolloutplane.models import InferenceBundle
from rolloutplane.registry import SQLiteStore

app = typer.Typer(no_args_is_help=True)


@app.command()
def health(target: str = "127.0.0.1:50051") -> None:
    async def check() -> None:
        async with RemoteRolloutPlane(target) as client:
            status, version = await client.health()
            typer.echo(f"{status} rolloutplane/{version}")

    asyncio.run(check())


@app.command("register-bundle")
def register_bundle(
    bundle_file: Path,
    database: Path = Path(".rolloutplane/state.db"),
) -> None:
    bundle = InferenceBundle.model_validate_json(bundle_file.read_text(encoding="utf-8"))
    with SQLiteStore(database) as store:
        registered = store.register_bundle(bundle)
    typer.echo(registered.bundle_id)


@app.command("metrics")
def metrics(
    name: str | None = None,
    rollout_id: str | None = None,
    database: Path = Path(".rolloutplane/state.db"),
    limit: int = 1000,
) -> None:
    with SQLiteStore(database) as store:
        rows = store.query_metrics(name=name, rollout_id=rollout_id, limit=limit)
    for occurred_at_ns, row_rollout_id, bundle_id, metric in rows:
        typer.echo(
            json.dumps(
                {
                    "occurred_at_ns": occurred_at_ns,
                    "rollout_id": row_rollout_id,
                    "bundle_id": bundle_id,
                    "metric": metric.model_dump(mode="json"),
                },
                separators=(",", ":"),
            )
        )

