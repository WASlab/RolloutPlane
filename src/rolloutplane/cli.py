"""Small operational CLI; automation should use the Python or gRPC API."""

from __future__ import annotations

import asyncio
from pathlib import Path

import typer

from rolloutplane.client import RemoteRolloutPlane
from rolloutplane.models import Checkpoint, EventType, InferenceBundle, RunStatus, TrainingRun
from rolloutplane.registry import SQLiteStore
from rolloutplane.telemetry import RunArchiveExporter, verify_run_archive

app = typer.Typer(no_args_is_help=True)


@app.command()
def health(
    target: str = "127.0.0.1:50051",
    secure: bool | None = None,
    server_name_override: str | None = None,
    root_certificate: Path | None = None,
    client_private_key: Path | None = None,
    client_certificate_chain: Path | None = None,
) -> None:
    root_bytes = root_certificate.read_bytes() if root_certificate is not None else None
    private_key_bytes = (
        client_private_key.read_bytes() if client_private_key is not None else None
    )
    certificate_chain_bytes = (
        client_certificate_chain.read_bytes()
        if client_certificate_chain is not None
        else None
    )

    async def check() -> None:
        async with RemoteRolloutPlane(
            target,
            root_certificates=root_bytes,
            client_private_key=private_key_bytes,
            client_certificate_chain=certificate_chain_bytes,
            secure=secure,
            server_name_override=server_name_override,
        ) as client:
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


@app.command("create-run")
def create_run(
    name: str,
    algorithm: str,
    model: str,
    environment: str,
    database: Path = Path(".rolloutplane/state.db"),
) -> None:
    with SQLiteStore(database) as store:
        run = store.register_run(
            TrainingRun(
                name=name,
                algorithm=algorithm,
                model=model,
                environment=environment,
            )
        )
    typer.echo(run.model_dump_json())


@app.command("set-run-status")
def set_run_status(
    run_id: str,
    status: RunStatus,
    database: Path = Path(".rolloutplane/state.db"),
) -> None:
    with SQLiteStore(database) as store:
        run = store.update_run_status(run_id, status)
    typer.echo(run.model_dump_json())


@app.command("runs")
def runs(
    status: RunStatus | None = None,
    database: Path = Path(".rolloutplane/state.db"),
    limit: int = 100,
    cursor: str | None = None,
) -> None:
    with SQLiteStore(database) as store:
        page = store.list_runs_page(status=status, limit=limit, cursor=cursor)
    for run in page.items:
        typer.echo(run.model_dump_json())
    if page.next_cursor:
        typer.echo(f"next_cursor={page.next_cursor}", err=True)


@app.command("register-checkpoint")
def register_checkpoint(
    checkpoint_file: Path,
    database: Path = Path(".rolloutplane/state.db"),
) -> None:
    checkpoint = Checkpoint.model_validate_json(checkpoint_file.read_text(encoding="utf-8"))
    with SQLiteStore(database) as store:
        registered = store.register_checkpoint(checkpoint)
    typer.echo(registered.checkpoint_id)


@app.command("metrics")
def metrics(
    name: str | None = None,
    run_id: str | None = None,
    rollout_id: str | None = None,
    bundle_id: str | None = None,
    database: Path = Path(".rolloutplane/state.db"),
    limit: int = 1000,
    cursor: str | None = None,
) -> None:
    with SQLiteStore(database) as store:
        page = store.query_metrics_page(
            run_id=run_id,
            name=name,
            rollout_id=rollout_id,
            bundle_id=bundle_id,
            limit=limit,
            cursor=cursor,
        )
    for record in page.items:
        typer.echo(record.model_dump_json())
    if page.next_cursor:
        typer.echo(f"next_cursor={page.next_cursor}", err=True)


@app.command("events")
def events(
    run_id: str | None = None,
    rollout_id: str | None = None,
    event_type: EventType | None = None,
    bundle_id: str | None = None,
    database: Path = Path(".rolloutplane/state.db"),
    limit: int = 1000,
    cursor: str | None = None,
) -> None:
    with SQLiteStore(database) as store:
        page = store.list_events_page(
            run_id=run_id,
            rollout_id=rollout_id,
            event_type=event_type,
            bundle_id=bundle_id,
            limit=limit,
            cursor=cursor,
        )
    for event in page.items:
        typer.echo(event.model_dump_json())
    if page.next_cursor:
        typer.echo(f"next_cursor={page.next_cursor}", err=True)


@app.command("stats")
def stats(database: Path = Path(".rolloutplane/state.db")) -> None:
    with SQLiteStore(database) as store:
        snapshot = store.stats()
    typer.echo(snapshot.model_dump_json())


@app.command("integrity-check")
def integrity_check(database: Path = Path(".rolloutplane/state.db")) -> None:
    with SQLiteStore(database) as store:
        result = store.integrity_check()
    typer.echo(result)
    if result != "ok":
        raise typer.Exit(code=1)


@app.command("readiness-check")
def readiness_check(database: Path = Path(".rolloutplane/state.db")) -> None:
    if not database.is_file():
        typer.echo("not ready")
        raise typer.Exit(code=1)
    with SQLiteStore(database) as store:
        ready = store.readiness_check()
    typer.echo("ready" if ready else "not ready")
    if not ready:
        raise typer.Exit(code=1)


@app.command("backup")
def backup(
    destination: Path,
    database: Path = Path(".rolloutplane/state.db"),
    overwrite: bool = False,
) -> None:
    with SQLiteStore(database) as store:
        written = store.backup(destination, overwrite=overwrite)
    typer.echo(written)


@app.command("export-run")
def export_run(
    run_id: str,
    destination: Path,
    database: Path = Path(".rolloutplane/state.db"),
    overwrite: bool = False,
) -> None:
    with SQLiteStore(database) as store:
        manifest = RunArchiveExporter(store).export(run_id, destination, overwrite=overwrite)
    typer.echo(manifest.model_dump_json())


@app.command("verify-archive")
def verify_archive(archive: Path) -> None:
    typer.echo(verify_run_archive(archive).model_dump_json())
