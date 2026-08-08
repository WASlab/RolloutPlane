"""RolloutPlane daemon entry point."""

from __future__ import annotations

import argparse
import asyncio
import signal
import threading
from pathlib import Path
from typing import Any

import grpc

from rolloutplane.contracts.proto import rolloutplane_pb2_grpc as rpc
from rolloutplane.registry import SQLiteStore
from rolloutplane.server.service import AuthorizationPolicy, ClientRole, RolloutPlaneService


def _role_policy(
    *, admin_identities: list[str], worker_identities: list[str], reader_identities: list[str]
) -> AuthorizationPolicy:
    identities: dict[str, ClientRole] = {}
    for role, values in (
        (ClientRole.READER, reader_identities),
        (ClientRole.WORKER, worker_identities),
        (ClientRole.ADMIN, admin_identities),
    ):
        for value in values:
            if not value.strip():
                raise ValueError("client certificate identity must not be empty")
            existing = identities.get(value)
            if existing is not None and existing != role:
                raise ValueError(f"client identity has multiple roles: {value}")
            identities[value] = role
    return AuthorizationPolicy(identities)


async def serve(
    database: str | Path,
    listen: str,
    *,
    tls_certificate: str | Path | None = None,
    tls_private_key: str | Path | None = None,
    tls_client_ca: str | Path | None = None,
    maximum_concurrent_rpcs: int = 64,
    maximum_message_mib: int = 4,
    maximum_batch_items: int = 256,
    maximum_batch_mib: int = 2,
    shutdown_grace_seconds: float = 5,
    admin_identities: list[str] | None = None,
    worker_identities: list[str] | None = None,
    reader_identities: list[str] | None = None,
    allow_insecure_nonloopback: bool = False,
) -> None:
    if (
        maximum_concurrent_rpcs <= 0
        or maximum_message_mib <= 0
        or maximum_batch_items <= 0
        or maximum_batch_mib <= 0
    ):
        raise ValueError("server limits must be positive")
    if shutdown_grace_seconds < 0:
        raise ValueError("shutdown grace must be non-negative")
    store = SQLiteStore(database)
    maximum_message_bytes = maximum_message_mib * 1024 * 1024
    server = grpc.aio.server(
        options=(
            ("grpc.max_receive_message_length", maximum_message_bytes),
            ("grpc.max_send_message_length", maximum_message_bytes),
            ("grpc.keepalive_time_ms", 30_000),
            ("grpc.keepalive_timeout_ms", 10_000),
            ("grpc.http2.max_pings_without_data", 2),
        ),
        maximum_concurrent_rpcs=maximum_concurrent_rpcs,
    )
    if (tls_certificate is None) != (tls_private_key is None):
        store.close()
        raise ValueError("TLS certificate and private key must be provided together")
    if tls_client_ca is not None and tls_certificate is None:
        store.close()
        raise ValueError("a client CA requires a TLS certificate and private key")
    listen_host = listen.rsplit(":", 1)[0].strip("[]").lower()
    if (
        tls_certificate is None
        and listen_host not in {"127.0.0.1", "localhost", "::1"}
        and not allow_insecure_nonloopback
    ):
        store.close()
        raise ValueError(
            "plaintext non-loopback listen requires --allow-insecure-nonloopback"
        )
    authorization = None
    if tls_client_ca is not None:
        authorization = _role_policy(
            admin_identities=admin_identities or ["rolloutplane-admin"],
            worker_identities=worker_identities or ["rolloutplane-worker"],
            reader_identities=reader_identities or ["rolloutplane-reader"],
        )
    rpc.add_RolloutPlaneServicer_to_server(  # type: ignore[no-untyped-call]
        RolloutPlaneService(
            store,
            authorization=authorization,
            maximum_batch_items=maximum_batch_items,
            maximum_batch_bytes=maximum_batch_mib * 1024 * 1024,
        ),
        server,
    )
    if tls_certificate and tls_private_key:
        certificate_chain, private_key = await asyncio.gather(
            asyncio.to_thread(Path(tls_certificate).read_bytes),
            asyncio.to_thread(Path(tls_private_key).read_bytes),
        )
        root_certificates = (
            await asyncio.to_thread(Path(tls_client_ca).read_bytes) if tls_client_ca else None
        )
        credentials = grpc.ssl_server_credentials(
            [(private_key, certificate_chain)],
            root_certificates=root_certificates,
            require_client_auth=root_certificates is not None,
        )
        bound_port = server.add_secure_port(listen, credentials)
    else:
        bound_port = server.add_insecure_port(listen)
    if bound_port == 0:
        store.close()
        raise RuntimeError(f"unable to bind gRPC server to {listen}")
    await server.start()
    print(f"rolloutplaned listening on {listen}", flush=True)
    stop_requested = asyncio.Event()
    loop = asyncio.get_running_loop()
    installed_loop_signals: list[signal.Signals] = []
    previous_handlers: dict[signal.Signals, Any] = {}
    if threading.current_thread() is threading.main_thread():
        for signum in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(signum, stop_requested.set)
                installed_loop_signals.append(signum)
            except (NotImplementedError, RuntimeError):
                previous_handlers[signum] = signal.getsignal(signum)

                def request_stop(
                    _signum: int,
                    _frame: object,
                    *,
                    event_loop: asyncio.AbstractEventLoop = loop,
                ) -> None:
                    event_loop.call_soon_threadsafe(stop_requested.set)

                signal.signal(signum, request_stop)
    termination = asyncio.create_task(
        server.wait_for_termination(), name="rolloutplane-grpc-termination"
    )
    requested = asyncio.create_task(stop_requested.wait(), name="rolloutplane-signal-wait")
    try:
        await asyncio.wait({termination, requested}, return_when=asyncio.FIRST_COMPLETED)
    finally:
        requested.cancel()
        await server.stop(grace=shutdown_grace_seconds)
        if not termination.done():
            termination.cancel()
        await asyncio.gather(termination, requested, return_exceptions=True)
        for signum in installed_loop_signals:
            loop.remove_signal_handler(signum)
        for signum, previous in previous_handlers.items():
            signal.signal(signum, previous)
        store.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the RolloutPlane gRPC service")
    parser.add_argument("--database", default=".rolloutplane/state.db")
    parser.add_argument("--listen", default="127.0.0.1:50051")
    parser.add_argument("--tls-certificate")
    parser.add_argument("--tls-private-key")
    parser.add_argument("--tls-client-ca")
    parser.add_argument("--maximum-concurrent-rpcs", type=int, default=64)
    parser.add_argument("--maximum-message-mib", type=int, default=4)
    parser.add_argument("--maximum-batch-items", type=int, default=256)
    parser.add_argument("--maximum-batch-mib", type=int, default=2)
    parser.add_argument("--shutdown-grace-seconds", type=float, default=5)
    parser.add_argument("--admin-client-identity", action="append")
    parser.add_argument("--worker-client-identity", action="append")
    parser.add_argument("--reader-client-identity", action="append")
    parser.add_argument("--allow-insecure-nonloopback", action="store_true")
    args = parser.parse_args()
    asyncio.run(
        serve(
            args.database,
            args.listen,
            tls_certificate=args.tls_certificate,
            tls_private_key=args.tls_private_key,
            tls_client_ca=args.tls_client_ca,
            maximum_concurrent_rpcs=args.maximum_concurrent_rpcs,
            maximum_message_mib=args.maximum_message_mib,
            maximum_batch_items=args.maximum_batch_items,
            maximum_batch_mib=args.maximum_batch_mib,
            shutdown_grace_seconds=args.shutdown_grace_seconds,
            admin_identities=args.admin_client_identity,
            worker_identities=args.worker_client_identity,
            reader_identities=args.reader_client_identity,
            allow_insecure_nonloopback=args.allow_insecure_nonloopback,
        )
    )


if __name__ == "__main__":
    main()
