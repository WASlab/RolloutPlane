"""RolloutPlane daemon entry point."""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

import grpc

from rolloutplane.contracts.proto import rolloutplane_pb2_grpc as rpc
from rolloutplane.registry import SQLiteStore
from rolloutplane.server.service import RolloutPlaneService


async def serve(
    database: str | Path,
    listen: str,
    *,
    tls_certificate: str | Path | None = None,
    tls_private_key: str | Path | None = None,
    tls_client_ca: str | Path | None = None,
) -> None:
    store = SQLiteStore(database)
    server = grpc.aio.server(
        options=(
            ("grpc.max_receive_message_length", 64 * 1024 * 1024),
            ("grpc.max_send_message_length", 64 * 1024 * 1024),
        )
    )
    rpc.add_RolloutPlaneServicer_to_server(  # type: ignore[no-untyped-call]
        RolloutPlaneService(store), server
    )
    if (tls_certificate is None) != (tls_private_key is None):
        store.close()
        raise ValueError("TLS certificate and private key must be provided together")
    if tls_certificate and tls_private_key:
        certificate_chain, private_key = await asyncio.gather(
            asyncio.to_thread(Path(tls_certificate).read_bytes),
            asyncio.to_thread(Path(tls_private_key).read_bytes),
        )
        root_certificates = (
            await asyncio.to_thread(Path(tls_client_ca).read_bytes)
            if tls_client_ca
            else None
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
    print(f"rolloutplaned listening on {listen}")
    try:
        await server.wait_for_termination()
    finally:
        await server.stop(grace=5)
        store.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the RolloutPlane gRPC service")
    parser.add_argument("--database", default=".rolloutplane/state.db")
    parser.add_argument("--listen", default="127.0.0.1:50051")
    parser.add_argument("--tls-certificate")
    parser.add_argument("--tls-private-key")
    parser.add_argument("--tls-client-ca")
    args = parser.parse_args()
    asyncio.run(
        serve(
            args.database,
            args.listen,
            tls_certificate=args.tls_certificate,
            tls_private_key=args.tls_private_key,
            tls_client_ca=args.tls_client_ca,
        )
    )


if __name__ == "__main__":
    main()
