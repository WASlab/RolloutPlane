"""Exercise the real gRPC mTLS identity and role boundary with ephemeral keys."""

from __future__ import annotations

import argparse
import asyncio
import shutil
import subprocess
import tempfile
from collections.abc import Awaitable
from pathlib import Path

import grpc

from rolloutplane import InferenceBundle, RunStatus, RuntimeComponent, TrainingRun
from rolloutplane.client import RemoteRolloutPlane
from rolloutplane.contracts.proto import rolloutplane_pb2_grpc as rpc
from rolloutplane.registry import SQLiteStore
from rolloutplane.server.service import (
    AuthorizationPolicy,
    ClientRole,
    RolloutPlaneService,
)


def _run(openssl: str, *arguments: str) -> None:
    subprocess.run(
        [openssl, *arguments],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )


def _issue_certificate(
    openssl: str,
    directory: Path,
    name: str,
    common_name: str,
    *,
    server: bool = False,
) -> None:
    request = [
        "req",
        "-newkey",
        "rsa:2048",
        "-nodes",
        "-keyout",
        str(directory / f"{name}.key"),
        "-out",
        str(directory / f"{name}.csr"),
        "-subj",
        f"/CN={common_name}",
    ]
    if server:
        request.extend(
            ["-addext", "subjectAltName=DNS:rolloutplane,IP:127.0.0.1"]
        )
    _run(openssl, *request)
    sign = [
        "x509",
        "-req",
        "-in",
        str(directory / f"{name}.csr"),
        "-CA",
        str(directory / "ca.crt"),
        "-CAkey",
        str(directory / "ca.key"),
        "-CAcreateserial",
        "-out",
        str(directory / f"{name}.crt"),
        "-days",
        "1",
        "-sha256",
    ]
    if server:
        sign.extend(["-copy_extensions", "copy"])
    _run(openssl, *sign)


def _client(directory: Path, name: str, port: int) -> RemoteRolloutPlane:
    return RemoteRolloutPlane(
        f"127.0.0.1:{port}",
        secure=True,
        server_name_override="rolloutplane",
        root_certificates=(directory / "ca.crt").read_bytes(),
        client_private_key=(directory / f"{name}.key").read_bytes(),
        client_certificate_chain=(directory / f"{name}.crt").read_bytes(),
    )


def _default_openssl() -> str | None:
    discovered = shutil.which("openssl")
    if discovered:
        return discovered
    git_for_windows = Path(r"C:\Program Files\Git\usr\bin\openssl.exe")
    return str(git_for_windows) if git_for_windows.is_file() else None


async def _expect_status(
    awaitable: Awaitable[object], expected: grpc.StatusCode
) -> None:
    try:
        await awaitable
    except grpc.aio.AioRpcError as error:
        if error.code() != expected:
            raise AssertionError(
                f"expected {expected.name}, received {error.code().name}"
            ) from error
    else:
        raise AssertionError(f"RPC unexpectedly succeeded; expected {expected.name}")


async def _smoke(directory: Path) -> None:
    store = SQLiteStore(directory / "state.db")
    server = grpc.aio.server(maximum_concurrent_rpcs=16)
    authorization = AuthorizationPolicy(
        {
            "rolloutplane-reader": ClientRole.READER,
            "rolloutplane-worker": ClientRole.WORKER,
            "rolloutplane-admin": ClientRole.ADMIN,
        }
    )
    rpc.add_RolloutPlaneServicer_to_server(  # type: ignore[no-untyped-call]
        RolloutPlaneService(store, authorization=authorization), server
    )
    credentials = grpc.ssl_server_credentials(
        [
            (
                (directory / "server.key").read_bytes(),
                (directory / "server.crt").read_bytes(),
            )
        ],
        root_certificates=(directory / "ca.crt").read_bytes(),
        require_client_auth=True,
    )
    port = server.add_secure_port("127.0.0.1:0", credentials)
    if port == 0:
        raise RuntimeError("unable to bind the mTLS smoke server")
    await server.start()
    try:
        async with _client(directory, "reader", port) as reader:
            status, _ = await reader.health()
            if status != "serving":
                raise AssertionError(f"unexpected health status: {status}")
            await _expect_status(
                reader.register_run(
                    TrainingRun(
                        name="reader-must-not-write",
                        algorithm="smoke",
                        model="none",
                        environment="none",
                    )
                ),
                grpc.StatusCode.PERMISSION_DENIED,
            )

        async with _client(directory, "admin", port) as admin:
            run = await admin.register_run(
                TrainingRun(
                    name="admin-write",
                    algorithm="smoke",
                    model="none",
                    environment="none",
                )
            )
            bundle = await admin.register_bundle(
                InferenceBundle(
                    target=RuntimeComponent(
                        name="target", version="0", digest="sha256:target"
                    ),
                    tokenizer=RuntimeComponent(
                        name="tokenizer", version="0", digest="sha256:tokenizer"
                    ),
                    engine=RuntimeComponent(
                        name="engine", version="0", digest="sha256:engine"
                    ),
                    policy_step=0,
                    sampling={
                        "temperature": 1.0,
                        "top_p": 1.0,
                        "logprobs": True,
                        "max_completion_tokens": 16,
                    },
                )
            )

        async with _client(directory, "worker", port) as worker:
            lease = await worker.acquire_lease(
                rollout_id="mtls-smoke-rollout",
                bundle_id_or_alias=bundle.bundle_id or "",
                worker_id="mtls-smoke-worker",
            )
            await worker.release_lease(lease.lease_id)
            await _expect_status(
                worker.update_run_status(run.run_id, RunStatus.RUNNING),
                grpc.StatusCode.PERMISSION_DENIED,
            )

        async with _client(directory, "outsider", port) as outsider:
            await _expect_status(
                outsider.health(), grpc.StatusCode.UNAUTHENTICATED
            )
    finally:
        await server.stop(grace=1)
        store.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--openssl", default=_default_openssl())
    args = parser.parse_args()
    if not args.openssl:
        parser.error("OpenSSL is required for the mTLS smoke test")
    with tempfile.TemporaryDirectory(prefix="rolloutplane-mtls-") as temporary:
        directory = Path(temporary)
        _run(
            args.openssl,
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-keyout",
            str(directory / "ca.key"),
            "-out",
            str(directory / "ca.crt"),
            "-subj",
            "/CN=RolloutPlane Smoke CA",
            "-days",
            "1",
        )
        _issue_certificate(
            args.openssl, directory, "server", "rolloutplane", server=True
        )
        for name in ("reader", "worker", "admin", "outsider"):
            _issue_certificate(
                args.openssl, directory, name, f"rolloutplane-{name}"
            )
        asyncio.run(_smoke(directory))
    print("mTLS identity and role integration passed")


if __name__ == "__main__":
    main()
