from __future__ import annotations

from typing import Any, cast

import grpc
import pytest

from rolloutplane.registry import SQLiteStore
from rolloutplane.server.service import (
    AuthorizationPolicy,
    ClientRole,
    RolloutPlaneService,
)


class FakeContext:
    def __init__(self, identity: str | None) -> None:
        self.identity = identity
        self.aborts: list[grpc.StatusCode] = []

    def auth_context(self) -> dict[str, tuple[bytes, ...]]:
        if self.identity is None:
            return {}
        return {"x509_common_name": (self.identity.encode(),)}

    async def abort(self, code: grpc.StatusCode, details: str) -> None:
        del details
        self.aborts.append(code)
        raise PermissionError(code.name)


def _context(identity: str | None) -> grpc.aio.ServicerContext[Any, Any]:
    return cast(grpc.aio.ServicerContext[Any, Any], FakeContext(identity))


async def test_mtls_identity_roles_enforce_rpc_capability_order() -> None:
    policy = AuthorizationPolicy(
        {
            "reader": ClientRole.READER,
            "worker": ClientRole.WORKER,
            "admin": ClientRole.ADMIN,
        }
    )
    with SQLiteStore() as store:
        service = RolloutPlaneService(store, authorization=policy)
        await service._authorize(_context("worker"), ClientRole.READER)  # noqa: SLF001
        await service._authorize(_context("admin"), ClientRole.ADMIN)  # noqa: SLF001
        with pytest.raises(PermissionError, match="PERMISSION_DENIED"):
            await service._authorize(_context("reader"), ClientRole.WORKER)  # noqa: SLF001
        with pytest.raises(PermissionError, match="UNAUTHENTICATED"):
            await service._authorize(_context(None), ClientRole.READER)  # noqa: SLF001


def test_authorization_policy_rejects_an_empty_identity_map() -> None:
    with pytest.raises(ValueError, match="at least one"):
        AuthorizationPolicy({})
