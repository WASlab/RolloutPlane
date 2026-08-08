"""Opaque, versioned, query-bound cursors for SQLite keyset pagination."""

from __future__ import annotations

import base64
import hashlib
import json
from collections.abc import Mapping
from typing import Any


def _scope_digest(scope: Mapping[str, Any] | None) -> str:
    canonical = json.dumps(scope or {}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()[:24]


def encode_cursor(
    kind: str,
    *values: str | int,
    scope: Mapping[str, Any] | None = None,
) -> str:
    body = json.dumps(
        {"v": 1, "k": kind, "s": _scope_digest(scope), "p": values},
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return base64.urlsafe_b64encode(body).decode().rstrip("=")


def decode_cursor(
    cursor: str,
    kind: str,
    value_count: int,
    *,
    scope: Mapping[str, Any] | None = None,
) -> tuple[Any, ...]:
    try:
        padding = "=" * (-len(cursor) % 4)
        body = json.loads(base64.urlsafe_b64decode(cursor + padding))
    except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("invalid pagination cursor") from error
    if (
        not isinstance(body, dict)
        or body.get("v") != 1
        or body.get("k") != kind
        or body.get("s") != _scope_digest(scope)
        or not isinstance(body.get("p"), list)
        or len(body["p"]) != value_count
    ):
        raise ValueError("pagination cursor does not match this query")
    return tuple(body["p"])
