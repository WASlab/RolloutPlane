"""Portable JSONL export for research analysis and visualization."""

from __future__ import annotations

import threading
from collections.abc import Iterable
from pathlib import Path

from rolloutplane.models import RolloutEvent


class JsonlExporter:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def export(self, events: Iterable[RolloutEvent]) -> int:
        lines = [event.model_dump_json() + "\n" for event in events]
        if not lines:
            return 0
        with self._lock, self.path.open("a", encoding="utf-8", newline="\n") as stream:
            stream.writelines(lines)
        return len(lines)

