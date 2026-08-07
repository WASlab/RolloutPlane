from __future__ import annotations

import asyncio

from rolloutplane.ledger import BufferedEventWriter
from rolloutplane.models import EventType, RolloutEvent


async def test_buffered_writer_batches() -> None:
    batches: list[list[RolloutEvent]] = []

    async def append(events: list[RolloutEvent]) -> int:
        batches.append(events)
        return len(events)

    writer = BufferedEventWriter(append, batch_size=4, flush_interval_seconds=1)
    for _ in range(8):
        await writer.emit(RolloutEvent(event_type=EventType.CUSTOM))
    await writer.close()
    assert [len(batch) for batch in batches] == [4, 4]


async def test_try_emit_drops_optional_event_instead_of_blocking() -> None:
    release = asyncio.Event()

    async def append(events: list[RolloutEvent]) -> int:
        await release.wait()
        return len(events)

    writer = BufferedEventWriter(
        append,
        batch_size=1,
        flush_interval_seconds=1,
        capacity=1,
    )
    await writer.start()
    assert writer.try_emit(RolloutEvent(event_type=EventType.CUSTOM))
    await asyncio.sleep(0)
    assert writer.try_emit(RolloutEvent(event_type=EventType.CUSTOM))
    assert not writer.try_emit(RolloutEvent(event_type=EventType.CUSTOM))
    release.set()
    await writer.close()
