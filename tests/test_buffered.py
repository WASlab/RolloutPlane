from __future__ import annotations

import asyncio

import pytest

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
    assert writer.stats.dropped == 1


async def test_writer_retries_and_flushes() -> None:
    attempts = 0
    batches: list[list[RolloutEvent]] = []

    async def append(events: list[RolloutEvent]) -> int:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise ConnectionError("temporary")
        batches.append(events)
        return len(events)

    writer = BufferedEventWriter(
        append,
        batch_size=4,
        flush_interval_seconds=1,
        retry_base_seconds=0,
    )
    await writer.emit(RolloutEvent(event_type=EventType.CUSTOM))
    await writer.flush()
    assert len(batches) == 1
    assert writer.stats.written == 1
    assert writer.stats.retries == 1
    await writer.close()


async def test_reliable_emit_does_not_deadlock_when_consumer_fails() -> None:
    release = asyncio.Event()

    async def append(events: list[RolloutEvent]) -> int:
        await release.wait()
        raise ConnectionError("permanent")

    writer = BufferedEventWriter(
        append,
        batch_size=1,
        flush_interval_seconds=1,
        capacity=1,
        max_attempts=1,
    )
    await writer.emit(RolloutEvent(event_type=EventType.CUSTOM))
    await asyncio.sleep(0)
    await writer.emit(RolloutEvent(event_type=EventType.CUSTOM))
    blocked = asyncio.create_task(writer.emit(RolloutEvent(event_type=EventType.CUSTOM)))
    release.set()
    with pytest.raises(RuntimeError, match="event writer failed"):
        await asyncio.wait_for(blocked, timeout=1)
