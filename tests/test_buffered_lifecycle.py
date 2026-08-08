from __future__ import annotations

import asyncio

import pytest

from rolloutplane.ledger import BufferedEventWriter
from rolloutplane.models import EventType, MetricPoint, RolloutEvent


def _event() -> RolloutEvent:
    return RolloutEvent(event_type=EventType.CUSTOM)


async def test_close_is_concurrent_idempotent_and_rejects_new_events() -> None:
    entered = asyncio.Event()
    release = asyncio.Event()
    written: list[RolloutEvent] = []

    async def append(events: list[RolloutEvent]) -> int:
        entered.set()
        await release.wait()
        written.extend(events)
        return len(events)

    writer = BufferedEventWriter(append, batch_size=1, capacity=1)
    await writer.emit(_event())
    await entered.wait()

    first_close = asyncio.create_task(writer.close())
    await asyncio.sleep(0)
    second_close = asyncio.create_task(writer.close())

    with pytest.raises(RuntimeError, match="closing or closed"):
        await writer.emit(_event())
    with pytest.raises(RuntimeError, match="closing or closed"):
        writer.try_emit(_event())

    release.set()
    await asyncio.wait_for(asyncio.gather(first_close, second_close), timeout=1)
    await writer.close()
    assert len(written) == 1


async def test_close_waits_for_emit_admitted_before_shutdown() -> None:
    entered = asyncio.Event()
    release = asyncio.Event()
    written: list[RolloutEvent] = []

    async def append(events: list[RolloutEvent]) -> int:
        entered.set()
        await release.wait()
        written.extend(events)
        return len(events)

    writer = BufferedEventWriter(append, batch_size=1, capacity=1)
    await writer.emit(_event())
    await entered.wait()
    await writer.emit(_event())
    blocked_emit = asyncio.create_task(writer.emit(_event()))
    await asyncio.sleep(0)
    assert not blocked_emit.done()

    close = asyncio.create_task(writer.close())
    await asyncio.sleep(0)
    with pytest.raises(RuntimeError, match="closing or closed"):
        await writer.emit(_event())

    release.set()
    await asyncio.wait_for(asyncio.gather(blocked_emit, close), timeout=1)
    assert len(written) == 3


async def test_cancelling_blocked_emit_cleans_queue_put_task() -> None:
    entered = asyncio.Event()
    release = asyncio.Event()

    async def append(events: list[RolloutEvent]) -> int:
        entered.set()
        await release.wait()
        return len(events)

    writer = BufferedEventWriter(append, batch_size=1, capacity=1)
    await writer.emit(_event())
    await entered.wait()
    await writer.emit(_event())
    blocked_emit = asyncio.create_task(writer.emit(_event()))
    await asyncio.sleep(0)

    blocked_emit.cancel()
    with pytest.raises(asyncio.CancelledError):
        await blocked_emit
    assert not any(
        task.get_name() == "rolloutplane-event-writer-put" and not task.done()
        for task in asyncio.all_tasks()
    )

    release.set()
    await asyncio.wait_for(writer.close(), timeout=1)


async def test_flush_started_before_close_completes_without_racing_sentinel() -> None:
    entered = asyncio.Event()
    release = asyncio.Event()

    async def append(events: list[RolloutEvent]) -> int:
        entered.set()
        await release.wait()
        return len(events)

    writer = BufferedEventWriter(append, batch_size=1, capacity=1)
    await writer.emit(_event())
    await entered.wait()
    flush = asyncio.create_task(writer.flush())
    await asyncio.sleep(0)
    close = asyncio.create_task(writer.close())

    release.set()
    await asyncio.wait_for(asyncio.gather(flush, close), timeout=1)
    await writer.flush()


async def test_worker_failure_unblocks_flush_and_concurrent_close() -> None:
    entered = asyncio.Event()
    release = asyncio.Event()

    async def append(events: list[RolloutEvent]) -> int:
        entered.set()
        await release.wait()
        raise ConnectionError("permanent")

    writer = BufferedEventWriter(
        append,
        batch_size=1,
        capacity=1,
        max_attempts=1,
    )
    await writer.emit(_event())
    await entered.wait()
    flush = asyncio.create_task(writer.flush())
    await asyncio.sleep(0)
    closes = [asyncio.create_task(writer.close()) for _ in range(2)]
    release.set()

    results = await asyncio.wait_for(
        asyncio.gather(flush, *closes, return_exceptions=True),
        timeout=1,
    )
    assert all(isinstance(result, RuntimeError) for result in results)
    with pytest.raises(RuntimeError, match="event writer failed"):
        await writer.close()


async def test_cancelling_one_close_waiter_does_not_cancel_shared_shutdown() -> None:
    entered = asyncio.Event()
    release = asyncio.Event()

    async def append(events: list[RolloutEvent]) -> int:
        entered.set()
        await release.wait()
        return len(events)

    writer = BufferedEventWriter(append, batch_size=1, capacity=1)
    await writer.emit(_event())
    await entered.wait()

    waiter = asyncio.create_task(writer.close())
    await asyncio.sleep(0)
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter

    release.set()
    await asyncio.wait_for(writer.close(), timeout=1)


async def test_writer_snapshots_mutable_evidence_at_admission() -> None:
    written: list[RolloutEvent] = []

    async def append(events: list[RolloutEvent]) -> int:
        written.extend(events)
        return len(events)

    payload = {"diagnosis": {"cause": "power"}}
    dimensions = {"task": "repair"}
    event = RolloutEvent(
        event_type=EventType.CUSTOM,
        payload=payload,
        metrics=(MetricPoint(name="quality", value=1.0, dimensions=dimensions),),
    )
    writer = BufferedEventWriter(append, batch_size=8, flush_interval_seconds=60)
    await writer.emit(event)
    payload["diagnosis"]["cause"] = "mutated"
    dimensions["task"] = "mutated"
    event.payload["diagnosis"]["cause"] = "also-mutated"
    event.metrics[0].dimensions["task"] = "also-mutated"
    await writer.close()

    assert written[0].payload == {"diagnosis": {"cause": "power"}}
    assert written[0].metrics[0].dimensions == {"task": "repair"}
