"""Optional non-blocking event batching for remote or high-frequency producers."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable

from rolloutplane.models import RolloutEvent

AppendCallback = Callable[[list[RolloutEvent]], Awaitable[int]]


class BufferedEventWriter:
    """Bounded async buffer with explicit backpressure and deterministic flush."""

    def __init__(
        self,
        append: AppendCallback,
        *,
        batch_size: int = 128,
        flush_interval_seconds: float = 0.05,
        capacity: int = 8192,
    ) -> None:
        if batch_size <= 0 or flush_interval_seconds <= 0 or capacity < batch_size:
            raise ValueError("invalid buffering configuration")
        self._append = append
        self._batch_size = batch_size
        self._flush_interval = flush_interval_seconds
        self._queue: asyncio.Queue[RolloutEvent | None] = asyncio.Queue(capacity)
        self._task: asyncio.Task[None] | None = None
        self._failure: BaseException | None = None

    async def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._run(), name="rolloutplane-event-writer")

    async def emit(self, event: RolloutEvent) -> None:
        """Reliably enqueue an event, applying backpressure if the buffer is full."""
        if self._failure:
            raise RuntimeError("event writer failed") from self._failure
        if self._task is None:
            await self.start()
        await self._queue.put(event)

    def try_emit(self, event: RolloutEvent) -> bool:
        """Enqueue optional telemetry without adding producer wall-clock latency."""
        if self._failure:
            raise RuntimeError("event writer failed") from self._failure
        if self._task is None:
            raise RuntimeError("start the writer before using try_emit")
        try:
            self._queue.put_nowait(event)
        except asyncio.QueueFull:
            return False
        return True

    async def close(self) -> None:
        if self._task is None:
            return
        await self._queue.put(None)
        await self._task
        self._task = None
        if self._failure:
            raise RuntimeError("event writer failed") from self._failure

    async def _run(self) -> None:
        try:
            closing = False
            while not closing:
                first = await self._queue.get()
                if first is None:
                    break
                pending = [first]
                loop = asyncio.get_running_loop()
                deadline = loop.time() + self._flush_interval
                while len(pending) < self._batch_size:
                    remaining = deadline - loop.time()
                    if remaining <= 0:
                        break
                    try:
                        item = await asyncio.wait_for(self._queue.get(), timeout=remaining)
                    except TimeoutError:
                        break
                    if item is None:
                        closing = True
                        break
                    pending.append(item)
                await self._append(pending)
        except BaseException as error:
            self._failure = error
            raise
