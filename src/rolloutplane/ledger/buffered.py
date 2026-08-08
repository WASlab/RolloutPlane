"""Optional non-blocking event batching for remote or high-frequency producers."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from contextlib import suppress
from dataclasses import dataclass
from enum import Enum, auto

from rolloutplane.models import RolloutEvent

AppendCallback = Callable[[list[RolloutEvent]], Awaitable[int]]


@dataclass(frozen=True)
class WriterStats:
    enqueued: int
    written: int
    dropped: int
    batches: int
    retries: int


@dataclass
class _Flush:
    future: asyncio.Future[None]


class _WriterState(Enum):
    NEW = auto()
    RUNNING = auto()
    CLOSING = auto()
    CLOSED = auto()
    FAILED = auto()


QueueItem = RolloutEvent | _Flush | None


class BufferedEventWriter:
    """Bounded async buffer with retries, observable drops, and deterministic flush.

    The writer is single-use. Once shutdown begins, new events are rejected. Events
    whose enqueue operation started before shutdown are ordered before the shutdown
    marker and are therefore either appended or reported through a writer failure.
    """

    def __init__(
        self,
        append: AppendCallback,
        *,
        batch_size: int = 128,
        flush_interval_seconds: float = 0.05,
        capacity: int = 8192,
        max_attempts: int = 3,
        retry_base_seconds: float = 0.05,
    ) -> None:
        if batch_size <= 0 or flush_interval_seconds <= 0 or capacity < batch_size:
            raise ValueError("invalid buffering configuration")
        if max_attempts <= 0 or retry_base_seconds < 0:
            raise ValueError("invalid retry configuration")
        self._append = append
        self._batch_size = batch_size
        self._flush_interval = flush_interval_seconds
        self._max_attempts = max_attempts
        self._retry_base = retry_base_seconds
        self._queue: asyncio.Queue[QueueItem] = asyncio.Queue(capacity)
        self._task: asyncio.Task[None] | None = None
        self._close_task: asyncio.Task[None] | None = None
        self._state = _WriterState.NEW
        self._failure: BaseException | None = None
        self._inflight_enqueues = 0
        self._no_inflight_enqueues = asyncio.Event()
        self._no_inflight_enqueues.set()
        self._enqueued = 0
        self._written = 0
        self._dropped = 0
        self._batches = 0
        self._retries = 0

    @property
    def stats(self) -> WriterStats:
        return WriterStats(
            enqueued=self._enqueued,
            written=self._written,
            dropped=self._dropped,
            batches=self._batches,
            retries=self._retries,
        )

    def _raise_if_failed(self) -> None:
        if self._failure is not None:
            raise RuntimeError("event writer failed") from self._failure
        if self._task is not None and self._task.done() and not self._task.cancelled():
            error = self._task.exception()
            if error is not None:
                self._failure = error
                raise RuntimeError("event writer failed") from error

    def _require_accepting(self) -> None:
        self._raise_if_failed()
        if self._state is not _WriterState.RUNNING:
            raise RuntimeError("event writer is closing or closed")

    def _begin_enqueue(self) -> None:
        # asyncio.Queue is event-loop local. These state changes contain no await and
        # therefore form the low-overhead admission boundary with close().
        self._require_accepting()
        if self._inflight_enqueues == 0:
            self._no_inflight_enqueues.clear()
        self._inflight_enqueues += 1

    def _end_enqueue(self) -> None:
        self._inflight_enqueues -= 1
        if self._inflight_enqueues == 0:
            self._no_inflight_enqueues.set()

    async def start(self) -> None:
        self._raise_if_failed()
        if self._state is _WriterState.RUNNING:
            return
        if self._state is not _WriterState.NEW:
            raise RuntimeError("event writer is closing or closed")
        self._state = _WriterState.RUNNING
        self._task = asyncio.create_task(self._run(), name="rolloutplane-event-writer")
        self._task.add_done_callback(self._observe_worker_done)

    async def emit(self, event: RolloutEvent) -> None:
        """Reliably enqueue an event, applying backpressure if the buffer is full."""
        snapshot = RolloutEvent.model_validate_json(event.model_dump_json())
        self._raise_if_failed()
        if self._state is _WriterState.NEW:
            await self.start()
        self._begin_enqueue()
        try:
            await self._put_while_running(snapshot)
        finally:
            self._end_enqueue()
        self._enqueued += 1
        self._raise_if_failed()

    def try_emit(self, event: RolloutEvent) -> bool:
        """Enqueue optional telemetry without adding producer wall-clock latency."""
        snapshot = RolloutEvent.model_validate_json(event.model_dump_json())
        self._raise_if_failed()
        if self._state is _WriterState.NEW:
            raise RuntimeError("start the writer before using try_emit")
        self._require_accepting()
        try:
            self._queue.put_nowait(snapshot)
        except asyncio.QueueFull:
            self._dropped += 1
            return False
        self._enqueued += 1
        return True

    async def flush(self) -> None:
        """Wait until every event accepted before this call is durably appended."""
        self._raise_if_failed()
        if self._state is _WriterState.NEW:
            return
        if self._state in {_WriterState.CLOSING, _WriterState.CLOSED}:
            close_task = self._close_task
            if close_task is not None:
                await asyncio.shield(close_task)
            self._raise_if_failed()
            return

        future = asyncio.get_running_loop().create_future()
        self._begin_enqueue()
        try:
            await self._put_while_running(_Flush(future))
        finally:
            self._end_enqueue()

        task = self._task
        assert task is not None
        try:
            done, _ = await asyncio.wait({future, task}, return_when=asyncio.FIRST_COMPLETED)
            if future in done:
                try:
                    await future
                except BaseException:
                    self._raise_if_failed()
                    raise
                return
            if not future.done():
                future.cancel()
            with suppress(asyncio.CancelledError):
                await future
            self._raise_if_failed()
            raise RuntimeError("event writer stopped before completing flush")
        finally:
            if not future.done():
                future.cancel()

    async def close(self) -> None:
        """Drain accepted events and stop the writer; safe to call concurrently."""
        close_task = self._close_task
        if close_task is None:
            # Mark closing before the first suspension. Existing enqueue operations
            # are counted; later producers observe this state and are rejected.
            if self._state is not _WriterState.CLOSED:
                self._state = _WriterState.CLOSING
            close_task = asyncio.create_task(self._close(), name="rolloutplane-event-writer-close")
            close_task.add_done_callback(self._consume_task_exception)
            self._close_task = close_task
        await asyncio.shield(close_task)

    async def _close(self) -> None:
        task = self._task
        try:
            await self._no_inflight_enqueues.wait()
            if task is not None and not task.done():
                try:
                    await self._put_while_running(None)
                except RuntimeError:
                    # A worker failure is normalized below after the task is joined.
                    if self._failure is None:
                        raise
            if task is not None:
                try:
                    await task
                except BaseException as error:
                    if self._failure is None:
                        self._failure = error
        finally:
            self._cancel_queued_barriers()
            self._state = _WriterState.CLOSED
        self._raise_if_failed()

    async def _put_while_running(self, item: QueueItem) -> None:
        """Put with backpressure, waking immediately if the consumer stops."""
        task = self._task
        if task is None:
            raise RuntimeError("event writer is not running")
        if task.done():
            self._raise_if_failed()
            raise RuntimeError("event writer is not accepting events")

        # Avoid allocating a Task and waiter set on the normal, uncongested path.
        # There is no suspension between the worker check and put_nowait(), so a
        # single event loop cannot stop the consumer in the middle of admission.
        try:
            self._queue.put_nowait(item)
        except asyncio.QueueFull:
            pass
        else:
            self._raise_if_failed()
            return

        put = asyncio.create_task(
            self._queue.put(item),
            name="rolloutplane-event-writer-put",
        )
        try:
            done, _ = await asyncio.wait({put, task}, return_when=asyncio.FIRST_COMPLETED)
            if task in done and not put.done():
                self._raise_if_failed()
                raise RuntimeError("event writer stopped before accepting an event")
            await put
            self._raise_if_failed()
        finally:
            if not put.done():
                put.cancel()
                with suppress(asyncio.CancelledError):
                    await put

    async def _append_with_retry(self, pending: list[RolloutEvent]) -> None:
        for attempt in range(self._max_attempts):
            try:
                inserted = await self._append(pending)
                if inserted < 0 or inserted > len(pending):
                    raise RuntimeError("append callback returned an invalid inserted count")
                # Idempotent retries may report fewer inserts; every event is still durable.
                self._written += len(pending)
                self._batches += 1
                return
            except Exception:
                if attempt + 1 >= self._max_attempts:
                    raise
                self._retries += 1
                await asyncio.sleep(self._retry_base * (2**attempt))

    async def _run(self) -> None:
        active_barriers: list[asyncio.Future[None]] = []
        try:
            closing = False
            while not closing:
                first = await self._queue.get()
                if first is None:
                    break
                if isinstance(first, _Flush):
                    if not first.future.done():
                        first.future.set_result(None)
                    continue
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
                    if isinstance(item, _Flush):
                        active_barriers.append(item.future)
                        break
                    pending.append(item)
                await self._append_with_retry(pending)
                for barrier in active_barriers:
                    if not barrier.done():
                        barrier.set_result(None)
                active_barriers.clear()
        except BaseException as error:
            self._failure = error
            self._state = _WriterState.FAILED
            for barrier in active_barriers:
                if not barrier.done():
                    barrier.cancel()
            self._cancel_queued_barriers()
            raise

    def _cancel_queued_barriers(self) -> None:
        while True:
            try:
                item = self._queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            if isinstance(item, _Flush) and not item.future.done():
                item.future.cancel()

    def _observe_worker_done(self, task: asyncio.Task[None]) -> None:
        if task.cancelled():
            if self._failure is None:
                self._failure = asyncio.CancelledError()
            self._state = _WriterState.FAILED
            return
        error = task.exception()
        if error is not None:
            if self._failure is None:
                self._failure = error
            self._state = _WriterState.FAILED

    @staticmethod
    def _consume_task_exception(task: asyncio.Task[None]) -> None:
        if not task.cancelled():
            task.exception()
