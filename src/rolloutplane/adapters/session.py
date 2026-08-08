"""Exception-safe rollout sessions for trainer and environment orchestrators."""

from __future__ import annotations

import asyncio
from collections.abc import Iterable
from types import TracebackType
from typing import Any, Protocol

from rolloutplane.adapters.environment import EnvironmentRecorder
from rolloutplane.ledger import BufferedEventWriter, WriterStats
from rolloutplane.models import (
    ArtifactRef,
    EventType,
    InferenceAttestation,
    MetricPoint,
    RolloutEvent,
    RolloutLease,
    VerificationBlock,
)


class RolloutClient(Protocol):
    async def acquire_lease(
        self,
        *,
        rollout_id: str,
        bundle_id_or_alias: str,
        worker_id: str,
        ttl_seconds: float = 3600,
        run_id: str | None = None,
        task_id: str | None = None,
        checkpoint_id: str | None = None,
        parent_rollout_id: str | None = None,
        attempt: int = 0,
        decision_chunk: int = 0,
        labels: dict[str, str] | None = None,
    ) -> RolloutLease: ...

    async def renew_lease(self, lease_id: str, *, ttl_seconds: float = 3600) -> RolloutLease: ...

    async def release_lease(self, lease_id: str) -> RolloutLease: ...

    async def append_many(self, events: Iterable[RolloutEvent]) -> int: ...


class LeaseHeartbeat:
    def __init__(
        self,
        client: RolloutClient,
        lease: RolloutLease,
        *,
        ttl_seconds: float,
        interval_seconds: float,
    ) -> None:
        if not 0 < interval_seconds < ttl_seconds:
            raise ValueError("heartbeat interval must be positive and shorter than the lease TTL")
        self.client = client
        self.lease = lease
        self.ttl_seconds = ttl_seconds
        self.interval_seconds = interval_seconds
        self._stop = asyncio.Event()
        self._task: asyncio.Task[None] | None = None
        self._failure: BaseException | None = None

    def raise_if_failed(self) -> None:
        if self._failure:
            raise RuntimeError("lease heartbeat failed") from self._failure

    async def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._run(), name=f"heartbeat-{self.lease.lease_id}")

    async def stop(self) -> None:
        if self._task is None:
            return
        self._stop.set()
        await self._task
        self._task = None
        self.raise_if_failed()

    async def _run(self) -> None:
        try:
            while True:
                try:
                    await asyncio.wait_for(self._stop.wait(), timeout=self.interval_seconds)
                    return
                except TimeoutError:
                    self.lease = await self.client.renew_lease(
                        self.lease.lease_id, ttl_seconds=self.ttl_seconds
                    )
        except BaseException as error:
            self._failure = error


class RolloutSession:
    """Pins one bundle, renews its lease, and durably closes every trajectory."""

    def __init__(
        self,
        client: RolloutClient,
        *,
        rollout_id: str,
        bundle_id_or_alias: str,
        worker_id: str,
        run_id: str | None = None,
        task_id: str | None = None,
        checkpoint_id: str | None = None,
        parent_rollout_id: str | None = None,
        attempt: int = 0,
        decision_chunk: int = 0,
        labels: dict[str, str] | None = None,
        lease_ttl_seconds: float = 300,
        heartbeat_interval_seconds: float | None = None,
        writer_batch_size: int = 64,
        writer_flush_interval_seconds: float = 0.05,
        writer_max_attempts: int = 3,
        writer_retry_base_seconds: float = 0.05,
    ) -> None:
        self.client = client
        self.rollout_id = rollout_id
        self.bundle_id_or_alias = bundle_id_or_alias
        self.worker_id = worker_id
        self.run_id = run_id
        self.task_id = task_id
        self.checkpoint_id = checkpoint_id
        self.parent_rollout_id = parent_rollout_id
        self.attempt = attempt
        self.decision_chunk = decision_chunk
        self.labels = labels or {}
        self.lease_ttl_seconds = lease_ttl_seconds
        self.heartbeat_interval_seconds = (
            lease_ttl_seconds / 3
            if heartbeat_interval_seconds is None
            else heartbeat_interval_seconds
        )
        if not 0 < self.heartbeat_interval_seconds < self.lease_ttl_seconds:
            raise ValueError(
                "heartbeat interval must be positive and shorter than the lease TTL"
            )
        self.writer = BufferedEventWriter(
            client.append_many,
            batch_size=writer_batch_size,
            flush_interval_seconds=writer_flush_interval_seconds,
            max_attempts=writer_max_attempts,
            retry_base_seconds=writer_retry_base_seconds,
        )
        self.lease: RolloutLease | None = None
        self.recorder: EnvironmentRecorder | None = None
        self.heartbeat: LeaseHeartbeat | None = None
        self._terminated = False
        self._closing = False
        self._closed = False
        self._state_lock = asyncio.Lock()

    @property
    def stats(self) -> WriterStats:
        return self.writer.stats

    async def __aenter__(self) -> RolloutSession:
        if self.lease is not None or self._closed:
            raise RuntimeError("rollout session cannot be entered more than once")
        try:
            self.lease = await self.client.acquire_lease(
                rollout_id=self.rollout_id,
                bundle_id_or_alias=self.bundle_id_or_alias,
                worker_id=self.worker_id,
                ttl_seconds=self.lease_ttl_seconds,
                run_id=self.run_id,
                task_id=self.task_id,
                checkpoint_id=self.checkpoint_id,
                parent_rollout_id=self.parent_rollout_id,
                attempt=self.attempt,
                decision_chunk=self.decision_chunk,
                labels=self.labels,
            )
            self.recorder = EnvironmentRecorder(self.lease)
            await self.writer.start()
            self.heartbeat = LeaseHeartbeat(
                self.client,
                self.lease,
                ttl_seconds=self.lease_ttl_seconds,
                interval_seconds=self.heartbeat_interval_seconds,
            )
            await self.heartbeat.start()
            await self.record(
                EventType.ROLLOUT_STARTED,
                payload={
                    "task_id": self.task_id,
                    "checkpoint_id": self.checkpoint_id,
                    "parent_rollout_id": self.parent_rollout_id,
                    "attempt": self.attempt,
                    "decision_chunk": self.decision_chunk,
                },
            )
            # Do not hand an active lease to the caller until its start event is
            # durable. This makes entry failure compensatable instead of surfacing
            # later as an orphaned active rollout.
            await self.writer.flush()
            return self
        except BaseException:
            await self._rollback_entry()
            raise

    async def _rollback_entry(self) -> None:
        if self.heartbeat is not None:
            try:
                await self.heartbeat.stop()
            except BaseException:
                pass
        try:
            await self.writer.close()
        except BaseException:
            pass
        if self.lease is not None:
            try:
                await self.client.release_lease(self.lease.lease_id)
            except BaseException:
                pass
        self._closed = True

    def _check(self) -> EnvironmentRecorder:
        if self.recorder is None or self.lease is None:
            raise RuntimeError("rollout session has not started")
        if self.heartbeat:
            self.heartbeat.raise_if_failed()
        return self.recorder

    async def record(
        self,
        event_type: EventType,
        *,
        payload: dict[str, Any] | None = None,
        metrics: tuple[MetricPoint, ...] = (),
        verification: VerificationBlock | None = None,
        inference: InferenceAttestation | None = None,
        artifacts: tuple[ArtifactRef, ...] = (),
    ) -> RolloutEvent:
        async with self._state_lock:
            if self._closing or self._closed:
                raise RuntimeError("rollout session is closing")
            event = self._check().event(
                event_type,
                payload=payload,
                metrics=metrics,
                verification=verification,
                inference=inference,
                artifacts=artifacts,
            )
            await self.writer.emit(event)
            return event

    async def record_inference_completed(
        self,
        attestation: InferenceAttestation,
        *,
        verification: VerificationBlock | None = None,
        payload: dict[str, Any] | None = None,
        metrics: tuple[MetricPoint, ...] = (),
        artifacts: tuple[ArtifactRef, ...] = (),
    ) -> RolloutEvent:
        """Durably enqueue one runtime-attested inference completion."""

        return await self.record(
            EventType.INFERENCE_COMPLETED,
            payload=payload,
            metrics=metrics,
            verification=verification,
            inference=attestation,
            artifacts=artifacts,
        )

    def try_record(
        self,
        event_type: EventType,
        *,
        payload: dict[str, Any] | None = None,
        metrics: tuple[MetricPoint, ...] = (),
    ) -> bool:
        if self._closing or self._closed:
            raise RuntimeError("rollout session is closing")
        event = self._check().event(event_type, payload=payload, metrics=metrics)
        return self.writer.try_emit(event)

    async def terminate(
        self,
        *,
        reason: str,
        terminal: bool,
        truncated: bool,
        actor_state: dict[str, Any] | None = None,
        metrics: tuple[MetricPoint, ...] = (),
    ) -> None:
        await self._finish(
            reason=reason,
            terminal=terminal,
            truncated=truncated,
            actor_state=actor_state,
            metrics=metrics,
            completion_type=EventType.ROLLOUT_COMPLETED,
        )

    async def _finish(
        self,
        *,
        reason: str,
        terminal: bool,
        truncated: bool,
        actor_state: dict[str, Any] | None = None,
        metrics: tuple[MetricPoint, ...] = (),
        completion_type: EventType,
        completion_payload: dict[str, Any] | None = None,
    ) -> None:
        async with self._state_lock:
            if self._terminated:
                return
            self._closing = True
            recorder = self._check()
            event = recorder.termination(
                reason=reason,
                terminal=terminal,
                truncated=truncated,
                actor_state=actor_state,
            )
            if metrics:
                event = event.model_copy(update={"metrics": metrics})
            await self.writer.emit(event)
            completion = recorder.event(
                completion_type,
                payload={
                    "reason": reason,
                    "terminal": terminal,
                    "truncated": truncated,
                    **(completion_payload or {}),
                },
            )
            await self.writer.emit(completion)
            self._terminated = True

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        assert self.lease is not None
        cleanup_error: BaseException | None = None
        try:
            if exc_value is not None:
                await self._finish(
                    reason="orchestrator_exception",
                    terminal=False,
                    truncated=True,
                    completion_type=EventType.ROLLOUT_FAILED,
                    completion_payload={
                        "error_type": type(exc_value).__name__,
                        "message": str(exc_value),
                    },
                )
            elif not self._terminated:
                await self.terminate(reason="context_closed", terminal=False, truncated=True)
        except BaseException as error:
            cleanup_error = error
        try:
            if self.heartbeat:
                await self.heartbeat.stop()
        except BaseException as error:
            cleanup_error = cleanup_error or error
        try:
            await self.writer.close()
        except BaseException as error:
            cleanup_error = cleanup_error or error
        try:
            await self.client.release_lease(self.lease.lease_id)
        except BaseException as error:
            cleanup_error = cleanup_error or error
        self._closed = True
        if cleanup_error is not None and exc_value is None:
            raise cleanup_error
