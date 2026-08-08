"""Measure batched loopback gRPC ingestion separately from embedded SQLite cost."""

from __future__ import annotations

import argparse
import asyncio
import statistics
import tempfile
import time
from pathlib import Path

import grpc

from rolloutplane.adapters import EnvironmentRecorder
from rolloutplane.client import RemoteRolloutPlane
from rolloutplane.contracts.proto import rolloutplane_pb2_grpc as rpc
from rolloutplane.models import (
    EventType,
    InferenceBundle,
    MetricPoint,
    RuntimeComponent,
)
from rolloutplane.registry import SQLiteStore
from rolloutplane.server.service import RolloutPlaneService


def percentile(values: list[float], fraction: float) -> float:
    return sorted(values)[min(len(values) - 1, int(len(values) * fraction))]


async def benchmark(batches: int, batch_size: int) -> list[float]:
    with tempfile.TemporaryDirectory() as directory:
        store = SQLiteStore(Path(directory) / "grpc-bench.db")
        server = grpc.aio.server(maximum_concurrent_rpcs=256)
        rpc.add_RolloutPlaneServicer_to_server(RolloutPlaneService(store), server)
        port = server.add_insecure_port("127.0.0.1:0")
        await server.start()
        timings: list[float] = []
        try:
            async with RemoteRolloutPlane(f"127.0.0.1:{port}") as client:
                bundle = await client.register_bundle(
                    InferenceBundle(
                        target=RuntimeComponent(
                            name="target", version="1", digest="sha256:target-1"
                        ),
                        tokenizer=RuntimeComponent(
                            name="tokenizer",
                            version="1",
                            digest="sha256:tokenizer-1",
                        ),
                        engine=RuntimeComponent(
                            name="engine", version="1", digest="sha256:engine-1"
                        ),
                        policy_step=0,
                        sampling={
                            "temperature": 1.0,
                            "top_p": 1.0,
                            "logprobs": True,
                            "max_completion_tokens": 1_024,
                        },
                    )
                )
                for batch in range(batches):
                    lease = await client.acquire_lease(
                        rollout_id=f"grpc-{batch}",
                        bundle_id_or_alias=bundle.bundle_id or "",
                        worker_id="grpc-benchmark",
                    )
                    recorder = EnvironmentRecorder(lease)
                    events = [recorder.event(EventType.ROLLOUT_STARTED)]
                    events.extend(
                        recorder.event(
                            EventType.TURN_COMPLETED,
                            metrics=(
                                MetricPoint(
                                    name="rollout.turn_latency",
                                    value=1.0,
                                    unit="ms",
                                ),
                            ),
                        )
                        for _ in range(batch_size - 2)
                    )
                    events.append(recorder.event(EventType.ROLLOUT_COMPLETED))
                    started = time.perf_counter()
                    await client.append_many(events)
                    timings.append((time.perf_counter() - started) * 1_000)
                    await client.release_lease(lease.lease_id)
        finally:
            await server.stop(grace=None)
            store.close()
        return timings


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batches", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-p95-ms", type=float, default=100)
    args = parser.parse_args()
    if args.batch_size < 2:
        parser.error("--batch-size must be at least 2 (start and terminal events)")
    timings = asyncio.run(benchmark(args.batches, args.batch_size))
    p95 = percentile(timings, 0.95)
    mean = statistics.mean(timings)
    print(
        f"batch={args.batch_size} median_ms={statistics.median(timings):.3f} "
        f"p95_ms={p95:.3f} events_per_second={args.batch_size / (mean / 1_000):.0f}"
    )
    if p95 > args.max_p95_ms:
        raise SystemExit(f"p95 {p95:.3f}ms exceeds loopback budget {args.max_p95_ms:.3f}ms")


if __name__ == "__main__":
    main()
