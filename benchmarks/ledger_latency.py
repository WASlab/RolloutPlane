"""Measure control-plane overhead without pretending this is a full load test."""

from __future__ import annotations

import argparse
import statistics
import tempfile
import time
from pathlib import Path

from rolloutplane import (
    EmbeddedRolloutPlane,
    EventType,
    InferenceBundle,
    MetricPoint,
    RuntimeComponent,
)
from rolloutplane.adapters import EnvironmentRecorder


def percentile(values: list[float], fraction: float) -> float:
    return sorted(values)[min(len(values) - 1, int(len(values) * fraction))]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batches", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=64)
    # This smoke budget includes SQLite commit latency and must remain stable on
    # both Linux and Windows CI hosts. Performance investigations should pass a
    # tighter platform-specific threshold explicitly.
    parser.add_argument("--max-p95-ms", type=float, default=50.0)
    args = parser.parse_args()
    if args.batch_size < 2:
        parser.error("--batch-size must be at least 2 (start and terminal events)")
    with tempfile.TemporaryDirectory() as directory:
        with EmbeddedRolloutPlane(Path(directory) / "bench.db") as plane:
            bundle = plane.register_bundle(
                InferenceBundle(
                    target=RuntimeComponent(
                        name="target", version="1", digest="sha256:target-1"
                    ),
                    tokenizer=RuntimeComponent(
                        name="tokenizer", version="1", digest="sha256:tokenizer-1"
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
            timings: list[float] = []
            for batch in range(args.batches):
                lease = plane.acquire_lease(
                    rollout_id=f"bench-{batch}",
                    bundle_id_or_alias=bundle.bundle_id or "",
                    worker_id="embedded-benchmark",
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
                    for _ in range(args.batch_size - 2)
                )
                events.append(recorder.event(EventType.ROLLOUT_COMPLETED))
                started = time.perf_counter()
                plane.append_many(events)
                timings.append((time.perf_counter() - started) * 1000)
                plane.release_lease(lease.lease_id)
    p95 = percentile(timings, 0.95)
    print(
        f"batch={args.batch_size} median_ms={statistics.median(timings):.3f} "
        f"p95_ms={p95:.3f} events_per_second="
        f"{args.batch_size / (statistics.mean(timings) / 1000):.0f}"
    )
    if p95 > args.max_p95_ms:
        raise SystemExit(f"p95 {p95:.3f}ms exceeds wall-clock budget {args.max_p95_ms:.3f}ms")


if __name__ == "__main__":
    main()
