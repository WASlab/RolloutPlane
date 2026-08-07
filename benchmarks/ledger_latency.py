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
    RolloutEvent,
    RuntimeComponent,
)


def percentile(values: list[float], fraction: float) -> float:
    return sorted(values)[min(len(values) - 1, int(len(values) * fraction))]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batches", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-p95-ms", type=float, default=25.0)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        with EmbeddedRolloutPlane(Path(directory) / "bench.db") as plane:
            bundle = plane.register_bundle(
                InferenceBundle(
                    target=RuntimeComponent(name="target", version="1"),
                    tokenizer=RuntimeComponent(name="tokenizer", version="1"),
                    engine=RuntimeComponent(name="engine", version="1"),
                )
            )
            timings: list[float] = []
            for batch in range(args.batches):
                events = [
                    RolloutEvent(
                        event_type=EventType.TURN_COMPLETED,
                        rollout_id=f"bench-{batch}",
                        bundle_id=bundle.bundle_id,
                        sequence=index,
                        metrics=(
                            MetricPoint(
                                name="rollout.turn_latency",
                                value=1.0,
                                unit="ms",
                            ),
                        ),
                    )
                    for index in range(args.batch_size)
                ]
                started = time.perf_counter()
                plane.append_many(events)
                timings.append((time.perf_counter() - started) * 1000)
    p95 = percentile(timings, 0.95)
    print(
        f"batch={args.batch_size} median_ms={statistics.median(timings):.3f} "
        f"p95_ms={p95:.3f} events_per_second="
        f"{args.batch_size / (statistics.mean(timings) / 1000):.0f}"
    )
    if p95 > args.max_p95_ms:
        raise SystemExit(
            f"p95 {p95:.3f}ms exceeds wall-clock budget {args.max_p95_ms:.3f}ms"
        )


if __name__ == "__main__":
    main()
