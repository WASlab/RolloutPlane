# RolloutPlane

RolloutPlane is the rollout control plane for agentic reinforcement learning. It
tracks exactly which policy, inference engine, tokenizer, speculative decoder,
environment, and reward contract produced every rollout without entering the
token-generation hot path.

The 0.1 release provides:

- immutable, content-addressed inference bundles;
- rollout leases that pin a bundle for an episode or decision chunk;
- versioned lifecycle, metric, reward, termination, and speculative-decoding events;
- an embedded API for colocated processes and an async gRPC API for remote workers;
- a SQLite WAL registry and append-only ledger with transactional batch writes;
- adapters for Prime-RL configuration, vLLM/DeepSpec-style speculative decoding,
  and environment callbacks;
- visualization-ready metric queries without coupling the core to a dashboard;
- a synthetic evolving-policy demo and latency benchmark.

## Why visualization is a contract, not a dashboard

The core owns stable metric dimensions, event schemas, queries, and exporters.
Rendering belongs in notebooks, Grafana, or a future `rolloutplane-viz` package.
This prevents UI dependencies from affecting rollout latency while ensuring every
experiment has enough structured signal for high-quality plots.

## Performance invariant

RolloutPlane does not proxy prompts, tokens, logits, environment actions, or
observations. The trainer speaks directly to the inference engine and environment.
RolloutPlane receives lifecycle events out of band, preferably in batches.

- Use `EmbeddedRolloutPlane` when colocated.
- Use async gRPC for remote workers.
- Batch turn and token-block telemetry.
- Record timing overhead and fail CI if the embedded ledger regresses.

## Development

```bash
uv sync --extra dev
uv run python scripts/generate_proto.py
uv run pytest
uv run ruff check .
uv run python benchmarks/ledger_latency.py
```

Start a local service:

```bash
uv run rolloutplaned --database .rolloutplane/state.db --listen 127.0.0.1:50051
```

Run the evolving-policy demonstration:

```bash
uv run python examples/evolving_policy.py
```

The same package is supported on Windows for development and Ubuntu for training.
No Docker, Factorio, Prime-RL, or inference-engine dependency is imported by core.

