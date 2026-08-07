# Architecture

RolloutPlane is a control plane and evidence ledger. It is deliberately not a
token proxy, environment proxy, trainer, inference engine, or dashboard.

```text
trainer ───────────────────────────────► inference engine
   │                                          │
   ├────────── events (batched) ──────────────┤
   │                                          │
   ▼                                          ▼
RolloutPlane ◄──────── version and timing metadata
   │
   ├── immutable inference bundles
   ├── rollout leases
   ├── lifecycle/reward/termination events
   ├── speculative verification evidence
   ├── visualization-ready metric facts
   └── promotion and drift decisions

trainer ───────────────────────────────► environment
```

## Bifurcated deployment

The public contracts are identical on Windows and Ubuntu.

- Windows development: embedded SQLite or localhost gRPC, native processes or
  Docker Desktop.
- Ubuntu training: one gRPC service per training cluster or failure domain,
  local SQLite for a single node, and a later Postgres/object-store backend for
  distributed durability.

Core imports no game or trainer libraries. Adapters project bundle contracts
into upstream configuration and callbacks.

## Wall-clock policy

1. Never proxy tokens, logits, actions, or observations.
2. Pin one bundle with one lease rather than resolving versions every turn.
3. Submit lifecycle telemetry in batches.
   Optional high-volume metrics use `try_emit` and may be dropped explicitly
   under overload; reward, termination, and provenance events use reliable
   `emit` and apply backpressure rather than disappearing.
4. Store compact verification blocks; put large tensors in content-addressed
   artifacts and reference them.
5. Keep SQLite in WAL/NORMAL mode and one transaction per batch.
6. Run DB calls outside the async gRPC event loop.
7. Benchmark both embedded append latency and gRPC batch throughput.
8. A speculative bundle cannot be promoted unless it improves target-token
   throughput after its telemetry overhead is included.

Remote deployments should use `--tls-certificate` and `--tls-private-key`.
Adding `--tls-client-ca` requires and verifies client certificates (mTLS).
Plaintext gRPC defaults to loopback and is intended for local development or a
separately encrypted service mesh.

## Consistency

Inference bundles are content-addressed and immutable. A rollout lease pins one
bundle ID for the rollout lifetime, preventing target/speculator/tokenizer drift
inside a trajectory. Events are idempotent by event ID; resubmitting identical
events is safe, while reusing an ID for different content is rejected.
