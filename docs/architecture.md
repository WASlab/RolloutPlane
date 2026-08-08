# Architecture

RolloutPlane is a control plane and evidence ledger. It is deliberately absent
from the latency-sensitive path between the policy, inference engine, and
environment.

```text
trainer ───────────────────────────────► inference engine
   │                                          │
   ├────────── events (batched) ──────────────┤
   │                                          │
   ▼                                          ▼
RolloutPlane ◄──────── version and timing metadata
   │
   ├── runs and checkpoint lineage
   ├── immutable inference bundles
   ├── renewable, bundle-pinned rollout leases
   ├── lifecycle/reward/termination events
   ├── speculative verification evidence
   ├── visualization-ready metric facts
   └── promotion and drift decisions

trainer ───────────────────────────────► environment
```

## Consistency model

An inference bundle is the content-addressed identity of everything allowed to
affect sampled tokens: target weights, policy generation, tokenizer, engine,
sampling settings, optional speculator, environment contract, and reward
contract. A lease resolves an alias once and pins the resulting bundle ID for
its lifetime. Promoting an alias changes future leases only; it never mutates an
active trajectory.

Checkpoints are separately content-addressed and carry parent checkpoint, run,
step, artifact, metric, and optional inference-bundle identity. This preserves
the distinction between training-state lineage and deployed inference runtime.

Events are idempotent by event ID. Replaying an identical event is safe; reusing
an ID for different content is rejected. Metrics are normalized from events and
retain stable event, run, rollout, bundle, worker, timestamp, name, and label
dimensions. Keyset cursors avoid the skipped/duplicated pages caused by offset
pagination while a run is actively appending data.

Rollout-scoped evidence is accepted only through a live lease. Its sequence is
contiguous, begins with exactly one `rollout.started`, and ends with at most one
`rollout.completed` or `rollout.failed`; nothing may be appended after the
terminal event. Coordinator-only events may reference only existing runs and
bundles. This prevents producers from forging worker or policy provenance.

## Run state machine

```text
planned ──► running ─────────► completed
   │           ├──► paused ──► running
   │           ├─────────────► failed
   │           └─────────────► cancelled
   └─────────────────────────► cancelled
```

Only a running run can create or renew a run-scoped lease. This prevents workers
from silently continuing after an operator terminates a run. A heartbeat keeps a
long rollout alive; expiry provides a bounded recovery path after worker loss.

## Speculator state machine

```text
proposed ──► training ──► evaluating ──► ready ──► promoted
    │            │             │           │           │
    └────────────┴─────────────┴───────────┴──────────► stale
                 └─────────────┴───────────► rejected
```

Refresh is triggered by policy-step distance, measured target-token acceptance
drift, or both. Promotion requires stored evaluation evidence and the configured
gate: greedy equivalence, target-log-probability error, structured-output
validity, sample/regime coverage, and target-token throughput after verification
overhead. A candidate also pins the exact alias bundle it expects to replace,
which permits repeated draft refreshes for an unchanged target while making a
candidate stale after a real target advance. Evidence must name a dataset
digest, evaluation protocol, seed,
content-addressed result artifact, and digest-pinned evaluator. Promotion
constructs a new immutable bundle and atomically moves the requested alias.

## Bifurcated deployment

The contracts are identical in both operating modes:

- Windows development: in-process SQLite or localhost gRPC, native Python and
  Docker Desktop, small local environment fleets.
- Ubuntu training: containerized gRPC beside the rollout orchestrator, CPU
  environment workers and GPU inference/training separated, persistent volume,
  TLS or an encrypted service mesh.

SQLite is the 0.2 operational backend and therefore supports one RolloutPlane
replica. WAL permits concurrent readers and one writer, while batched appends
keep lock time small. A future Postgres backend can implement the same service
contract for multi-replica availability; the hot rollout path does not change.

## Failure boundaries

- `RolloutSession` owns lease acquisition, renewal, closure, and exception events.
- `BufferedEventWriter` retries transient append failures, exposes backlog/drop
  counters, applies backpressure to reliable events, and propagates terminal
  writer failures.
- Environment-domain termination causes stay distinct. A timeout, invalid
  action, dead actor, verifier failure, process crash, and deliberate truncation
  must not all become an unexplained zero reward.
- SQLite backup uses the online backup API and an atomic destination replace.
- Run archives are materialized from one SQLite snapshot and verified before
  downstream consumption.
- The server bounds message size, batch admission, concurrency, keepalive, and
  graceful shutdown.
- Mutual TLS identities map to hierarchical reader, worker, and admin roles;
  plaintext is restricted to loopback unless an explicit unsafe flag is used.

## Wall-clock policy

1. Never proxy prompts, tokens, logits, actions, or observations.
2. Resolve one bundle per lease rather than per token or turn.
3. Batch lifecycle and metric events.
4. Put large tensors and payloads in content-addressed storage and record refs.
5. Execute database work outside the async gRPC event loop.
6. Use reliable `emit` for provenance/reward/termination; reserve `try_emit` for
   explicitly optional, high-volume telemetry.
7. Continuously benchmark embedded writes and loopback gRPC independently.
8. Reject speculative inference unless measured target-token throughput improves
   after verification and telemetry overhead.

Remote deployments should use `--tls-certificate`, `--tls-private-key`, and
`--tls-client-ca` for mTLS. The supplied Kubernetes manifest requires all three.
Plaintext defaults to loopback and is only appropriate locally or inside a
separately authenticated and encrypted mesh.
