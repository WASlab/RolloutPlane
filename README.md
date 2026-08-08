# RolloutPlane

RolloutPlane is the rollout control plane and evidence ledger for agentic
reinforcement learning. It records which target policy, tokenizer, inference
engine, speculative decoder, environment contract, reward contract, checkpoint,
and task produced every trajectory—without entering the token-generation hot
path.

Version 0.2 adds production-oriented run control to the 0.1 provenance core:

- immutable, content-addressed inference bundles (including policy generation)
  and training checkpoints;
- explicit run lifecycles and parent/child run lineage;
- renewable rollout leases pinned to one bundle for an episode or decision chunk;
- run-, task-, attempt-, checkpoint-, and parent-rollout identifiers;
- idempotent lifecycle, reward, termination, and speculative-verification events;
- stable metric facts and opaque keyset pagination for live consumers;
- a measured speculator refresh/evaluation/promotion state machine;
- an exception-safe rollout session with heartbeat and reliable batching;
- embedded SQLite and an additive async gRPC API with TLS/mTLS role
  authorization;
- migration from the 0.1 database, online backup, integrity checks, and
  snapshot-consistent, digest-verified run archives;
- runtime-observed target/tokenizer/engine/speculator and sampling attestation;
- Prime-RL 0.7 and vLLM 0.24 configuration adapters;
- Windows development plus Ubuntu container and Kubernetes deployment assets.

RolloutPlane is intentionally not a token proxy, environment proxy, trainer,
inference engine, or dashboard. Trainers continue to call inference and
environments directly; control-plane evidence is submitted out of band.

## Install and validate

```bash
uv sync --extra dev
uv run python scripts/generate_proto.py
uv run ruff check .
uv run mypy src tests scripts/mtls_smoke.py
uv run pytest
uv run python scripts/mtls_smoke.py
```

Run both latency budgets:

```bash
uv run python benchmarks/ledger_latency.py
uv run python benchmarks/grpc_throughput.py
```

## Start the service

For local development:

```bash
uv run rolloutplaned \
  --database .rolloutplane/state.db \
  --listen 127.0.0.1:50051
uv run rollout-plane health --target 127.0.0.1:50051
```

For a production-shaped local smoke test:

```bash
docker build -t rolloutplane:0.2.0 .
docker compose -f deploy/docker-compose.yml up -d
uv run rollout-plane health --target 127.0.0.1:50051
```

The image runs as a non-root user and persists only the database volume. Compose
and Kubernetes define protocol-aware health checks appropriate to their TLS
mode. The Kubernetes manifest uses a single-replica StatefulSet, an mTLS secret
named `rolloutplane-mtls`, and a default-deny ingress policy that admits pods
labeled `rolloutplane.waslab.ai/client: "true"`. The secret also supplies a
reader certificate for probes. Default certificate identities are
`rolloutplane-reader`, `rolloutplane-worker`, and `rolloutplane-admin`; repeated
daemon flags can replace them. See
[the Kubernetes operator notes](deploy/kubernetes/README.md). SQLite has one
writer; a multi-replica service needs a shared transactional registry backend
before horizontal control-plane scaling.

The checked-in StatefulSet uses a release tag only as a template. Resolve that
tag to a registry digest before a production training run; do not rely on a
mutable tag as runtime provenance.

## Minimal run lifecycle

```python
from rolloutplane import EmbeddedRolloutPlane, TrainingRun
from rolloutplane.models import RunStatus

with EmbeddedRolloutPlane(".rolloutplane/state.db") as plane:
    run = plane.register_run(
        TrainingRun(
            name="factorio-repair-grpo-v1",
            algorithm="grpo",
            model="deepseek-v3",
            environment="factorio/microtasks-v1",
        )
    )
    plane.update_run_status(run.run_id, RunStatus.RUNNING)
    # Register a bundle/checkpoint, acquire rollout leases, and append events.
    plane.update_run_status(run.run_id, RunStatus.COMPLETED)
```

Remote orchestrators should use `RemoteRolloutPlane` and `RolloutSession`.
`RolloutSession` acquires and renews the pinned lease, emits start/termination
events, flushes reliable batches, records orchestrator exceptions, and releases
the lease even when a rollout fails.

## Operational commands

```bash
uv run rollout-plane create-run --help
uv run rollout-plane set-run-status --help
uv run rollout-plane register-checkpoint --help
uv run rollout-plane runs --help
uv run rollout-plane events --help
uv run rollout-plane metrics --help
uv run rollout-plane stats --help
uv run rollout-plane integrity-check --help
uv run rollout-plane backup --help
uv run rollout-plane export-run --help
uv run rollout-plane verify-archive --help
```

Run archives contain canonical JSONL, record counts, file sizes, and SHA-256
digests under a manifest, plus producer and database-schema versions. The
bounded streaming verifier checks file membership, JSON schemas, sizes, counts,
digests, lineage, rollout lifecycle, lease identity, inference attestation,
metric coverage, and speculative-promotion evidence. This detects corruption
and internally inconsistent evidence but is not an external signature: an
attacker who can rewrite both files and manifest can forge an archive. Artifact
references are included; model weights, datasets, and other payloads remain in
their content-addressed artifact store.

## Integration boundaries

- Prime-RL receives engine launch settings through upstream-supported
  `inference.vllm_extra` and request sampling through
  `orchestrator.train.sampling`. Separate RolloutPlane callback metadata avoids
  inserting unknown keys into strict Prime-RL configuration models.
- vLLM receives exact speculative-decoding configuration. Approximate acceptance
  modes are rejected for RL evidence, and target/speculator/tokenizer identity
  is checked before launch and against runtime-observed completion attestations.
- Environments such as Factorio and Unciv emit neutral events through
  `EnvironmentRecorder`; their domain observations stay in their own services.
- RolloutPlane Viz consumes paginated runs/events/metrics and bundle provenance
  but remains a separate process and package.

See [architecture](docs/architecture.md), [integrations](docs/integrations.md),
and the complete [0.2 technical implementation](docs/implementation-0.2.md).
