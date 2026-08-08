# RolloutPlane 0.2 technical implementation

This document records the implemented 0.2 system, the invariants it enforces,
the integration contract expected from inference and environment workers, and
the work intentionally left for later releases. It describes the code in this
repository as of 2026-08-08.

## Outcome

RolloutPlane 0.2 is a trainer-neutral rollout control plane and evidence ledger.
It can run embedded beside one orchestrator or as an async gRPC service. It now
has enough state and failure semantics to support real evaluation and early RL
runs without putting a database or RPC proxy between a policy and its tokens.

The release implements:

- content-addressed inference bundles and training checkpoints;
- training-run, checkpoint, rollout, and decision-chunk lineage;
- renewable leases that pin one immutable inference bundle;
- lease-authoritative, lifecycle-checked event ingestion and normalized metric
  facts;
- runtime-observed inference identity and request-policy attestation;
- a reproducible speculative-decoder candidate and promotion lifecycle;
- Prime-RL 0.7 and vLLM 0.24/DSpark configuration boundaries;
- reliable async event buffering and exception-safe rollout sessions;
- opaque, query-bound pagination with ingestion high-water marks for append
  streams;
- transactional SQLite schema 3, migration, backup, and snapshot export;
- snapshot-consistent, digest-verified run evidence archives;
- localhost, Docker Compose, and role-authorized mTLS Kubernetes deployment
  paths; and
- Windows and Ubuntu CI, package builds, examples, and latency benchmarks.

It does not implement a trainer, inference server, game server, environment
scheduler, artifact store, dashboard, advantage estimator, or policy optimizer.

## Architectural boundary

The most important performance decision is that RolloutPlane is not a token
proxy.

```text
                           direct hot path
trainer / orchestrator ─────────────────────────► inference runtime
        │                                                │
        │ direct actions                                 │ observed runtime identity
        ▼                                                │ and verification evidence
environment service                                     │
        │                                                │
        └──────────── batched, out-of-band events ───────┤
                                                         ▼
                                                   RolloutPlane
                                                         │
                                 runs / bundles / leases / events / metrics
```

Prompts, generated tokens, logits, Factorio actions, and observations continue
to travel directly between their owners. RolloutPlane receives compact facts
before or after a decision chunk. A remote deployment therefore adds no network
hop to token generation; an embedded deployment avoids control-plane network
overhead as well.

## Source layout

| Area | Implementation |
|---|---|
| Domain contracts | `src/rolloutplane/models.py` |
| SQLite registry and ledger | `src/rolloutplane/registry/sqlite.py` |
| Embedded facade | `src/rolloutplane/embedded.py` |
| Remote client | `src/rolloutplane/client.py` |
| gRPC service | `src/rolloutplane/server/` |
| Protobuf contract | `src/rolloutplane/contracts/proto/` |
| Prime-RL and vLLM adapters | `src/rolloutplane/adapters/` |
| Reliable session and buffer | `adapters/session.py`, `ledger/buffered.py` |
| Speculator drift and promotion | `src/rolloutplane/speculation/`, `promotion/` |
| Archives and JSONL | `src/rolloutplane/telemetry/` |
| Deployment | `Dockerfile`, `deploy/` |
| Executable examples | `examples/` |
| Latency checks | `benchmarks/` |

## Versioned contracts

The package version is `0.2.0`. The protobuf package and JSON envelope remain
`rolloutplane.v1` and `rolloutplane/v1`: 0.2 is an additive wire evolution, not
a field-number reuse. The SQLite schema is version 3.

Pydantic models reject unknown fields and non-finite floats. They are frozen at
the attribute level, but Python mappings nested inside a frozen model remain
mutable. Every durable write and every inference launch therefore snapshots and
revalidates its input. Buffers and environment recorders also take canonical
JSON snapshots at admission. If a caller mutates `bundle.sampling`, checkpoint
metrics, or an event payload after construction, durable evidence cannot change
behind the writer's back and stale content addresses are rejected.

Domain objects accept only the literal schema `rolloutplane/v1`; future schema
labels fail closed. The migration layer can still read the explicitly supported
legacy 0.1 row shapes.

### Training run

`TrainingRun` records:

- run ID, human name, algorithm, model, and environment;
- optional content-addressed configuration artifact;
- optional parent run;
- lifecycle timestamps;
- labels and additional metadata.

The enforced lifecycle is:

```text
planned ──► running ─────────► completed
   │           ├──► paused ──► running
   │           ├─────────────► failed
   │           └─────────────► cancelled
   └─────────────────────────► cancelled
```

Only a running run may acquire or renew a run-scoped lease. A terminal run
rejects new lease-backed events, while an exact retry of an event already
committed before termination remains idempotent.

### Checkpoint

`Checkpoint` separates optimizer/training state from serving configuration. Its
content address covers run, step, artifact, parent, optional bundle, metrics,
and labels; creation time is excluded. A parent must belong to the same run and
the child step must be strictly greater than the parent step.

When a lease names both a checkpoint and a serving bundle, their base policy,
tokenizer, engine, request contract, and policy step must match. Only a
gate-approved speculative decoder replacement may differ.

The artifact itself remains in an external store. RolloutPlane stores its URI,
digest, media type, and optional byte size.

### Inference bundle

`InferenceBundle` is the immutable serving identity for a rollout:

- target model artifact;
- tokenizer artifact;
- inference engine and version;
- target policy step/generation;
- canonical request sampling policy;
- optional speculative decoder;
- environment contract;
- reward contract; and
- labels.

Newly registered components require non-empty content digests. New bundles also
require explicit `temperature`, `top_p`, `logprobs`, and
`max_completion_tokens`. `logprobs` must be true, `max_completion_tokens` must
be positive, `policy_step` must be present, and all sampling data must be finite
JSON. This prevents a server default or an untracked weight synchronization from
silently becoming part of an otherwise identical rollout policy.

Legacy 0.1 rows without digests or explicit sampling remain readable for audit
and migration, but production adapters refuse to launch them. They must be
republished as a complete bundle.

The bundle ID is a SHA-256-derived content address over every semantic field
except ID and creation time, including `policy_step`. A raw legacy row without a
policy step preserves its historical content address for audit but cannot be
registered or launched anew.

### Rollout lease

`RolloutLease` records the resolved bundle and execution context:

- rollout, run, task, checkpoint, parent rollout, and worker IDs;
- attempt and decision-chunk numbers;
- acquisition and expiry timestamps;
- active, released, or expired status; and
- labels.

An alias is resolved once at acquisition. Later promotion affects new leases,
never an active lease. A reused rollout ID returns the existing active lease
only when every execution field matches exactly. A released or expired rollout
ID cannot be reused; a retry receives a new rollout ID and can point to its
parent.

Supplying a checkpoint with no run derives the run from that checkpoint. An
explicit different run is rejected. A parent rollout must exist, belong to the
same run, and have a lower decision-chunk number.

Expired leases are retained and transitioned to `expired`, not deleted. This is
important for explaining abandoned work and for reconstructing a run archive.

### Events and metrics

`RolloutEvent` carries lifecycle, reward, termination, inference, environment,
and custom evidence. Lease-backed events are canonicalized to the lease's run,
rollout, bundle, and worker. A conflicting supplied identity is rejected.

Event IDs are idempotency keys:

- an exact repeat inserts nothing and succeeds;
- the same ID with different content is a conflict; and
- two different IDs cannot claim the same rollout sequence.

All rollout events and any event carrying rollout, worker, sequence, or
inference identity require a live lease. The first sequence is zero and must be
`rollout.started`; sequences are contiguous; start occurs exactly once; and one
`rollout.completed` or `rollout.failed` closes the history. Evidence after a
terminal event is rejected. Unleased coordinator events may name only existing
runs and bundles and cannot manufacture worker identity.

Metrics embedded in an event are normalized into immutable facts that retain
event, ordinal, timestamp, run, rollout, bundle, worker, name, unit, step, and
dimension metadata. Reward vectors can therefore be stored both as structured
event payloads and as independently queryable scalar channels.

### Inference attestation

Every `INFERENCE_COMPLETED` event requires `InferenceAttestation`:

- observed target digest;
- observed tokenizer digest;
- observed engine digest;
- observed speculator digest or explicit absence;
- observed effective sampling;
- request seed when supplied; and
- observed policy step.

The store compares the attestation to the lease-pinned bundle. This catches a
worker reporting the wrong policy, tokenizer, engine, draft model, or request
policy.

The word **observed** matters. `InferenceRuntimeCallback` never fills identity
from desired bundle configuration. The inference integration must obtain it
from the actual model loader, response metadata, or a trusted side channel.
RolloutPlane cannot make a compromised or incomplete runtime report honestly,
and it does not route a request to a versioned replica in 0.2. The schema keeps
`policy_step` optional only to deserialize old evidence; every new callback,
store write, and vLLM launch requires an exact non-null match.

### Speculative verification block

`VerificationBlock` records proposed token IDs, the target acceptance mask,
optional aligned target/draft log probabilities, and draft/verification
latencies. It is compact enough for selected process evidence, while large
token arrays can instead be stored as an `ArtifactRef`.

## SQLite implementation

### Schema 3 tables

| Table | Purpose |
|---|---|
| `runs` | Run lifecycle and metadata |
| `checkpoints` | Content-addressed training lineage |
| `bundles` | Immutable serving identities |
| `bundle_aliases` | Current alias pointers |
| `bundle_promotions` | Append-only alias history |
| `leases` | Bundle-pinned rollout execution records |
| `events` | Idempotent event bodies and indexed identity |
| `metrics` | Normalized scalar facts |
| `speculator_candidates` | Draft refresh lifecycle |
| `speculator_evaluations` | Reproducible gate evidence |

File-backed databases enable foreign keys, WAL, a five-second busy timeout, and
`synchronous=NORMAL`. SQLite provides concurrent readers and one writer.

### Transaction semantics

Every state-machine mutation enters `BEGIN IMMEDIATE` before its read. The
read/decision/write sequence is therefore serialized across independent
connections and processes. Event batches are one transaction: if any event or
metric conflicts, no prefix of the batch remains committed.

The same rule protects:

- compare-and-swap alias promotion;
- lease acquisition and renewal;
- terminal run transitions;
- candidate evidence and status changes; and
- evidence-gated speculative promotion.

Application checks prevent duplicate rollout sequence claims. Concurrent-store
tests verify that only one of two competing writers commits.

Within one append transaction, each rollout's already-committed history is
summarized and validated once, then advanced in memory as batch records are
inserted. This preserves the strict lifecycle while avoiding a quadratic
history scan for normal multi-event batches.

### Migration

Startup reads `PRAGMA user_version` and fails closed if the database is newer
than schema 3. Version 0 creates the legacy base and advances transactionally.
Version 1 adds run control, checkpointing, worker provenance, candidates, and
promotion history. Early development databases marked as version 2 may lack
some final tables or columns; the idempotent ensure-set repairs them before
advancing to version 3.

Legacy bundle bodies are not rewritten. This preserves audit evidence and
allows old rows to be read even when new publication rules are stricter.

### Backup and readiness

Online backup uses SQLite's backup API, runs a `quick_check`, writes to a unique
temporary destination, and atomically replaces the requested output. It refuses
to overwrite the live database, WAL, or shared-memory sidecar.

Readiness opens `BEGIN IMMEDIATE`, reads the schema/table, and performs a false-
predicate no-op update. This verifies write access and SQLite locking semantics
without creating probe rows. Kubernetes liveness and readiness both use an
authenticated protocol request; readiness therefore fails on unusable storage,
while process supervision still owns restart behavior.

## Alias and promotion safety

Target-only bundles may use generic alias promotion. Creating an alias is
atomic. Updating an existing alias requires `expected_current_bundle_id`, which
turns promotion into compare-and-swap and prevents two orchestrators from
silently overwriting one another. Re-promoting the already current bundle is
idempotent.

A bundle containing a speculator cannot use the generic route. It must originate
from a registered candidate with stored passing evidence. This closes the
otherwise easy path around correctness and speed gates.

Every successful alias change appends `bundle_promotions`; history is not
inferred from the current alias table.

## Speculator refresh and promotion

### Refresh signal

`SpeculatorRefreshMonitor` combines:

- distance between the active target policy step and the step used to train the
  speculator; and
- relative decline in measured accepted target tokens over a configurable
  verification window.

It reports reasons and measurements but does not train a model inline. Draft
refresh is intentionally asynchronous so training cannot pause target rollout
generation.

### Candidate state machine

```text
proposed ──► training ──► evaluating ──► ready ──► promoted
    │            │             │           │           │
    └────────────┴─────────────┴───────────┴──────────► stale
                 └─────────────┴───────────► rejected
```

`ready` and `promoted` cannot be assigned through the generic status API.
Recording evaluated evidence computes the gate in the store and moves the
candidate to `ready` or `rejected`. Promotion moves a ready candidate to
`promoted`. If the alias no longer points to the candidate's target bundle, the
candidate becomes `stale` instead of combining a draft with new target weights.

Candidates must reference a target-only bundle. Parent candidates must share
both run and target bundle. Each candidate pins both the target-only bundle and
the exact alias bundle it expects to replace. The prospective promoted bundle
is passed through the same vLLM distribution-preservation checks before the
candidate is admitted and again before promotion. This supports sequential
draft refreshes against one unchanged target while rejecting a stale candidate
after the target policy advances.

### Required evaluation provenance

An evaluation must include:

- evaluation protocol;
- dataset digest;
- evaluation seed;
- digest-pinned evaluator component;
- content-addressed result artifact;
- sample count;
- number of sampling regimes;
- structured-output sample count;
- greedy match rate;
- mean target-logprob error;
- structured-output validity delta; and
- verified target-token throughput ratio.

Caller-supplied `passed` and `failures` values are overwritten. The store
recomputes them and records the exact thresholds in evaluation metadata.

The default 0.2 gate is:

| Signal | Requirement |
|---|---:|
| Greedy token match | `1.0` |
| Mean target-logprob error | `<= 1e-4` |
| Structured-output validity delta | `>= -0.001` |
| Verified target-token throughput ratio | `>= 1.05` |
| Samples | `>= 256` |
| Sampling regimes | `>= 2` |
| Structured-output samples | `>= 32` |

The speed ratio must be target tokens per wall-clock second after draft and
verification overhead, not draft tokens proposed per second.

## Prime-RL 0.7 boundary

RolloutPlane calls Prime-RL; it does not fork or vendor it.

`PrimeRLAdapter` separates two configuration classes that must not be confused:

1. Engine launch identity is projected to `inference.vllm_extra` (or the
   standalone top-level `vllm_extra`).
2. Request sampling is projected to `orchestrator.train.sampling` and matching
   per-environment sampling overrides.

Prime-RL 0.7 exposes `temperature` and `max_completion_tokens` directly for
training. Its train sampling path fixes `top_p=1` and `logprobs=true`; RolloutPlane
verifies those values instead of trying to inject nonexistent fields. Other
request parameters such as `top_k` and `min_p` travel through `extra_body`.

Conflicting group or environment configuration raises an error. If a bundle has
sampling but a supplied Prime-RL configuration has no orchestrator mapping, the
adapter fails rather than silently dropping the request policy.

`control_metadata` returns run, checkpoint, bundle, and RolloutPlane endpoint
identifiers separately. It avoids adding unknown keys to Prime-RL's strict
configuration models.

Prime-RL still owns rollout scheduling, asynchronous policy updates, weight
synchronization, log-probability transport, advantages, and optimization.

## vLLM 0.24 and DSpark boundary

`VLLMAdapter.engine_arguments` emits target model, tokenizer, revisions, and an
optional `speculative_config`. Request sampling is deliberately absent from
engine launch arguments.

The adapter validates:

- digest-pinned target, tokenizer, engine, and speculator;
- positive speculative token/block sizes;
- optional expected target model and target digest;
- optional expected tokenizer digest; and
- distribution-preserving rejection sampling.

Current vLLM represents exact rejection sampling as `standard`. Legacy exact
names are normalized where compatible. Approximate or synthetic acceptance
modes are rejected for RL because they can alter the target distribution and
invalidate rollout log probabilities.

The trainer must optimize with target-policy log probabilities, never draft
log probabilities.

## Reliable rollout sessions

`RolloutSession` owns the operational lifecycle of one rollout or chunk:

1. acquire a lease;
2. construct a lease-bound recorder;
3. start the reliable writer;
4. start lease heartbeat renewal;
5. commit and flush `ROLLOUT_STARTED` before handing control to the caller;
6. record turns, inference, rewards, and termination;
7. record orchestrator exceptions;
8. drain the writer;
9. stop heartbeat; and
10. release the lease.

If any entry step fails, compensating cleanup stops tasks, closes the writer,
and releases the lease. Heartbeat failure becomes visible to the producer.

Normal closure records both a structured termination event and one completion
event. Escaping exceptions record start, an orchestrator-error termination, and
one `rollout.failed` terminal event—never both failed and completed. Environment
adapters should preserve specific causes such as success, timeout, dead actor,
train collision, invalid program, verifier failure, stuck detection, server
crash, or deliberate truncation.

### Buffered writer

`BufferedEventWriter` is single-use and has explicit new, running, closing,
closed, and failed states. Reliable `emit` applies backpressure. `try_emit` is a
non-blocking path for explicitly optional telemetry and counts drops.

Shutdown:

- stops admitting new events;
- waits for already admitted enqueue operations;
- orders one sentinel after them;
- drains accepted events;
- makes concurrent closes share one shielded task;
- cancels orphaned queue-put tasks and flush barriers; and
- propagates the first terminal append failure.

Append retries use bounded exponential backoff. The callback may report fewer
insertions on an idempotent retry; the batch is still considered durable.

## Pagination semantics

Cursors are opaque, versioned, base64-encoded JSON with a query-scope hash.
Reusing a cursor with different filters fails instead of silently skipping data.

Events and metrics paginate by immutable SQLite ingestion ID and carry the
first page's high-water mark. A delayed event with an old occurrence timestamp
does not leak into an in-progress traversal and appears in the next fresh
query. Candidate and evaluation traversals also use immutable row identity,
avoiding reorder when a candidate status changes.

Runs, checkpoints, leases, and promotions use stable keyset ordering. They are
not a replacement for a database snapshot: a live status-filtered query can
observe state transitions between pages. Reproducible offline analysis should
use a run archive.

Occurrence timestamps remain filterable, but append-stream ordering is
ingestion order. Consumers must not assume that late-arriving event timestamps
are monotonic.

## Embedded and remote APIs

`EmbeddedRolloutPlane` and `RemoteRolloutPlane` expose the same domain models
for:

- run registration, lookup, state transition, and listing;
- bundle registration, lookup, compare-and-swap promotion, and history;
- checkpoint registration, lookup, and listing;
- lease acquisition, lookup, listing, renewal, and release;
- event append, legacy listing, and paginated listing;
- legacy and paginated metric queries;
- speculator candidate registration, lookup, status, listing, evidence, and
  promotion; and
- health/statistics on the remote service.

The gRPC service uses JSON domain objects inside versioned protobuf envelopes.
This keeps model evolution centralized while retaining gRPC streaming limits,
deadlines, TLS, and generated clients. Both request and response envelope
versions are checked, including legacy batch responses.

RPC storage work executes in worker threads so synchronous SQLite access does
not block the async server loop. The client defaults to a 30-second operation
deadline and a five-second health deadline. Not-found, precondition, validation,
and internal failures map to distinct gRPC statuses.

The server defaults to 64 concurrent RPCs, 4 MiB messages, 256 event records,
and 2 MiB of decoded event JSON per append. Admission is checked before model
validation or database work. Under mTLS, certificate CN/SAN identities map to a
hierarchy: readers may inspect and query, workers add lease/event mutation, and
admins may mutate every control-plane object. Insecure loopback mode disables
role checks deliberately; plaintext non-loopback startup fails unless the
operator supplies `--allow-insecure-nonloopback`.

## Deployment bifurcation

The same contracts run in two intended modes.

### Windows/local development

- Native embedded SQLite for unit and harness development.
- Localhost insecure gRPC for parity tests.
- Docker Desktop/Compose for production-shaped smoke tests.
- No requirement to colocate Factorio, a local model, or RolloutPlane in one
  process.

The Compose service binds only `127.0.0.1:50051` and is intentionally plaintext.

### Ubuntu training clusters

- OCI image based on Python 3.12 slim.
- Fixed UID/GID `10001:10001` in image and pod.
- Read-only root filesystem, dropped capabilities, no privilege escalation, and
  runtime-default seccomp.
- Writable persistent volume for SQLite and a bounded `/tmp` emptyDir.
- Single-replica StatefulSet.
- Server certificate, key, and client CA mounted from the
  `rolloutplane-mtls` secret.
- Reader certificate and key for authenticated readiness/liveness probes.
- NetworkPolicy allowing port 50051 only from client pods labeled
  `rolloutplane.waslab.ai/client: "true"`.
- Disabled service-account token mounting and a 15-second termination grace.
- A required `rolloutplane-block` StorageClass backed by tested local/block
  storage with POSIX locking and SQLite WAL support.

The required secret keys are `tls.crt`, `tls.key`, `ca.crt`, `probe.crt`, and
`probe.key`. The probe certificate must resolve to a configured reader identity;
the default CN is `rolloutplane-reader`. A typical setup is:

```bash
kubectl create secret generic rolloutplane-mtls \
  --from-file=tls.crt=server.crt \
  --from-file=tls.key=server.key \
  --from-file=ca.crt=ca.crt \
  --from-file=probe.crt=reader.crt \
  --from-file=probe.key=reader.key
kubectl apply -f deploy/kubernetes/rolloutplane.yaml
```

The caller needs a certificate signed by the configured client CA and must pass
its CA, private key, and certificate chain to `RemoteRolloutPlane`. By default,
exact CN or subject-alternative-name values map to
`rolloutplane-reader`, `rolloutplane-worker`, or `rolloutplane-admin`. Repeated
daemon identity flags replace those defaults. Reader, worker, and admin behavior
is verified through a real ephemeral-CA gRPC smoke test in
`scripts/mtls_smoke.py`.

The container build pins the Python 3.12 slim base by digest, installs the exact
locked `uv` release, exports hash-checked dependencies from `uv.lock`, and
installs a no-dependency project wheel in the runtime stage. The checked-in
StatefulSet tag is still a deployment template: release automation or the
operator must replace it with the published registry digest before a paid or
reproducible production run. Kubernetes probes override image-level assumptions
with the correct mTLS client material; Compose defines its own plaintext local
health check.

SQLite makes this a one-replica control plane. Environment workers, inference
servers, and trainers can all scale independently. Horizontal RolloutPlane
replicas require a shared transactional backend such as Postgres.

## Archives and reproducibility

`RunArchiveExporter` first starts a SQLite read transaction, establishes the WAL
snapshot, then records the cutoff timestamp. Commits made by another writer
after that boundary cannot leak into the export. A verified backup of that exact
snapshot is then materialized; the exporter never independently walks mutable
live tables.

If a run consumes a speculative bundle promoted using evidence produced by an
earlier run, export closes over the required external candidate and evaluation
rows. The verifier permits only evidence related to a bundle actually consumed
by the requested run.

An archive contains:

1. `run.jsonl`
2. `leases.jsonl`
3. `checkpoints.jsonl`
4. `speculator_candidates.jsonl`
5. `speculator_evaluations.jsonl`
6. `events.jsonl`
7. `metrics.jsonl`
8. `bundle_promotions.jsonl`
9. `bundles.jsonl`
10. `manifest.json`

The manifest records run ID, export/snapshot cutoff, producer version, database
schema, artifact-payload policy, and per-file record count, byte size, and
SHA-256 digest. JSONL uses canonical sorted compact JSON.

Verification requires exactly those nine JSONL files plus the manifest. It
rejects duplicate, unsafe, or encrypted ZIP members, missing/extra files, size
or digest mismatch, record-count mismatch, invalid JSON, and rows that fail the
corresponding domain model. Defaults bound the manifest to 1 MiB, each member to
256 MiB, aggregate uncompressed input to 1 GiB, and each JSONL record to 16 MiB.
Events and metrics are parsed as streams rather than retained as model lists.

Semantic checks cover all content-addressed references and parent lineage,
lease-canonical event identity, the rollout FSM, policy-step/runtime
attestation, one-to-one event/metric facts, candidate target/alias policy
identity, evaluator provenance, and promotion reconstruction.

This is integrity checking, not malicious tamper evidence. The manifest and
digests are stored inside the same mutable archive. Authenticity requires an
external signature, transparency log, or independently published archive hash.

Artifact references are exported; model weights, datasets, Factorio saves, and
large traces remain in their own artifact store. `artifact_payloads_included`
is false.

## Operations

The `rollout-plane` CLI provides:

- service health, including mTLS client material;
- run creation, status updates, and listing;
- bundle and checkpoint registration;
- event and metric inspection;
- statistics, readiness, and SQLite integrity checks;
- online backup;
- run archive export; and
- archive verification.

The `rolloutplaned` daemon supports bounded concurrent RPCs, bounded message
size and append admission, keepalive, graceful shutdown, TLS server identity,
mandatory client authentication, and repeatable reader/worker/admin certificate
identity mappings.

## Verification performed

The repository's validation gate is:

```bash
uv sync --extra dev --locked
uv run python scripts/generate_proto.py
git diff --exit-code -- src/rolloutplane/contracts/proto
uv run ruff check .
uv run mypy src tests scripts/mtls_smoke.py
uv run pytest
uv run python scripts/mtls_smoke.py
uv run python examples/run_control.py
uv run python examples/evolving_policy.py
uv run python benchmarks/ledger_latency.py
uv run python benchmarks/grpc_throughput.py
uv build
docker build -t rolloutplane:0.2.0 .
docker compose -f deploy/docker-compose.yml config --quiet
```

The final local gate passed Ruff, strict mypy over 50 source files, and 85 tests.
Both executable examples, stable protobuf regeneration, source/wheel packaging,
Compose parsing, Kubernetes YAML parsing, the real mTLS role smoke, a locked OCI
build, gRPC health, and graceful container termination with exit code zero also
passed.

On this Windows/Python 3.12 workstation, 200 batches of 64 lifecycle-valid
events measured:

| Path | Median batch | p95 batch | Mean throughput |
|---|---:|---:|---:|
| Embedded SQLite | 6.469 ms | 27.723 ms | 7,010 events/s |
| Loopback gRPC + SQLite | 8.703 ms | 28.278 ms | 5,678 events/s |

These are smoke measurements, not capacity claims. CI runs lint, strict typing,
tests, both benchmarks, protobuf drift, and wheel/source builds on Python 3.11,
3.12, and 3.13 across Windows and Ubuntu. A separate Ubuntu job runs the mTLS
role smoke, builds the image, starts the daemon, and waits for a healthy gRPC
response.

Coverage includes:

- migration from schema 1 and repair of early schema 2;
- rejection of future schemas;
- stale content-address detection after nested mapping mutation;
- immutable event/buffer snapshots after nested mapping mutation;
- finite-number contract enforcement;
- transaction-wide batch rollback;
- concurrent sequence claims from independent SQLite connections;
- lease-authoritative event identity, strict rollout lifecycle, lease expiry,
  lineage, terminal runs, and entry-failure cleanup;
- alias compare-and-swap and evidence-gated promotion;
- sequential speculator refresh, stale-target rejection, prospective vLLM
  validation, and checkpoint/bundle identity;
- runtime inference, required policy-step, and request-sampling mismatch;
- query-bound and high-water pagination;
- buffer cancellation/close/failure races;
- embedded, insecure gRPC, and mTLS role round trips; and
- archive resource limits, snapshot cutoff, cross-run promotion closure,
  corruption, and semantic validation.

Measured benchmark numbers are machine-dependent and should be captured with
hardware, filesystem, Python, and batch-size metadata for any published claim.
The CI budgets are guards against severe regression, not universal throughput
guarantees.

## Integration recipe

The minimum training-side sequence is:

1. Register a `TrainingRun` and transition it to `running`.
2. Register the active training checkpoint.
3. Register a complete target-only `InferenceBundle` with explicit sampling.
4. Create or compare-and-swap the serving alias.
5. Project engine and request configuration through `PrimeRLAdapter`.
6. Acquire a `RolloutSession` for each episode or decision chunk.
7. Have the serving runtime expose actual component digests, seed, and policy
   step for every response.
8. Create an `InferenceAttestation` with `InferenceRuntimeCallback` and enqueue
   it through `record_inference_completed`.
9. Record environment effects, reward channels, exact termination cause, and
   artifact references.
10. Close the session and checkpoint longer work into a new child chunk.
11. Periodically export and verify a run archive.

For DSpark refresh:

1. Feed real verification blocks into `SpeculatorRefreshMonitor`.
2. Train a draft outside the rollout hot path.
3. Register it as a candidate against the exact target-only bundle.
4. Move it through training and evaluating.
5. Evaluate multiple sampling regimes and structured-output cases.
6. Store the evaluator, seed, dataset digest, and result artifact.
7. Let the store compute the gate.
8. Promote only through `SpeculatorCoordinator`.

Executable versions of the lifecycle and promotion flow are in
`examples/run_control.py` and `examples/evolving_policy.py`.

## Known limitations

These are explicit boundaries, not hidden completeness claims:

1. **Runtime trust.** Attestation validates reported identity. It does not prove
   that an inference server reported its loaded weights honestly.
2. **No version routing.** RolloutPlane does not route requests to a particular
   vLLM replica or pin a Prime-RL policy version for the lifetime of an episode.
3. **SQLite availability.** One service replica and one writer are supported.
   WAL improves read concurrency but does not provide HA.
4. **Coarse certificate roles.** Method authorization is reader/worker/admin,
   with exact configured CN/SAN strings. There is no external identity provider,
   certificate revocation service, short-lived credential issuer, or per-run
   authorization policy.
5. **Internal archive hashes.** Archives are digest-verified but unsigned.
6. **External artifacts.** References are recorded, but RolloutPlane does not
   upload, download, retain, or verify artifact payload bytes.
7. **No adaptive curriculum.** Task generation and sampling remain with the
   environment/orchestrator.
8. **No process advantage algorithm.** Fine-grained metrics are available, but
   Prime-RL token/turn advantage construction is not implemented here.
9. **No live mid-trajectory branching scheduler.** Parent chunks and checkpoints
   are represented; sampler-level branch orchestration remains upstream work.
10. **Mutable live listings.** Keyset pagination prevents ordering errors, but
    only an archive is a full cross-table snapshot.
11. **No signed evaluator execution.** Evaluation artifacts and evaluator
    digests are required, but RolloutPlane does not run the evaluator in a TEE
    or independently recompute its aggregate metrics.
12. **JSON-over-protobuf.** Domain validation is strong, but fully typed protobuf
    messages could give non-Python clients better compile-time compatibility.

## Prioritized future work

### 0.3: production rollout integration

- Implement an official Prime-RL/Verifiers v1 callback package that obtains
  actual request IDs, target policy versions, seeds, and logprob metadata.
- Define a serving-runtime identity handshake and fail closed when the loaded
  target digest is unavailable.
- Add policy-version pinning or maximum-staleness enforcement for long episodes.
- Add a checkpoint-derived sampler for branch-local GRPO groups.
- Publish golden end-to-end fixtures using a small real vLLM model.

### 0.4: scalable control plane

- Introduce a storage protocol and Postgres implementation.
- Add transactional outbox or streaming export for Viz and data lakes.
- Integrate short-lived workload identities, certificate rotation/revocation,
  and optional per-run authorization above the existing method roles.
- Add OpenTelemetry trace propagation and service-level saturation metrics.
- Add schema-compatibility tests for at least one non-Python gRPC client.

### Evidence and artifact hardening

- Sign archives externally and optionally publish hashes to a transparency log.
- Verify referenced artifact payload digests during export or import.
- Add evaluator manifests containing source revision, container digest,
  hardware, dependency lock, dataset split, and command line.
- Add optional canonical replay packages for game-state checkpoints.

### Speculative decoding research

- Train and refresh the speculator asynchronously from accepted target blocks.
- Measure parity and speed across temperatures, structured outputs, long
  contexts, and policy checkpoints.
- Support per-model promotion policies rather than one default gate.
- Record memory, batch-size, prompt-length, and concurrency strata so apparent
  speedups cannot hide a worse operating regime.
- Study whether one speculator can track a moving LoRA adapter or whether draft
  refresh must follow each policy interval.

### Long-horizon RL

- Separate episode, decision-chunk, and primitive-action reward channels.
- Implement causal checkpoint comparisons and branch-local advantages.
- Add return/value artifacts without placing a critic in the control plane.
- Support policy-consistent episode pinning across asynchronous trainer updates.
- Add retention and compaction policies for months-long runs.

## Open questions

1. What exact vLLM or Prime-RL hook will be the authoritative source of the
   loaded target digest and per-request policy step?
2. Should a long Factorio episode pin one policy version throughout, or should
   policy boundaries define decision chunks with explicit parent lineage?
3. Which sampling parameters may vary per task while still sharing one bundle,
   and which require a distinct bundle identity?
4. What corpus and perturbation suite should define speculator parity for
   structured tool calls and game-agent code?
5. Should speculator promotion require multiple independent evaluation jobs or
   one signed aggregate artifact?
6. Which workload identity system should issue and rotate the already-separated
   reader, worker, and admin credentials on the first paid cluster?
7. When does SQLite become the limiting resource: number of workers, event
   volume, archive frequency, or availability requirements?
8. Should the first Postgres version preserve the JSON body tables or normalize
   more of the contracts?
9. Where should artifact payloads live, and who owns retention and garbage
   collection when a run is deleted?
10. What external signing identity should attest public benchmark archives?
11. Which process-reward signals belong in RolloutPlane facts versus an
   algorithm-specific Prime-RL extension?
12. What minimum real-model end-to-end test must pass before 0.2 is tagged as
   ready for community-funded training?
