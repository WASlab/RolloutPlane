# Integration boundaries

## Prime-RL

The initial integration is an adapter and orchestration callback, not a Prime-RL
fork. `PrimeRLAdapter.apply` projects a pinned bundle's engine identity into
either the integrated `inference.vllm_extra` shape or the standalone inference
service's top-level `vllm_extra`. It independently projects the canonical
request policy into Prime-RL 0.7's `orchestrator.train.sampling` and rejects
configurations where sampling would be silently ignored.
`PrimeRLAdapter.control_metadata` returns RolloutPlane identifiers separately
because current Prime-RL configurations are validated models and should not
receive an unknown `rolloutplane` table.

The rollout sampler/orchestrator should:

1. register the training run and active checkpoint;
2. acquire a bundle-pinned lease before sampling;
3. retain the target, tokenizer, engine, and speculator for the decision chunk;
4. emit batched lifecycle, timing, reward, and termination evidence;
5. close the session on terminal, truncation, cancellation, or exception;
6. publish a new bundle when a synchronized target checkpoint becomes active;
7. create future leases from that bundle without mutating in-flight work.

Every newly published bundle explicitly pins `temperature`, `top_p`,
`logprobs`, and `max_completion_tokens`. The runtime callback must report the
actual loaded component digests, effective sampling, request seed, and policy
step. The policy step is part of immutable bundle identity and is mandatory for
new launch and inference records. RolloutPlane compares observed values to the
lease-pinned bundle; it never fabricates an attestation from desired
configuration.

Prime-RL 0.7 provides the trainer, inference service, weight synchronization,
and optimization algorithms. RolloutPlane owns neither advantages nor policy
updates. Process-credit algorithms can consume the run/task/checkpoint/turn
identifiers and metrics recorded here without moving the simulator into the
trainer.

## vLLM and DSpark

`VLLMAdapter.engine_arguments` generates the target and speculative configuration
for vLLM. It validates optional target, target-digest, and tokenizer-digest
metadata on the speculator. For current vLLM, exact rejection sampling is
represented by `standard`; the legacy exact aliases `strict` and `probabilistic`
are normalized for compatible releases. Approximate acceptance modes are rejected
because they can change the sampled target distribution and invalidate RL
log-probability evidence.

DSpark refresh is intentionally asynchronous:

```text
target advances / acceptance drifts
       │
       ▼
candidate training outside rollout path
       │
       ▼
equivalence + logprob + validity + throughput evaluation
       │
       ▼
atomic alias promotion for future leases
```

The training stack must optimize from target-policy log probabilities, never
draft-model probabilities. RolloutPlane stores the verification evidence but
does not recompute inference probabilities.

`InferenceRuntimeCallback` detects a mismatch only when the serving runtime
reports truthful per-request identity. RolloutPlane 0.2 does not route requests
to a versioned vLLM replica and cannot detect an unreported weight swap. The
deployment integration must therefore expose the actually loaded target digest
and policy step, or fail closed.

The callback is a library boundary, not a patch already installed inside
Prime-RL or vLLM. The first real-model integration must invoke it from the
weight-synchronization/request-completion path that knows Prime-RL's active
policy version and the serving process's loaded artifacts.

## Verifiers v1, AgentENV, and game environments

`EnvironmentRecorder` and `RolloutSession` are framework-neutral. A Verifiers v1
harness or AgentENV worker maps native callbacks into RolloutPlane events. The
environment remains responsible for state reset, actions, observations,
checkpoint/restore, and engine-grounded rewards.

The recommended split is:

```text
Prime-RL / sampler
    ├── direct request ──► vLLM
    ├── direct request ──► environment service
    └── batched evidence ──► RolloutPlane
```

Factorio is one consumer, not an architectural dependency. Its events should
include reward vectors, state-progress comparisons, actor state, and exhaustive
termination causes. Death, train collision, timeout, stuck detection,
infrastructure loss, invalid programs, and verifier failure remain separately
queryable rather than collapsing to reward zero.

## RolloutPlane Viz

Viz reads the paginated run/event/metric APIs and fetches bundle provenance. It
does not share the SQLite file with RolloutPlane and does not run inside the
training process. Reproducible reports should pin run IDs, timestamp cutoffs,
query filters, transformation settings, source bundle IDs, and software version.

## Source compatibility checked for 0.2

- [Prime-RL repository and release history](https://github.com/PrimeIntellect-ai/prime-rl)
- [Verifiers environments](https://docs.primeintellect.ai/verifiers/environments)
- [vLLM 0.24 configuration API](https://docs.vllm.ai/en/v0.24.0/api/vllm/config/)
- [vLLM speculative configuration](https://docs.vllm.ai/en/stable/api/vllm/config/speculative/)
- [DSpark integration guide](https://docs.vllm.ai/projects/speculators/en/latest/user_guide/algorithms/dspark/)

These are compatibility targets, not vendored dependencies. Keep them pinned in
deployment configuration and re-run adapter fixtures before an upstream upgrade.
