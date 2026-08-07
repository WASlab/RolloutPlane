# Visualization contract

Visualization is part of experimental correctness, but rendering is not part of
the rollout runtime. RolloutPlane 0.1 stores long-form metric facts:

```text
occurred_at_ns
rollout_id
bundle_id
metric.name
metric.value
metric.unit
metric.step
metric.dimensions
```

This supports charts for:

- reward and success by task family and policy version;
- rollout wall-clock decomposition;
- target tokens/second and GPU-seconds/accepted token;
- speculative acceptance by draft position and target version;
- invalid tool calls, termination reasons, and environment stalls;
- policy/speculator drift and promotion comparisons.

The gRPC `QueryMetrics` method and `rollout-plane metrics` CLI are stable
consumption boundaries. A future visualization package may provide dashboards,
but it must consume these APIs and cannot add dependencies to the hot-path core.

High-cardinality payloads, token matrices, images, and game saves should be
stored as artifacts. Events contain typed artifact references and digests.

