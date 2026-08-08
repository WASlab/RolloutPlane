# Changelog

## 0.2.0 - 2026-08-08

### Added

- Run and checkpoint lifecycle contracts with lineage.
- Keyset-paginated run, checkpoint, event, metric, and speculator queries.
- Renewable leases carrying run, task, checkpoint, attempt, and chunk context.
- Speculator candidate registration, evidence, gating, and atomic promotion.
- Exception-safe rollout sessions and reliable, observable event buffering.
- Online SQLite backup, integrity checks, store statistics, and verified archives.
- Runtime-observed inference identity/sampling attestations and Prime-RL request
  sampling projection.
- Compare-and-swap target alias updates and immutable promotion history.
- Required, content-addressed speculator evaluation evidence.
- Container, Docker Compose, and Kubernetes deployment assets.
- Loopback gRPC throughput benchmark and database migration coverage.
- Lease-authoritative rollout lifecycle enforcement and required policy-step
  attestation for new inference evidence.
- Reader/worker/admin authorization from mTLS certificate CN/SAN identities,
  bounded append admission, and a real TLS role smoke test.
- Streaming, resource-bounded archive verification with cross-run speculative
  promotion closure and semantic metric/event checks.
- Locked, digest-pinned container builds and production-shaped Kubernetes
  storage, probe, shutdown, and network controls.

### Changed

- Updated adapters for Prime-RL 0.7 configuration shapes and vLLM 0.24
  speculative-decoding semantics.
- Expanded the additive gRPC v1 service while retaining wire schema identity.
- Raised the package version to 0.2.0 and database schema to version 3. Early
  development databases marked as schema 2 are repaired idempotently.
- Reduced batched event validation from repeated history scans to one validated
  rollout frontier per transaction.

### Compatibility

- Existing 0.1 SQLite databases migrate in place without dropping legacy rows.
- The protobuf package remains `rolloutplane.v1`; 0.2 adds methods and fields
  rather than renumbering or reusing existing fields.
- Existing leases remain pinned when a new speculative bundle is promoted.

## 0.1.0 - 2026-08-07

- Initial content-addressed bundles, rollout leases, event ledger, metric facts,
  embedded/gRPC APIs, inference adapters, and promotion primitives.
