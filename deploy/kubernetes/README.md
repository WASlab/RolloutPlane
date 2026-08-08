# Kubernetes deployment

This manifest is a production-shaped single-writer RolloutPlane deployment. It
does not create cluster-specific storage, certificates, or a published image
digest for you.

## Required operator inputs

1. Publish the locked image and replace
   `ghcr.io/waslab/rolloutplane:0.2.0` in `rolloutplane.yaml` with the registry
   digest, for example `repository@sha256:<published-digest>`.
2. Provide a `rolloutplane-block` StorageClass backed by local or block storage
   with working POSIX file locks and SQLite WAL semantics. Do not use an
   unvalidated network filesystem.
3. Issue a server certificate whose SAN includes the service name
   `rolloutplane` and client certificates signed by the configured client CA.
4. Create the `rolloutplane-mtls` secret in the deployment namespace.
5. Label only authorized caller pods with
   `rolloutplane.waslab.ai/client: "true"`.

The required secret keys are:

| Key | Purpose |
|---|---|
| `tls.crt` | Server certificate chain |
| `tls.key` | Server private key |
| `ca.crt` | CA used to authenticate clients and by clients to verify the server |
| `probe.crt` | Reader client certificate for pod probes |
| `probe.key` | Reader client private key for pod probes |

With the default daemon configuration, exact certificate CN or SAN identities
map to these hierarchical roles:

| Identity | Capability |
|---|---|
| `rolloutplane-reader` | Health, statistics, and all get/list/query RPCs |
| `rolloutplane-worker` | Reader capabilities plus lease and event mutation |
| `rolloutplane-admin` | Every RPC, including run/bundle/checkpoint/promotion mutation |

The probe certificate must resolve to `rolloutplane-reader`. Repeated
`--reader-client-identity`, `--worker-client-identity`, and
`--admin-client-identity` arguments replace the defaults when integrating a
cluster workload-identity convention.

Create the secret without committing keys:

```bash
kubectl create secret generic rolloutplane-mtls \
  --from-file=tls.crt=server.crt \
  --from-file=tls.key=server.key \
  --from-file=ca.crt=ca.crt \
  --from-file=probe.crt=reader.crt \
  --from-file=probe.key=reader.key
```

Then apply and inspect:

```bash
kubectl apply -f deploy/kubernetes/rolloutplane.yaml
kubectl rollout status statefulset/rolloutplane
kubectl get pod rolloutplane-0
```

Caller pods must mount their own role-appropriate client certificate and CA.
`RemoteRolloutPlane` should be created with `secure=True`, the root CA, client
private key, client certificate chain, and server-name override/service DNS when
required by the client network path.

## Operational constraints

- Keep `replicas: 1` while SQLite is the registry backend.
- The service-account token is not mounted.
- Root filesystems are read-only; only the data PVC and bounded `/tmp` are
  writable.
- SIGTERM receives a 15-second pod grace period; the daemon stops accepting work
  and gives in-flight RPCs its configured shutdown grace.
- NetworkPolicy is an additional boundary, not a replacement for mTLS roles.
- Back up through `rollout-plane backup`; do not copy a live database/WAL pair
  independently.
- Publish and retain the deployment image digest with every training-run
  configuration and evidence archive.

Run `uv run python scripts/mtls_smoke.py` before cluster deployment to exercise
the real gRPC certificate and role path with an ephemeral CA.
