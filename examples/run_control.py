"""Minimal embedded run, checkpoint, lease, event, and lifecycle example."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

from rolloutplane import (
    ArtifactRef,
    Checkpoint,
    EmbeddedRolloutPlane,
    InferenceBundle,
    RuntimeComponent,
    TrainingRun,
)
from rolloutplane.adapters import EnvironmentRecorder
from rolloutplane.models import EventType, MetricPoint, RunStatus
from rolloutplane.telemetry import RunArchiveExporter, verify_run_archive


def main() -> None:
    archive = Path(".rolloutplane/example-run.zip")
    archive.parent.mkdir(parents=True, exist_ok=True)

    # A fresh control database keeps the example repeatable while the exported
    # archive remains available for inspection after the process exits.
    with TemporaryDirectory() as directory, EmbeddedRolloutPlane(
        Path(directory) / "example.db"
    ) as plane:
        run = plane.register_run(
            TrainingRun(
                name="factorio-repair-evaluation",
                algorithm="evaluation",
                model="example-policy",
                environment="factorio/microtasks-v1",
            )
        )
        plane.update_run_status(run.run_id, RunStatus.RUNNING)
        bundle = plane.register_bundle(
            InferenceBundle(
                target=RuntimeComponent(
                    name="example-policy",
                    version="step-0",
                    digest="sha256:example-policy-step-0",
                ),
                tokenizer=RuntimeComponent(
                    name="example-tokenizer",
                    version="1",
                    digest="sha256:example-tokenizer-v1",
                ),
                engine=RuntimeComponent(
                    name="vllm", version="0.24.0", digest="sha256:vllm-0.24.0"
                ),
                policy_step=0,
                sampling={
                    "temperature": 1.0,
                    "top_p": 1.0,
                    "logprobs": True,
                    "max_completion_tokens": 1_024,
                },
                environment_contract="factorio/microtasks-v1",
                reward_contract="factorio/reward-vector/v1",
            )
        )
        plane.promote_bundle("evaluation", bundle.bundle_id or "")
        checkpoint = plane.register_checkpoint(
            Checkpoint(
                run_id=run.run_id,
                step=0,
                artifact=ArtifactRef(
                    uri="s3://example/checkpoints/step-0",
                    digest="sha256:example-checkpoint-step-0",
                ),
                bundle_id=bundle.bundle_id,
            )
        )
        lease = plane.acquire_lease(
            rollout_id=f"{run.run_id}-repair-0001-attempt-0",
            bundle_id_or_alias="evaluation",
            worker_id="local-worker",
            run_id=run.run_id,
            task_id="repair/reversed-inserter/0001",
            checkpoint_id=checkpoint.checkpoint_id,
        )
        recorder = EnvironmentRecorder(lease)
        plane.append(recorder.event(EventType.ROLLOUT_STARTED))
        plane.append(
            recorder.event(
                EventType.REWARD_RECORDED,
                payload={"reward_vector": {"task_success": 1.0, "invalid_action": 0.0}},
                metrics=(
                    MetricPoint(name="reward.task_success", value=1.0, unit="ratio"),
                ),
            )
        )
        plane.append(
            recorder.termination(
                reason="task_success",
                terminal=True,
                truncated=False,
                actor_state={"alive": True},
            )
        )
        plane.append(recorder.event(EventType.ROLLOUT_COMPLETED))
        plane.release_lease(lease.lease_id)
        plane.update_run_status(run.run_id, RunStatus.COMPLETED)

        manifest = RunArchiveExporter(plane.store).export(run.run_id, archive, overwrite=True)
        verify_run_archive(archive)
        print(
            f"run={run.run_id} checkpoint={checkpoint.checkpoint_id} "
            f"files={len(manifest.files)} archive={archive}"
        )


if __name__ == "__main__":
    main()
