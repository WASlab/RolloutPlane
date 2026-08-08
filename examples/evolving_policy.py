"""Synthetic proof that drift triggers an evidence-gated speculator promotion."""

from __future__ import annotations

from rolloutplane import (
    ArtifactRef,
    EmbeddedRolloutPlane,
    InferenceBundle,
    RuntimeComponent,
    TrainingRun,
)
from rolloutplane.models import (
    EventType,
    MetricPoint,
    RolloutEvent,
    RunStatus,
    SpeculatorCandidate,
    SpeculatorCandidateStatus,
    SpeculatorEvaluation,
    VerificationBlock,
)
from rolloutplane.speculation import AcceptanceWindow, SpeculatorCoordinator


def target_bundle(target_version: str) -> InferenceBundle:
    policy_step = int(target_version.rsplit("-", 1)[-1])
    return InferenceBundle(
        target=RuntimeComponent(
            name="synthetic-policy",
            version=target_version,
            digest=f"sha256:target-{target_version}",
        ),
        tokenizer=RuntimeComponent(
            name="synthetic-tokenizer", version="1", digest="sha256:synthetic-tokenizer-1"
        ),
        engine=RuntimeComponent(
            name="vllm", version="0.24.0", digest="sha256:vllm-0.24.0"
        ),
        policy_step=policy_step,
        sampling={
            "temperature": 1.0,
            "top_p": 1.0,
            "logprobs": True,
            "max_completion_tokens": 1_024,
        },
    )


def draft_component(draft_version: str) -> RuntimeComponent:
    return RuntimeComponent(
        name="synthetic-dspark",
        version=draft_version,
        digest=f"sha256:draft-{draft_version}",
        metadata={
            "method": "dspark",
            "num_speculative_tokens": 7,
            "rejection_sample_method": "standard",
        },
    )


def block(accepted: int, total: int = 10) -> VerificationBlock:
    return VerificationBlock(
        start_token_index=0,
        proposed_token_ids=tuple(range(total)),
        accepted=tuple(index < accepted for index in range(total)),
    )


def main() -> None:
    with EmbeddedRolloutPlane() as plane:
        run = plane.register_run(
            TrainingRun(
                name="speculator-refresh",
                algorithm="grpo",
                model="synthetic-policy",
                environment="factorio/microtasks-v1",
            )
        )
        plane.update_run_status(run.run_id, RunStatus.RUNNING)
        target = plane.register_bundle(target_bundle("theta-1"))
        plane.promote_bundle("production", target.bundle_id or "")
        drift = AcceptanceWindow(
            baseline_acceptance=0.8,
            window_blocks=8,
            minimum_blocks=4,
            relative_drop_threshold=0.2,
        )
        decision = None
        for _ in range(4):
            decision = drift.observe(block(5))
        assert decision and decision.should_refresh
        plane.append(
            RolloutEvent(
                event_type=EventType.DRIFT_DETECTED,
                run_id=run.run_id,
                bundle_id=target.bundle_id,
                metrics=(
                    MetricPoint(
                        name="speculation.acceptance_rate",
                        value=decision.current_acceptance,
                        unit="ratio",
                    ),
                ),
            )
        )

        candidate = plane.register_speculator_candidate(
            SpeculatorCandidate(
                run_id=run.run_id,
                target_bundle_id=target.bundle_id or "",
                expected_alias_bundle_id=target.bundle_id,
                speculator=draft_component("phi-1"),
                trained_from_step=target.policy_step or 0,
            )
        )
        plane.update_speculator_candidate_status(
            candidate.candidate_id, SpeculatorCandidateStatus.TRAINING
        )
        plane.update_speculator_candidate_status(
            candidate.candidate_id, SpeculatorCandidateStatus.EVALUATING
        )
        coordinator = SpeculatorCoordinator(plane.store)
        evidence = coordinator.evaluate(
            SpeculatorEvaluation(
                candidate_id=candidate.candidate_id,
                greedy_match_rate=1.0,
                mean_target_logprob_error=0.00001,
                structured_output_validity_delta=0.0,
                target_tokens_per_second_ratio=1.22,
                sample_count=512,
                sampling_regime_count=2,
                structured_output_sample_count=64,
                evaluation_protocol="speculator-parity/v1",
                dataset_digest="sha256:synthetic-parity-corpus-v1",
                evaluation_seed=7,
                evaluator=RuntimeComponent(
                    name="rolloutplane-speculator-evaluator",
                    version="0.2.0",
                    digest="sha256:evaluator-0.2.0",
                ),
                evidence_artifact=ArtifactRef(
                    uri="memory://speculator/evaluation.json",
                    digest="sha256:synthetic-evaluation",
                    media_type="application/json",
                ),
            )
        )
        promotion = coordinator.promote(candidate.candidate_id, alias="production")
        plane.update_run_status(run.run_id, RunStatus.COMPLETED)
        print(
            f"promoted {promotion.bundle.bundle_id}: "
            f"acceptance drift {decision.current_acceptance:.2f}, "
            f"speed ratio {evidence.target_tokens_per_second_ratio:.2f}"
        )


if __name__ == "__main__":
    main()
