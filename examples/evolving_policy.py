"""Synthetic proof that policy drift is detected and a candidate can be promoted."""

from __future__ import annotations

from rolloutplane import EmbeddedRolloutPlane, InferenceBundle, RuntimeComponent
from rolloutplane.models import EventType, MetricPoint, RolloutEvent, VerificationBlock
from rolloutplane.promotion import PromotionGate, PromotionReport
from rolloutplane.speculation import AcceptanceWindow


def bundle(target_version: str, draft_version: str) -> InferenceBundle:
    return InferenceBundle(
        target=RuntimeComponent(
            name="synthetic-policy",
            version=target_version,
            digest=f"sha256:target-{target_version}",
        ),
        tokenizer=RuntimeComponent(name="synthetic-tokenizer", version="1"),
        engine=RuntimeComponent(name="vllm", version="0.26.0"),
        speculator=RuntimeComponent(
            name="synthetic-dspark",
            version=draft_version,
            digest=f"sha256:draft-{draft_version}",
            metadata={
                "method": "dspark",
                "num_speculative_tokens": 7,
                "rejection_sample_method": "strict",
            },
        ),
    )


def block(accepted: int, total: int = 10) -> VerificationBlock:
    return VerificationBlock(
        start_token_index=0,
        proposed_token_ids=tuple(range(total)),
        accepted=tuple(index < accepted for index in range(total)),
    )


def main() -> None:
    with EmbeddedRolloutPlane() as plane:
        initial = plane.register_bundle(bundle("theta-0", "phi-0"))
        plane.promote_bundle("production", initial.bundle_id or "")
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
                bundle_id=initial.bundle_id,
                metrics=(
                    MetricPoint(
                        name="speculation.acceptance_rate",
                        value=decision.current_acceptance,
                        unit="ratio",
                    ),
                ),
            )
        )

        candidate = plane.register_bundle(bundle("theta-1", "phi-1"))
        report = PromotionReport(
            greedy_match_rate=1.0,
            mean_target_logprob_error=0.00001,
            structured_output_validity_delta=0.0,
            target_tokens_per_second_ratio=1.22,
        )
        gate = PromotionGate()
        assert gate.passes(report)
        plane.promote_bundle("production", candidate.bundle_id or "")
        print(
            f"promoted {candidate.bundle_id}: "
            f"acceptance drift {decision.current_acceptance:.2f}, "
            f"speed ratio {report.target_tokens_per_second_ratio:.2f}"
        )


if __name__ == "__main__":
    main()

