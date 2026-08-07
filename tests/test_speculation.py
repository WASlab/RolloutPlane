from __future__ import annotations

from rolloutplane.models import VerificationBlock
from rolloutplane.promotion import PromotionGate, PromotionReport
from rolloutplane.speculation import AcceptanceWindow


def block(accepted: int) -> VerificationBlock:
    return VerificationBlock(
        start_token_index=0,
        proposed_token_ids=tuple(range(10)),
        accepted=tuple(index < accepted for index in range(10)),
    )


def test_drift_requires_window_and_threshold() -> None:
    window = AcceptanceWindow(
        baseline_acceptance=0.8,
        window_blocks=4,
        minimum_blocks=3,
        relative_drop_threshold=0.2,
    )
    assert not window.observe(block(5)).should_refresh
    assert not window.observe(block(5)).should_refresh
    assert window.observe(block(5)).should_refresh


def test_promotion_requires_correctness_and_speed() -> None:
    gate = PromotionGate()
    assert gate.passes(
        PromotionReport(
            greedy_match_rate=1.0,
            mean_target_logprob_error=1e-5,
            structured_output_validity_delta=0,
            target_tokens_per_second_ratio=1.1,
        )
    )
    assert "wall-clock speedup" in gate.failures(
        PromotionReport(
            greedy_match_rate=1.0,
            mean_target_logprob_error=1e-5,
            structured_output_validity_delta=0,
            target_tokens_per_second_ratio=0.99,
        )
    )

