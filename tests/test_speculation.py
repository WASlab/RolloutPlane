from __future__ import annotations

from rolloutplane.models import VerificationBlock
from rolloutplane.promotion import PromotionGate, PromotionReport
from rolloutplane.speculation import (
    AcceptanceWindow,
    RefreshPolicy,
    SpeculatorRefreshMonitor,
)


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
            sample_count=512,
            sampling_regime_count=2,
            structured_output_sample_count=64,
        )
    )
    assert "wall-clock speedup" in gate.failures(
        PromotionReport(
            greedy_match_rate=1.0,
            mean_target_logprob_error=1e-5,
            structured_output_validity_delta=0,
            target_tokens_per_second_ratio=0.99,
            sample_count=512,
            sampling_regime_count=2,
            structured_output_sample_count=64,
        )
    )


def test_refresh_monitor_combines_policy_and_measured_drift() -> None:
    monitor = SpeculatorRefreshMonitor(
        baseline_acceptance=0.8,
        speculator_step=100,
        policy=RefreshPolicy(
            max_target_step_distance=50,
            window_blocks=4,
            minimum_blocks=3,
            relative_acceptance_drop=0.2,
        ),
    )
    assert not monitor.observe(block(8), target_step=120).should_refresh
    distance = monitor.observe(block(8), target_step=150)
    assert distance.reasons == ("target policy step distance",)

    drift_monitor = SpeculatorRefreshMonitor(
        baseline_acceptance=0.8,
        speculator_step=100,
        policy=RefreshPolicy(
            max_target_step_distance=500,
            window_blocks=4,
            minimum_blocks=3,
            relative_acceptance_drop=0.2,
        ),
    )
    drift_monitor.observe(block(5), target_step=110)
    drift_monitor.observe(block(5), target_step=111)
    drift = drift_monitor.observe(block(5), target_step=112)
    assert drift.should_refresh
    assert drift.reasons == ("measured acceptance drift",)
