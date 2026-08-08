"""Evidence-driven draft-model refresh and promotion coordination."""

from __future__ import annotations

from dataclasses import dataclass

from rolloutplane.models import (
    SpeculatorEvaluation,
    SpeculatorPromotion,
    VerificationBlock,
)
from rolloutplane.promotion import PromotionGate
from rolloutplane.registry import SQLiteStore
from rolloutplane.speculation.drift import AcceptanceWindow, DriftDecision


@dataclass(frozen=True)
class RefreshPolicy:
    max_target_step_distance: int = 250
    window_blocks: int = 256
    minimum_blocks: int = 64
    relative_acceptance_drop: float = 0.20

    def __post_init__(self) -> None:
        if self.max_target_step_distance <= 0:
            raise ValueError("max_target_step_distance must be positive")


@dataclass(frozen=True)
class RefreshDecision:
    should_refresh: bool
    reasons: tuple[str, ...]
    target_step: int
    speculator_step: int
    step_distance: int
    acceptance: DriftDecision


class SpeculatorRefreshMonitor:
    """Combines policy drift and measured acceptance drift without training inline."""

    def __init__(
        self,
        *,
        baseline_acceptance: float,
        speculator_step: int,
        policy: RefreshPolicy | None = None,
    ) -> None:
        if speculator_step < 0:
            raise ValueError("speculator_step must be non-negative")
        self.policy = policy or RefreshPolicy()
        self.speculator_step = speculator_step
        self.acceptance = AcceptanceWindow(
            baseline_acceptance=baseline_acceptance,
            window_blocks=self.policy.window_blocks,
            minimum_blocks=self.policy.minimum_blocks,
            relative_drop_threshold=self.policy.relative_acceptance_drop,
        )

    def observe(self, block: VerificationBlock, *, target_step: int) -> RefreshDecision:
        if target_step < self.speculator_step:
            raise ValueError("target_step cannot precede the speculator training step")
        drift = self.acceptance.observe(block)
        distance = target_step - self.speculator_step
        reasons = []
        if distance >= self.policy.max_target_step_distance:
            reasons.append("target policy step distance")
        if drift.should_refresh:
            reasons.append("measured acceptance drift")
        return RefreshDecision(
            should_refresh=bool(reasons),
            reasons=tuple(reasons),
            target_step=target_step,
            speculator_step=self.speculator_step,
            step_distance=distance,
            acceptance=drift,
        )


class SpeculatorCoordinator:
    """Finalizes candidate evidence and atomically promotes a passing bundle."""

    def __init__(self, store: SQLiteStore, *, gate: PromotionGate | None = None) -> None:
        self.store = store
        self.gate = gate or PromotionGate()

    def evaluate(self, evidence: SpeculatorEvaluation) -> SpeculatorEvaluation:
        return self.store.record_speculator_evaluation(evidence, gate=self.gate)

    def promote(self, candidate_id: str, *, alias: str) -> SpeculatorPromotion:
        return self.store.promote_speculator_candidate(candidate_id, alias=alias)
