"""Measured speculative-decoder drift detection."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from rolloutplane.models import VerificationBlock


@dataclass(frozen=True)
class DriftDecision:
    samples: int
    baseline_acceptance: float
    current_acceptance: float
    relative_drop: float
    should_refresh: bool


class AcceptanceWindow:
    def __init__(
        self,
        *,
        baseline_acceptance: float,
        window_blocks: int = 256,
        minimum_blocks: int = 64,
        relative_drop_threshold: float = 0.20,
    ) -> None:
        if not 0 < baseline_acceptance <= 1:
            raise ValueError("baseline_acceptance must be in (0, 1]")
        if not 0 < minimum_blocks <= window_blocks:
            raise ValueError("minimum_blocks must be in (0, window_blocks]")
        if not 0 < relative_drop_threshold < 1:
            raise ValueError("relative_drop_threshold must be in (0, 1)")
        self.baseline = baseline_acceptance
        self.minimum_blocks = minimum_blocks
        self.threshold = relative_drop_threshold
        self._rates: deque[float] = deque(maxlen=window_blocks)

    def observe(self, block: VerificationBlock) -> DriftDecision:
        self._rates.append(block.acceptance_rate)
        current = sum(self._rates) / len(self._rates)
        relative_drop = max(0.0, (self.baseline - current) / self.baseline)
        return DriftDecision(
            samples=len(self._rates),
            baseline_acceptance=self.baseline,
            current_acceptance=current,
            relative_drop=relative_drop,
            should_refresh=(
                len(self._rates) >= self.minimum_blocks
                and relative_drop >= self.threshold
            ),
        )

