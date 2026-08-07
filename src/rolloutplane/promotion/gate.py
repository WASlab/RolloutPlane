"""Correctness and speed gates for speculative bundle promotion."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PromotionReport:
    greedy_match_rate: float
    mean_target_logprob_error: float
    structured_output_validity_delta: float
    target_tokens_per_second_ratio: float


@dataclass(frozen=True)
class PromotionGate:
    minimum_greedy_match_rate: float = 1.0
    maximum_mean_target_logprob_error: float = 1e-4
    minimum_structured_output_validity_delta: float = -0.001
    minimum_target_tokens_per_second_ratio: float = 1.05

    def failures(self, report: PromotionReport) -> tuple[str, ...]:
        failures: list[str] = []
        if report.greedy_match_rate < self.minimum_greedy_match_rate:
            failures.append("greedy token parity")
        if report.mean_target_logprob_error > self.maximum_mean_target_logprob_error:
            failures.append("target logprob parity")
        if (
            report.structured_output_validity_delta
            < self.minimum_structured_output_validity_delta
        ):
            failures.append("structured-output validity")
        if (
            report.target_tokens_per_second_ratio
            < self.minimum_target_tokens_per_second_ratio
        ):
            failures.append("wall-clock speedup")
        return tuple(failures)

    def passes(self, report: PromotionReport) -> bool:
        return not self.failures(report)

