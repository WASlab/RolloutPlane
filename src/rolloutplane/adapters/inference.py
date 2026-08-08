"""Runtime-observed inference provenance callbacks.

The objects in this module deliberately do not infer runtime identity from the
pinned bundle.  A serving integration must obtain every ``observed_*`` value
from its own request response, model-loader state, or trusted side channel.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from copy import deepcopy
from typing import Any

from rolloutplane.adapters.environment import EnvironmentRecorder
from rolloutplane.adapters.vllm import VLLMAdapter
from rolloutplane.models import (
    EventType,
    InferenceAttestation,
    InferenceBundle,
    MetricPoint,
    RolloutEvent,
    VerificationBlock,
)


class InferenceRuntimeCallback:
    """Validate observed runtime identity and construct completion evidence.

    The callback never copies expected digests or sampling settings out of the
    bundle into an attestation.  Callers must pass values observed for the
    actual inference request.  When a recorder is supplied, ``completed_event``
    constructs and returns an ``INFERENCE_COMPLETED`` event through that
    recorder; durable append remains the caller's/event-writer's responsibility.

    Validation is only as trustworthy as the serving runtime's identity
    report. ``policy_step`` is mandatory and makes mixed-policy trajectories
    rejectable, but this class cannot detect a serving runtime that lies about
    its loaded weights.
    """

    def __init__(
        self,
        bundle: InferenceBundle,
        *,
        recorder: EnvironmentRecorder | None = None,
    ) -> None:
        self.bundle = InferenceBundle.model_validate(bundle.model_dump())
        VLLMAdapter.validate(self.bundle)
        self.recorder = recorder
        if recorder is not None:
            self._validate_recorder(recorder)

    @staticmethod
    def _sampling_snapshot(sampling: Mapping[str, Any]) -> dict[str, Any]:
        if not all(isinstance(key, str) for key in sampling):
            raise ValueError("effective sampling keys must be strings")
        snapshot = deepcopy(dict(sampling))
        try:
            json.dumps(snapshot, allow_nan=False, sort_keys=True, separators=(",", ":"))
        except (TypeError, ValueError) as error:
            raise ValueError("effective sampling must be finite JSON data") from error
        return snapshot

    def _validate_recorder(self, recorder: EnvironmentRecorder) -> None:
        if recorder.lease.bundle_id != self.bundle.bundle_id:
            raise ValueError("environment recorder lease is pinned to a different bundle")

    def attest(
        self,
        *,
        observed_target_digest: str,
        observed_tokenizer_digest: str,
        observed_engine_digest: str,
        observed_speculator_digest: str | None,
        effective_sampling: Mapping[str, Any],
        request_seed: int | None,
        policy_step: int,
    ) -> InferenceAttestation:
        """Build an attestation strictly from runtime-observed values.

        A missing request seed and a missing speculator are representable;
        policy generation is not. Every identity and sampling field is
        compared with the pinned bundle before returning.
        """

        for name, digest in (
            ("target", observed_target_digest),
            ("tokenizer", observed_tokenizer_digest),
            ("engine", observed_engine_digest),
        ):
            if not digest:
                raise ValueError(f"observed {name} digest must not be empty")
        if observed_speculator_digest == "":
            raise ValueError("observed speculator digest must be non-empty or None")

        attestation = InferenceAttestation(
            target_digest=observed_target_digest,
            tokenizer_digest=observed_tokenizer_digest,
            engine_digest=observed_engine_digest,
            speculator_digest=observed_speculator_digest,
            sampling=self._sampling_snapshot(effective_sampling),
            request_seed=request_seed,
            policy_step=policy_step,
        )
        VLLMAdapter.validate_attestation(self.bundle, attestation)
        return attestation

    def completed_event(
        self,
        *,
        observed_target_digest: str,
        observed_tokenizer_digest: str,
        observed_engine_digest: str,
        observed_speculator_digest: str | None,
        effective_sampling: Mapping[str, Any],
        request_seed: int | None,
        policy_step: int,
        recorder: EnvironmentRecorder | None = None,
        verification: VerificationBlock | None = None,
        payload: dict[str, Any] | None = None,
        metrics: tuple[MetricPoint, ...] = (),
    ) -> RolloutEvent:
        """Construct an attested completion event through a matching recorder."""

        selected_recorder = recorder or self.recorder
        if selected_recorder is None:
            raise ValueError("an EnvironmentRecorder is required to construct an event")
        self._validate_recorder(selected_recorder)
        attestation = self.attest(
            observed_target_digest=observed_target_digest,
            observed_tokenizer_digest=observed_tokenizer_digest,
            observed_engine_digest=observed_engine_digest,
            observed_speculator_digest=observed_speculator_digest,
            effective_sampling=effective_sampling,
            request_seed=request_seed,
            policy_step=policy_step,
        )
        event = selected_recorder.inference_completed(
            attestation,
            verification=verification,
            payload=payload,
            metrics=metrics,
        )
        if event.event_type != EventType.INFERENCE_COMPLETED:  # pragma: no cover
            raise RuntimeError("environment recorder returned the wrong event type")
        return event
