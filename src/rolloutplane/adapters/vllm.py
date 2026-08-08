"""vLLM configuration projection from an immutable inference bundle."""

from __future__ import annotations

import re
from typing import Any

from rolloutplane.models import InferenceAttestation, InferenceBundle


class VLLMAdapter:
    @staticmethod
    def _snapshot(bundle: InferenceBundle) -> InferenceBundle:
        # Frozen Pydantic models can still contain caller-mutated dictionaries.
        # Revalidation catches a stale content address before configuration launch.
        return InferenceBundle.model_validate(bundle.model_dump())

    @staticmethod
    def _modern_rejection_names(version: str) -> bool:
        match = re.match(r"^(\d+)\.(\d+)", version)
        if not match:
            return True
        major, minor = (int(value) for value in match.groups())
        return major > 0 or minor >= 23

    @classmethod
    def _rejection_method(cls, bundle: InferenceBundle) -> str:
        assert bundle.speculator is not None
        configured = str(bundle.speculator.metadata.get("rejection_sample_method", "standard"))
        if configured in {"synthetic", "block", "typical"}:
            raise ValueError(
                "RL rollout bundles require distribution-preserving rejection sampling"
            )
        if cls._modern_rejection_names(bundle.engine.version):
            if configured in {"strict", "probabilistic"}:
                return "standard"
            if configured != "standard":
                raise ValueError(f"unsupported vLLM rejection sampling method: {configured}")
            return configured
        if configured == "standard":
            return "strict"
        if configured not in {"strict", "probabilistic"}:
            raise ValueError(f"unsupported legacy vLLM rejection sampling method: {configured}")
        return configured

    @classmethod
    def validate(cls, bundle: InferenceBundle) -> None:
        bundle = cls._snapshot(bundle)
        cls._validate_snapshot(bundle)

    @classmethod
    def validate_attestation(
        cls,
        bundle: InferenceBundle,
        attestation: InferenceAttestation,
    ) -> None:
        """Validate observed inference identity against a pinned bundle.

        This comparison proves only that the values reported by the runtime
        match the lease's bundle.  It cannot prove that a server reported its
        loaded weights honestly, and it cannot detect a mid-request weight
        swap unless the serving layer exposes an observed policy step or
        content digest for that request.
        """

        bundle = cls._snapshot(bundle)
        cls._validate_snapshot(bundle)
        attestation = InferenceAttestation.model_validate(attestation.model_dump())
        observed = {
            "target": attestation.target_digest,
            "tokenizer": attestation.tokenizer_digest,
            "engine": attestation.engine_digest,
            "speculator": attestation.speculator_digest,
        }
        expected = {
            "target": bundle.target.digest,
            "tokenizer": bundle.tokenizer.digest,
            "engine": bundle.engine.digest,
            "speculator": bundle.speculator.digest if bundle.speculator else None,
        }
        for name, expected_digest in expected.items():
            observed_digest = observed[name]
            if observed_digest != expected_digest:
                raise ValueError(
                    f"observed {name} digest does not match pinned bundle: "
                    f"expected {expected_digest!r}, got {observed_digest!r}"
                )
            if observed_digest is not None and not observed_digest:
                raise ValueError(f"observed {name} digest must not be empty")
        if attestation.sampling != bundle.sampling:
            raise ValueError("observed effective sampling does not match pinned bundle")
        if attestation.policy_step is None:
            raise ValueError("runtime attestation requires an observed policy_step")
        if attestation.policy_step != bundle.policy_step:
            raise ValueError(
                "observed policy_step does not match pinned bundle: "
                f"expected {bundle.policy_step!r}, got {attestation.policy_step!r}"
            )

    @classmethod
    def _validate_snapshot(cls, bundle: InferenceBundle) -> None:
        bundle.validate_sampling_contract()
        for component, label in (
            (bundle.target, "target"),
            (bundle.tokenizer, "tokenizer"),
            (bundle.engine, "engine"),
            (bundle.speculator, "speculator"),
        ):
            if component is not None and not component.digest:
                raise ValueError(f"{label} component is not pinned by content digest")
        if not bundle.speculator:
            return
        metadata = bundle.speculator.metadata
        method = str(metadata.get("method", "dspark"))
        speculative_tokens = int(metadata.get("num_speculative_tokens", 7))
        if speculative_tokens <= 0:
            raise ValueError("num_speculative_tokens must be positive")
        block_size = int(metadata.get("block_size", speculative_tokens))
        if method == "dspark" and speculative_tokens < block_size:
            raise ValueError("DSpark num_speculative_tokens must cover the checkpoint block size")
        expected_target = metadata.get("target_model")
        if expected_target and expected_target != bundle.target.name:
            raise ValueError("speculator was trained for a different target model")
        expected_digest = metadata.get("target_digest")
        if expected_digest and expected_digest != bundle.target.digest:
            raise ValueError("speculator was trained for a different target checkpoint")
        expected_tokenizer = metadata.get("tokenizer_digest")
        if expected_tokenizer and expected_tokenizer != bundle.tokenizer.digest:
            raise ValueError("speculator tokenizer does not match the target tokenizer")
        cls._rejection_method(bundle)

    @classmethod
    def engine_arguments(cls, bundle: InferenceBundle) -> dict[str, Any]:
        bundle = cls._snapshot(bundle)
        cls._validate_snapshot(bundle)
        arguments: dict[str, Any] = {
            "model": bundle.target.uri or bundle.target.name,
            "tokenizer": bundle.tokenizer.uri or bundle.tokenizer.name,
        }
        target_revision = bundle.target.metadata.get("revision")
        tokenizer_revision = bundle.tokenizer.metadata.get("revision")
        if target_revision:
            arguments["revision"] = target_revision
        if tokenizer_revision:
            arguments["tokenizer_revision"] = tokenizer_revision
        if bundle.speculator:
            metadata = bundle.speculator.metadata
            speculative_config: dict[str, Any] = {
                "method": metadata.get("method", "dspark"),
                "model": bundle.speculator.uri or bundle.speculator.name,
                "num_speculative_tokens": int(metadata.get("num_speculative_tokens", 7)),
                "rejection_sample_method": cls._rejection_method(bundle),
            }
            revision = metadata.get("revision") or bundle.speculator.version
            if revision:
                speculative_config["revision"] = revision
            arguments["speculative_config"] = speculative_config
        return arguments
