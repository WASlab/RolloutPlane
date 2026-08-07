"""vLLM configuration projection from an immutable inference bundle."""

from __future__ import annotations

from typing import Any

from rolloutplane.models import InferenceBundle


class VLLMAdapter:
    @staticmethod
    def engine_arguments(bundle: InferenceBundle) -> dict[str, Any]:
        arguments: dict[str, Any] = {
            "model": bundle.target.uri or bundle.target.name,
            "tokenizer": bundle.tokenizer.uri or bundle.tokenizer.name,
        }
        if bundle.speculator:
            metadata = bundle.speculator.metadata
            speculative_config = {
                "method": metadata.get("method", "dspark"),
                "model": bundle.speculator.uri or bundle.speculator.name,
                "num_speculative_tokens": int(metadata.get("num_speculative_tokens", 7)),
                "rejection_sample_method": metadata.get(
                    "rejection_sample_method", "strict"
                ),
            }
            if speculative_config["rejection_sample_method"] != "strict":
                raise ValueError("RL rollout bundles require strict rejection sampling")
            arguments["speculative_config"] = speculative_config
        return arguments

