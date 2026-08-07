"""Prime-RL boundary that avoids importing or forking Prime-RL."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from rolloutplane.adapters.vllm import VLLMAdapter
from rolloutplane.models import InferenceBundle


class PrimeRLAdapter:
    """Projects a bundle into Prime-RL's supported inference configuration."""

    @staticmethod
    def apply(
        config: dict[str, Any],
        bundle: InferenceBundle,
        *,
        rolloutplane_target: str | None = None,
    ) -> dict[str, Any]:
        result = deepcopy(config)
        inference = result.setdefault("inference", {})
        existing = inference.setdefault("vllm_extra", {})
        projected = VLLMAdapter.engine_arguments(bundle)
        for key, value in projected.items():
            if key in existing and existing[key] != value:
                raise ValueError(f"Prime-RL inference config conflicts with bundle: {key}")
            existing[key] = value
        result.setdefault("rolloutplane", {}).update(
            {
                "bundle_id": bundle.bundle_id,
                "target": rolloutplane_target,
            }
        )
        return result

