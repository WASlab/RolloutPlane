from __future__ import annotations

import pytest

from rolloutplane.adapters import PrimeRLAdapter, VLLMAdapter
from rolloutplane.models import InferenceBundle


def test_vllm_dspark_projection_is_strict(bundle: InferenceBundle) -> None:
    arguments = VLLMAdapter.engine_arguments(bundle)
    assert arguments["speculative_config"]["method"] == "dspark"
    assert arguments["speculative_config"]["rejection_sample_method"] == "strict"


def test_prime_rl_projection_preserves_unrelated_config(bundle: InferenceBundle) -> None:
    result = PrimeRLAdapter.apply(
        {"trainer": {"optim": {"lr": 3e-6}}},
        bundle,
        rolloutplane_target="rolloutplane:50051",
    )
    assert result["trainer"]["optim"]["lr"] == 3e-6
    assert result["rolloutplane"]["bundle_id"] == bundle.bundle_id


def test_non_strict_speculation_is_rejected(bundle: InferenceBundle) -> None:
    assert bundle.speculator
    unsafe = bundle.model_copy(
        update={
            "bundle_id": None,
            "speculator": bundle.speculator.model_copy(
                update={"metadata": {"rejection_sample_method": "typical"}}
            ),
        }
    )
    with pytest.raises(ValueError):
        VLLMAdapter.engine_arguments(unsafe)

