from __future__ import annotations

import pytest

from rolloutplane.adapters import PrimeRLAdapter, VLLMAdapter
from rolloutplane.models import InferenceBundle


def test_vllm_dspark_projection_is_distribution_preserving(bundle: InferenceBundle) -> None:
    arguments = VLLMAdapter.engine_arguments(bundle)
    assert arguments["speculative_config"]["method"] == "dspark"
    assert arguments["speculative_config"]["rejection_sample_method"] == "standard"


def test_prime_rl_projection_preserves_unrelated_config(bundle: InferenceBundle) -> None:
    result = PrimeRLAdapter.apply(
        {
            "trainer": {"optim": {"lr": 3e-6}},
            "orchestrator": {"train": {"sampling": {}}},
        },
        bundle,
        rolloutplane_target="rolloutplane:50051",
    )
    assert result["trainer"]["optim"]["lr"] == 3e-6
    assert "rolloutplane" not in result
    metadata = PrimeRLAdapter.control_metadata(bundle, run_id="run-1")
    assert metadata["bundle_id"] == bundle.bundle_id
    assert metadata["run_id"] == "run-1"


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


def test_modern_vllm_normalizes_legacy_exact_sampler_name(
    bundle: InferenceBundle,
) -> None:
    assert bundle.speculator
    legacy_name = bundle.model_copy(
        update={
            "bundle_id": None,
            "speculator": bundle.speculator.model_copy(
                update={
                    "metadata": {**bundle.speculator.metadata, "rejection_sample_method": "strict"}
                }
            ),
        }
    )
    assert (
        VLLMAdapter.engine_arguments(legacy_name)["speculative_config"]["rejection_sample_method"]
        == "standard"
    )


def test_dspark_target_mismatch_is_rejected(bundle: InferenceBundle) -> None:
    assert bundle.speculator
    mismatched = bundle.model_copy(
        update={
            "bundle_id": None,
            "speculator": bundle.speculator.model_copy(
                update={"metadata": {**bundle.speculator.metadata, "target_model": "other/model"}}
            ),
        }
    )
    with pytest.raises(ValueError, match="different target"):
        VLLMAdapter.engine_arguments(mismatched)
