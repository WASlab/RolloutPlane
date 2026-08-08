from __future__ import annotations

from typing import Any

import pytest

from rolloutplane.adapters import (
    EnvironmentRecorder,
    InferenceRuntimeCallback,
    PrimeRLAdapter,
    VLLMAdapter,
)
from rolloutplane.models import (
    EventType,
    InferenceBundle,
    RolloutLease,
    now_ns,
)


def _with_sampling(bundle: InferenceBundle, sampling: dict[str, object]) -> InferenceBundle:
    complete_sampling: dict[str, object] = dict(bundle.sampling)
    complete_sampling.update(sampling)
    candidate = bundle.model_copy(update={"bundle_id": None, "sampling": complete_sampling})
    return InferenceBundle.model_validate(candidate.model_dump())


def _prime_config(*, env_sampling: dict[str, object] | None = None) -> dict[str, Any]:
    environment: dict[str, object] = {"name": "factorio", "taskset": {"id": "factorio"}}
    if env_sampling is not None:
        environment["sampling"] = env_sampling
    return {
        "orchestrator": {"train": {"sampling": {}, "env": [environment]}},
        "inference": {"vllm_extra": {"gpu_memory_utilization": 0.9}},
    }


def test_prime_rl_projects_sampling_to_request_config_only(
    bundle: InferenceBundle,
) -> None:
    pinned = _with_sampling(
        bundle,
        {
            "temperature": 0.8,
            "top_p": 1.0,
            "logprobs": True,
            "max_completion_tokens": 512,
            "top_k": 40,
            "min_p": 0.05,
        },
    )

    result = PrimeRLAdapter.apply(_prime_config(), pinned)

    train_sampling = result["orchestrator"]["train"]["sampling"]
    assert train_sampling == {
        "temperature": 0.8,
        "max_completion_tokens": 512,
        "extra_body": {"top_k": 40, "min_p": 0.05},
    }
    engine_arguments = result["inference"]["vllm_extra"]
    assert engine_arguments["gpu_memory_utilization"] == 0.9
    assert "temperature" not in engine_arguments
    assert "max_completion_tokens" not in engine_arguments
    assert "top_k" not in engine_arguments


def test_prime_rl_merges_explicit_env_sampling_without_dropping_extra_body(
    bundle: InferenceBundle,
) -> None:
    pinned = _with_sampling(bundle, {"temperature": 0.7, "top_k": 32})
    result = PrimeRLAdapter.apply(
        _prime_config(env_sampling={"temperature": 0.7, "extra_body": {"foo": "bar"}}),
        pinned,
    )
    environment_sampling = result["orchestrator"]["train"]["env"][0]["sampling"]
    assert environment_sampling == {
        "temperature": 0.7,
        "max_completion_tokens": 1_024,
        "extra_body": {"foo": "bar", "top_k": 32},
    }


def test_prime_rl_rejects_group_and_environment_sampling_conflicts(
    bundle: InferenceBundle,
) -> None:
    pinned = _with_sampling(bundle, {"temperature": 0.7, "top_k": 32})
    group_conflict = _prime_config()
    group_conflict["orchestrator"]["train"]["sampling"] = {"temperature": 1.0}
    with pytest.raises(ValueError, match="orchestrator.train.sampling: temperature"):
        PrimeRLAdapter.apply(group_conflict, pinned)

    environment_conflict = _prime_config(env_sampling={"extra_body": {"top_k": 64}})
    with pytest.raises(ValueError, match=r"env\[0\].sampling.extra_body: top_k"):
        PrimeRLAdapter.apply(environment_conflict, pinned)


def test_prime_rl_rejects_sampling_when_no_orchestrator_can_apply_it(
    bundle: InferenceBundle,
) -> None:
    pinned = _with_sampling(bundle, {"top_p": 1.0, "logprobs": True})
    with pytest.raises(ValueError, match="no orchestrator mapping"):
        PrimeRLAdapter.apply({"vllm_extra": {}}, pinned)


@pytest.mark.parametrize(
    "sampling,match",
    [
        ({"top_p": 0.95}, "fixes top_p"),
        ({"logprobs": False}, "logprobs"),
        ({"seed": 7}, "request-only"),
        ({"extra_body": {"temperature": 0.8}}, "must not be hidden"),
    ],
)
def test_prime_rl_rejects_unrepresentable_sampling(
    bundle: InferenceBundle,
    sampling: dict[str, object],
    match: str,
) -> None:
    pinned = _with_sampling(bundle, sampling)
    with pytest.raises(ValueError, match=match):
        PrimeRLAdapter.apply(_prime_config(), pinned)


def test_runtime_callback_attests_observed_identity_and_builds_event(
    bundle: InferenceBundle,
) -> None:
    pinned = _with_sampling(bundle, {"temperature": 0.8, "top_p": 1.0})
    assert pinned.bundle_id is not None
    lease = RolloutLease(
        rollout_id="rollout-1",
        bundle_id=pinned.bundle_id,
        worker_id="worker-1",
        run_id="run-1",
        expires_at_ns=now_ns() + 60_000_000_000,
    )
    callback = InferenceRuntimeCallback(pinned, recorder=EnvironmentRecorder(lease))

    event = callback.completed_event(
        observed_target_digest="sha256:target-step-10",
        observed_tokenizer_digest="sha256:tokenizer-main",
        observed_engine_digest="sha256:vllm-0.24.0",
        observed_speculator_digest="sha256:dspark-qwen3-4b-block7-v1",
        effective_sampling=pinned.sampling,
        request_seed=1234,
        policy_step=10,
        payload={"request_id": "request-1"},
    )

    assert event.event_type == EventType.INFERENCE_COMPLETED
    assert event.bundle_id == pinned.bundle_id
    assert event.run_id == "run-1"
    assert event.inference is not None
    assert event.inference.request_seed == 1234
    assert event.inference.policy_step == 10
    assert event.inference.sampling == pinned.sampling
    assert event.payload == {"request_id": "request-1"}


def test_runtime_callback_rejects_observed_runtime_or_sampling_mismatch(
    bundle: InferenceBundle,
) -> None:
    pinned = _with_sampling(bundle, {"temperature": 0.8})
    callback = InferenceRuntimeCallback(pinned)
    with pytest.raises(ValueError, match="observed target digest"):
        callback.attest(
            observed_target_digest="sha256:wrong",
            observed_tokenizer_digest="sha256:tokenizer-main",
            observed_engine_digest="sha256:vllm-0.24.0",
            observed_speculator_digest="sha256:dspark-qwen3-4b-block7-v1",
            effective_sampling=pinned.sampling,
            request_seed=None,
            policy_step=10,
        )
    with pytest.raises(ValueError, match="effective sampling"):
        callback.attest(
            observed_target_digest="sha256:target-step-10",
            observed_tokenizer_digest="sha256:tokenizer-main",
            observed_engine_digest="sha256:vllm-0.24.0",
            observed_speculator_digest="sha256:dspark-qwen3-4b-block7-v1",
            effective_sampling={**pinned.sampling, "temperature": 1.0},
            request_seed=None,
            policy_step=10,
        )
    with pytest.raises(ValueError, match="speculator digest"):
        callback.attest(
            observed_target_digest="sha256:target-step-10",
            observed_tokenizer_digest="sha256:tokenizer-main",
            observed_engine_digest="sha256:vllm-0.24.0",
            observed_speculator_digest=None,
            effective_sampling=pinned.sampling,
            request_seed=None,
            policy_step=10,
        )

    with pytest.raises(ValueError, match="policy_step"):
        callback.attest(
            observed_target_digest="sha256:target-step-10",
            observed_tokenizer_digest="sha256:tokenizer-main",
            observed_engine_digest="sha256:vllm-0.24.0",
            observed_speculator_digest="sha256:dspark-qwen3-4b-block7-v1",
            effective_sampling=pinned.sampling,
            request_seed=None,
            policy_step=999,
        )


def test_vllm_engine_arguments_never_contain_request_sampling(
    bundle: InferenceBundle,
) -> None:
    pinned = _with_sampling(bundle, {"temperature": 0.7, "top_k": 20})
    arguments = VLLMAdapter.engine_arguments(pinned)
    assert not {"temperature", "top_k", "sampling"}.intersection(arguments)
