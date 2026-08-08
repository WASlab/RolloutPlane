from __future__ import annotations

import pytest

from rolloutplane.models import InferenceBundle, RuntimeComponent


@pytest.fixture
def bundle() -> InferenceBundle:
    return InferenceBundle(
        target=RuntimeComponent(
            name="Qwen/Qwen3-4B", version="step-10", digest="sha256:target-step-10"
        ),
        tokenizer=RuntimeComponent(
            name="Qwen/Qwen3-4B", version="main", digest="sha256:tokenizer-main"
        ),
        engine=RuntimeComponent(
            name="vllm", version="0.24.0", digest="sha256:vllm-0.24.0"
        ),
        policy_step=10,
        sampling={
            "temperature": 1.0,
            "top_p": 1.0,
            "logprobs": True,
            "max_completion_tokens": 1_024,
        },
        speculator=RuntimeComponent(
            name="deepseek-ai/dspark_qwen3_4b_block7",
            version="1",
            digest="sha256:dspark-qwen3-4b-block7-v1",
            metadata={
                "method": "dspark",
                "num_speculative_tokens": 7,
                "rejection_sample_method": "standard",
            },
        ),
        environment_contract="factorio/v1",
        reward_contract="factorio/progress-v1",
    )
