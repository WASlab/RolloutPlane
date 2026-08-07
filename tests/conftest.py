from __future__ import annotations

import pytest

from rolloutplane.models import InferenceBundle, RuntimeComponent


@pytest.fixture
def bundle() -> InferenceBundle:
    return InferenceBundle(
        target=RuntimeComponent(name="Qwen/Qwen3-4B", version="step-10"),
        tokenizer=RuntimeComponent(name="Qwen/Qwen3-4B", version="main"),
        engine=RuntimeComponent(name="vllm", version="0.26.0"),
        speculator=RuntimeComponent(
            name="deepseek-ai/dspark_qwen3_4b_block7",
            version="1",
            metadata={
                "method": "dspark",
                "num_speculative_tokens": 7,
                "rejection_sample_method": "strict",
            },
        ),
        environment_contract="factorio/v1",
        reward_contract="factorio/progress-v1",
    )

