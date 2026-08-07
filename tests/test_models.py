from __future__ import annotations

import pytest

from rolloutplane.models import InferenceBundle, VerificationBlock


def test_bundle_is_content_addressed(bundle: InferenceBundle) -> None:
    body = bundle.model_dump(mode="json")
    body.update({"bundle_id": None, "created_at_ns": 1})
    clone = InferenceBundle.model_validate(body)
    assert bundle.bundle_id == clone.bundle_id
    assert bundle.bundle_id and bundle.bundle_id.startswith("bundle_")


def test_verification_block_alignment() -> None:
    with pytest.raises(ValueError):
        VerificationBlock(
            start_token_index=0,
            proposed_token_ids=(1, 2),
            accepted=(True,),
        )
