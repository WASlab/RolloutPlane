from __future__ import annotations

import math

import pytest
from pydantic import BaseModel, ValidationError

from rolloutplane.adapters import VLLMAdapter
from rolloutplane.models import (
    ArtifactRef,
    Checkpoint,
    EventType,
    InferenceBundle,
    MetricPoint,
    RolloutEvent,
    RunStatus,
    TrainingRun,
)
from rolloutplane.registry import SQLiteStore


@pytest.mark.parametrize(
    "model,values",
    (
        (
            TrainingRun,
            {
                "name": "future",
                "algorithm": "eval",
                "model": "test",
                "environment": "test",
            },
        ),
        (
            RolloutEvent,
            {"event_type": EventType.CUSTOM},
        ),
    ),
)
def test_domain_contracts_reject_unknown_schema_versions(
    model: type[BaseModel], values: dict[str, object]
) -> None:
    with pytest.raises(ValidationError):
        model.model_validate({**values, "schema_version": "rolloutplane/v99"})


def test_mutated_bundle_mapping_cannot_reuse_a_stale_content_id(
    bundle: InferenceBundle,
) -> None:
    bundle.sampling["temperature"] = 0.7
    with SQLiteStore() as store, pytest.raises(ValueError, match="bundle_id"):
        store.register_bundle(bundle)
    with pytest.raises(ValueError, match="bundle_id"):
        VLLMAdapter.validate(bundle)


def test_mutated_checkpoint_mapping_cannot_reuse_a_stale_content_id() -> None:
    with SQLiteStore() as store:
        run = store.register_run(
            TrainingRun(
                name="checkpoint-content",
                algorithm="sft",
                model="Qwen3-4B",
                environment="factorio/api-v1",
            )
        )
        store.update_run_status(run.run_id, RunStatus.RUNNING)
        checkpoint = Checkpoint(
            run_id=run.run_id,
            step=1,
            artifact=ArtifactRef(uri="memory://checkpoint", digest="sha256:checkpoint"),
            metrics={"loss": 1.0},
        )
        checkpoint.metrics["loss"] = 0.5
        with pytest.raises(ValueError, match="checkpoint_id"):
            store.register_checkpoint(checkpoint)


def test_nonfinite_metrics_are_rejected_at_the_contract_boundary() -> None:
    for value in (math.nan, math.inf, -math.inf):
        with pytest.raises(ValidationError):
            MetricPoint(name="invalid", value=value)
