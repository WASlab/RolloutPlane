"""Prime-RL boundary that avoids importing or forking Prime-RL."""

from __future__ import annotations

from copy import deepcopy
from numbers import Real
from typing import Any

from rolloutplane.adapters.vllm import VLLMAdapter
from rolloutplane.models import InferenceBundle


class PrimeRLAdapter:
    """Project one immutable bundle into Prime-RL 0.7 configuration.

    vLLM launch configuration and request sampling are deliberately separate:
    model/runtime identity belongs in ``inference.vllm_extra`` while effective
    rollout sampling belongs in ``orchestrator.train.sampling``.  Prime-RL's
    training schema fixes ``top_p=1`` and ``logprobs=true``; settings without a
    first-class train field are sent through ``extra_body``.

    This adapter does not configure evaluation sampling.  A distinct bundle
    should be used when evaluation intentionally has different sampling.
    """

    _DIRECT_TRAIN_KEYS = frozenset({"temperature", "max_completion_tokens"})
    _FIXED_TRAIN_VALUES: dict[str, Any] = {"top_p": 1.0, "logprobs": True}
    _REQUEST_ONLY_KEYS = frozenset({"seed", "request_seed", "policy_step"})
    _NON_SAMPLING_KEYS = frozenset(
        {"input", "messages", "model", "prompt", "stream"}
    )

    @staticmethod
    def apply(
        config: dict[str, Any],
        bundle: InferenceBundle,
        *,
        rolloutplane_target: str | None = None,
        run_id: str | None = None,
        checkpoint_id: str | None = None,
        include_legacy_metadata: bool = False,
    ) -> dict[str, Any]:
        bundle = InferenceBundle.model_validate(bundle.model_dump())
        result = deepcopy(config)
        PrimeRLAdapter._apply_train_sampling(result, bundle)
        if "inference" in result:
            inference = result["inference"]
            if inference is None:
                raise ValueError("Prime-RL has no managed inference configuration to project")
            if not isinstance(inference, dict):
                raise ValueError("Prime-RL inference configuration must be a mapping")
        elif "vllm_extra" in result:
            inference = result
        else:
            inference = result.setdefault("inference", {})
        existing = inference.setdefault("vllm_extra", {})
        if not isinstance(existing, dict):
            raise ValueError("Prime-RL vllm_extra configuration must be a mapping")
        projected = VLLMAdapter.engine_arguments(bundle)
        for key, value in projected.items():
            if key in existing and existing[key] != value:
                raise ValueError(f"Prime-RL inference config conflicts with bundle: {key}")
            existing[key] = value
        if include_legacy_metadata:
            result.setdefault("rolloutplane", {}).update(
                PrimeRLAdapter.control_metadata(
                    bundle,
                    rolloutplane_target=rolloutplane_target,
                    run_id=run_id,
                    checkpoint_id=checkpoint_id,
                )
            )
        return result

    @classmethod
    def train_sampling_configuration(cls, bundle: InferenceBundle) -> dict[str, Any]:
        """Return the Prime-RL 0.7 train-sampling projection for ``bundle``.

        The return value is suitable for ``orchestrator.train.sampling``.  It
        is not a vLLM engine argument mapping.  Request-varying seeds must be
        supplied by the sampler and recorded in runtime attestation instead of
        being hidden in a bundle-wide sampling table.
        """

        bundle = InferenceBundle.model_validate(bundle.model_dump())
        VLLMAdapter.validate(bundle)
        sampling = deepcopy(bundle.sampling)
        if not sampling:
            return {}
        if not all(isinstance(key, str) for key in sampling):
            raise ValueError("bundle sampling keys must be strings")

        forbidden = (cls._REQUEST_ONLY_KEYS | cls._NON_SAMPLING_KEYS).intersection(sampling)
        if forbidden:
            names = ", ".join(sorted(forbidden))
            raise ValueError(f"bundle sampling contains request-only or non-sampling keys: {names}")

        projection: dict[str, Any] = {}
        if "temperature" in sampling:
            temperature = sampling.pop("temperature")
            if (
                isinstance(temperature, bool)
                or not isinstance(temperature, Real)
                or not 0 <= float(temperature) <= 2
            ):
                raise ValueError("Prime-RL train temperature must be a number between 0 and 2")
            projection["temperature"] = temperature

        max_completion_tokens = sampling.pop("max_completion_tokens", None)
        legacy_max_tokens = sampling.pop("max_tokens", None)
        if (
            max_completion_tokens is not None
            and legacy_max_tokens is not None
            and max_completion_tokens != legacy_max_tokens
        ):
            raise ValueError("max_tokens conflicts with max_completion_tokens")
        maximum = (
            max_completion_tokens
            if max_completion_tokens is not None
            else legacy_max_tokens
        )
        if maximum is not None:
            if isinstance(maximum, bool) or not isinstance(maximum, int) or maximum <= 0:
                raise ValueError("max_completion_tokens must be a positive integer")
            projection["max_completion_tokens"] = maximum

        for key, required in cls._FIXED_TRAIN_VALUES.items():
            if key in sampling:
                configured = sampling.pop(key)
                matches = (
                    not isinstance(configured, bool)
                    and isinstance(configured, Real)
                    and float(configured) == required
                    if key == "top_p"
                    else configured is required
                )
                if not matches:
                    raise ValueError(
                        f"Prime-RL 0.7 train sampling fixes {key}={required!r}; "
                        f"bundle requested {configured!r}"
                    )

        supplied_extra = sampling.pop("extra_body", {})
        if not isinstance(supplied_extra, dict):
            raise ValueError("bundle sampling extra_body must be a mapping")
        if not all(isinstance(key, str) for key in supplied_extra):
            raise ValueError("bundle sampling extra_body keys must be strings")
        extra_body = deepcopy(supplied_extra)
        ambiguous = (
            cls._DIRECT_TRAIN_KEYS
            | cls._FIXED_TRAIN_VALUES.keys()
            | cls._REQUEST_ONLY_KEYS
            | {"max_tokens"}
        ).intersection(extra_body)
        if ambiguous:
            names = ", ".join(sorted(ambiguous))
            raise ValueError(f"sampling keys must not be hidden in extra_body: {names}")
        for key, value in sampling.items():
            if key in extra_body and extra_body[key] != value:
                raise ValueError(f"bundle sampling conflicts with extra_body: {key}")
            extra_body[key] = value
        if extra_body:
            projection["extra_body"] = extra_body
        return projection

    @classmethod
    def _apply_train_sampling(
        cls, result: dict[str, Any], bundle: InferenceBundle
    ) -> None:
        projection = cls.train_sampling_configuration(bundle)
        if not bundle.sampling:
            return
        orchestrator = result.get("orchestrator")
        if not isinstance(orchestrator, dict):
            raise ValueError(
                "bundle has sampling settings but Prime-RL configuration has no "
                "orchestrator mapping; request sampling cannot be projected safely"
            )
        train = orchestrator.setdefault("train", {})
        if not isinstance(train, dict):
            raise ValueError("Prime-RL orchestrator.train configuration must be a mapping")
        train_sampling = train.setdefault("sampling", {})
        if not isinstance(train_sampling, dict):
            raise ValueError(
                "Prime-RL orchestrator.train.sampling configuration must be a mapping"
            )
        cls._merge_sampling(
            train_sampling,
            projection,
            location="orchestrator.train.sampling",
        )
        cls._validate_fixed_overrides(
            train_sampling,
            bundle,
            location="orchestrator.train.sampling",
        )

        environments = train.get("env", [])
        if not isinstance(environments, list):
            raise ValueError("Prime-RL orchestrator.train.env configuration must be a list")
        for index, environment in enumerate(environments):
            if not isinstance(environment, dict):
                raise ValueError(f"Prime-RL train env {index} must be a mapping")
            if "sampling" not in environment:
                continue
            environment_sampling = environment["sampling"]
            if not isinstance(environment_sampling, dict):
                raise ValueError(f"Prime-RL train env {index} sampling must be a mapping")
            cls._merge_sampling(
                environment_sampling,
                projection,
                location=f"orchestrator.train.env[{index}].sampling",
            )
            cls._validate_fixed_overrides(
                environment_sampling,
                bundle,
                location=f"orchestrator.train.env[{index}].sampling",
            )

    @classmethod
    def _validate_fixed_overrides(
        cls,
        sampling: dict[str, Any],
        bundle: InferenceBundle,
        *,
        location: str,
    ) -> None:
        extra_body = sampling.get("extra_body", {})
        if not isinstance(extra_body, dict):
            raise ValueError(f"Prime-RL sampling extra_body at {location} must be a mapping")
        hidden_direct = (cls._DIRECT_TRAIN_KEYS | {"max_tokens"}).intersection(extra_body)
        if hidden_direct:
            names = ", ".join(sorted(hidden_direct))
            raise ValueError(
                f"Prime-RL sampling keys must not be hidden at {location}.extra_body: {names}"
            )
        for key in cls._FIXED_TRAIN_VALUES:
            if key not in bundle.sampling:
                continue
            if key in sampling:
                raise ValueError(
                    f"Prime-RL 0.7 does not expose {key} as a train-sampling field at {location}"
                )
            if key in extra_body:
                raise ValueError(
                    f"Prime-RL fixed sampling key must not be duplicated at "
                    f"{location}.extra_body: {key}"
                )

    @staticmethod
    def _merge_sampling(
        destination: dict[str, Any],
        projection: dict[str, Any],
        *,
        location: str,
    ) -> None:
        for key, value in projection.items():
            if key != "extra_body":
                legacy_key = "max_tokens" if key == "max_completion_tokens" else None
                if legacy_key and legacy_key in destination:
                    if key in destination and destination[key] != destination[legacy_key]:
                        raise ValueError(f"Prime-RL sampling aliases conflict at {location}")
                    if destination[legacy_key] != value:
                        raise ValueError(f"Prime-RL sampling conflicts at {location}: {key}")
                    destination.pop(legacy_key)
                if key in destination and destination[key] != value:
                    raise ValueError(f"Prime-RL sampling conflicts at {location}: {key}")
                destination[key] = deepcopy(value)
                continue

            existing_extra = destination.setdefault("extra_body", {})
            if not isinstance(existing_extra, dict):
                raise ValueError(f"Prime-RL sampling extra_body at {location} must be a mapping")
            for extra_key, extra_value in value.items():
                if extra_key in existing_extra and existing_extra[extra_key] != extra_value:
                    raise ValueError(
                        f"Prime-RL sampling conflicts at {location}.extra_body: {extra_key}"
                    )
                existing_extra[extra_key] = deepcopy(extra_value)

    @staticmethod
    def control_metadata(
        bundle: InferenceBundle,
        *,
        rolloutplane_target: str | None = None,
        run_id: str | None = None,
        checkpoint_id: str | None = None,
    ) -> dict[str, Any]:
        """Return callback metadata without adding unknown keys to Prime-RL's config."""
        bundle = InferenceBundle.model_validate(bundle.model_dump())
        VLLMAdapter.validate(bundle)
        return {
            "bundle_id": bundle.bundle_id,
            "target": rolloutplane_target,
            "run_id": run_id,
            "checkpoint_id": checkpoint_id,
        }
