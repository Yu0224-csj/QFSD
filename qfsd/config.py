from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Iterable

import yaml


class ConfigError(ValueError):
    """Raised when a QFSD configuration is invalid."""


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _parse_scalar(value: str) -> Any:
    try:
        return yaml.safe_load(value)
    except yaml.YAMLError:
        return value


def apply_overrides(config: dict[str, Any], overrides: Iterable[str]) -> dict[str, Any]:
    out = copy.deepcopy(config)
    for item in overrides:
        if "=" not in item:
            raise ConfigError(f"Override must be key=value, got: {item}")
        key, raw = item.split("=", 1)
        path = [p for p in key.split(".") if p]
        if not path:
            raise ConfigError(f"Empty override key in: {item}")
        node = out
        for part in path[:-1]:
            if part not in node or not isinstance(node[part], dict):
                node[part] = {}
            node = node[part]
        node[path[-1]] = _parse_scalar(raw)
    return out


def load_config(path: str | Path, overrides: Iterable[str] = ()) -> dict[str, Any]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}

    inherits = config.pop("inherits", None)
    if inherits:
        parent_path = (path.parent / inherits).resolve()
        parent = load_config(parent_path)
        config = _deep_merge(parent, config)

    config = apply_overrides(config, overrides)
    validate_config(config)
    return config


def validate_config(config: dict[str, Any]) -> None:
    for section in ("experiment", "data", "model", "loss", "training"):
        if section not in config:
            raise ConfigError(f"Missing top-level section: {section}")

    hidden = int(config["model"].get("hidden_dim", 0))
    heads = int(config["model"].get("num_heads", 0))
    if hidden <= 0 or heads <= 0 or hidden % heads != 0:
        raise ConfigError("model.hidden_dim must be positive and divisible by model.num_heads")

    modalities = tuple(config["model"].get("modalities", ["L", "A", "V"]))
    if set(modalities) != {"L", "A", "V"}:
        raise ConfigError("This reconstruction currently expects modalities L, A, and V")

    pair_agg = config["model"].get("pair_trust_aggregation", "geometric")
    if pair_agg not in {"geometric", "minimum", "product", "harmonic", "learned"}:
        raise ConfigError(f"Unsupported pair_trust_aggregation: {pair_agg}")

    sharing = config["model"].get("sai_parameter_sharing", "none")
    if sharing not in {"none", "type", "all"}:
        raise ConfigError(f"Unsupported sai_parameter_sharing: {sharing}")

    prediction_mode = config["model"].get("prediction_mode", "plain")
    if prediction_mode not in {
        "plain",
        "language_residual",
        "hierarchical_experts",
        "complementary_residual_experts",
    }:
        raise ConfigError(f"Unsupported prediction_mode: {prediction_mode}")

    if prediction_mode == "hierarchical_experts":
        lfhe_heads = int(config["model"].get("lfhe_num_heads", heads))
        if lfhe_heads <= 0 or hidden % lfhe_heads != 0:
            raise ConfigError(
                "model.lfhe_num_heads must be positive and divide model.hidden_dim"
            )
        prior = config["model"].get(
            "hierarchical_router_prior",
            [0.24, 0.11, 0.11, 0.12, 0.10, 0.10, 0.22],
        )
        if not isinstance(prior, list) or len(prior) != 7 or any(float(v) <= 0 for v in prior):
            raise ConfigError(
                "model.hierarchical_router_prior must contain seven positive values"
            )


    if prediction_mode == "complementary_residual_experts":
        cre_heads = int(config["model"].get("cre_num_heads", heads))
        if cre_heads <= 0 or hidden % cre_heads != 0:
            raise ConfigError(
                "model.cre_num_heads must be positive and divide model.hidden_dim"
            )
        enabled = config["model"].get(
            "cre_enabled_experts",
            [
                "language",
                "audio_to_language",
                "vision_to_language",
                "global",
                "pair",
                "private",
                "fused",
            ],
        )
        allowed = {
            "language",
            "audio_to_language",
            "vision_to_language",
            "global",
            "pair",
            "private",
            "fused",
        }
        if not isinstance(enabled, list) or "language" not in enabled:
            raise ConfigError(
                "model.cre_enabled_experts must be a list containing language"
            )
        unknown = set(enabled) - allowed
        if unknown:
            raise ConfigError(f"Unknown CRE experts: {sorted(unknown)}")
        top_k = int(config["model"].get("cre_top_k", 2))
        if top_k < 0:
            raise ConfigError("model.cre_top_k must be non-negative")

    trust_mode = config["model"].get("ngrf_trust_mode", "relative_softmax")
    if trust_mode not in {"relative_softmax", "independent_sigmoid"}:
        raise ConfigError(f"Unsupported ngrf_trust_mode: {trust_mode}")

    selection = config["training"].get("selection_metric", "mae")
    if selection not in {"mae", "composite", "target_deficit"}:
        raise ConfigError(f"Unsupported training.selection_metric: {selection}")

    protocol_mode = str(config["training"].get("protocol_mode", "clean")).lower()
    if protocol_mode not in {"clean", "legacy_monitor", "test_oracle"}:
        raise ConfigError(f"Unsupported training.protocol_mode: {protocol_mode}")

    selection_source = str(
        config["training"].get(
            "selection_source", "test" if protocol_mode == "test_oracle" else "validation"
        )
    ).lower()
    if selection_source not in {"validation", "test"}:
        raise ConfigError(f"Unsupported training.selection_source: {selection_source}")

    scheduler_source = str(
        config["training"].get("scheduler_source", selection_source)
    ).lower()
    if scheduler_source not in {"validation", "test"}:
        raise ConfigError(f"Unsupported training.scheduler_source: {scheduler_source}")


def save_config(config: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False, allow_unicode=True)
