from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Iterable

import yaml


class FrozenDecisionConfigError(ValueError):
    pass


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _parse(value: str) -> Any:
    try:
        return yaml.safe_load(value)
    except yaml.YAMLError:
        return value


def apply_overrides(config: dict[str, Any], overrides: Iterable[str]) -> dict[str, Any]:
    result = copy.deepcopy(config)
    for item in overrides:
        if "=" not in item:
            raise FrozenDecisionConfigError(f"Override must be key=value, got {item!r}")
        key, raw = item.split("=", 1)
        path = [part for part in key.split(".") if part]
        if not path:
            raise FrozenDecisionConfigError(f"Empty override key in {item!r}")
        node = result
        for part in path[:-1]:
            child = node.get(part)
            if not isinstance(child, dict):
                child = {}
                node[part] = child
            node = child
        node[path[-1]] = _parse(raw)
    return result


def load_frozen_decision_config(
    path: str | Path,
    overrides: Iterable[str] = (),
) -> dict[str, Any]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    inherits = config.pop("inherits", None)
    if inherits:
        parent = load_frozen_decision_config((path.parent / inherits).resolve())
        config = _deep_merge(parent, config)
    config = apply_overrides(config, overrides)
    validate_frozen_decision_config(config)
    return config


def validate_frozen_decision_config(config: dict[str, Any]) -> None:
    for section in ("experiment", "cache", "model", "loss", "training"):
        if section not in config:
            raise FrozenDecisionConfigError(f"Missing top-level section {section!r}")

    groups = config["cache"].get("feature_groups", [])
    allowed_groups = {
        "decision_scalars",
        "final_representation",
        "selected_expert_features",
        "all_expert_features",
        "factor_group_features",
    }
    if not groups or not isinstance(groups, list):
        raise FrozenDecisionConfigError("cache.feature_groups must be a non-empty list")
    unknown_groups = set(groups) - allowed_groups
    if unknown_groups:
        raise FrozenDecisionConfigError(
            f"Unknown cache.feature_groups: {sorted(unknown_groups)}"
        )

    allowed_experts = {
        "language",
        "audio_to_language",
        "vision_to_language",
        "global",
        "pair",
        "private",
        "fused",
    }
    selected = config["cache"].get(
        "selected_experts", ["language", "pair", "private", "fused"]
    )
    if not isinstance(selected, list) or not selected:
        raise FrozenDecisionConfigError("cache.selected_experts must be non-empty")
    unknown_experts = set(selected) - allowed_experts
    if unknown_experts:
        raise FrozenDecisionConfigError(
            f"Unknown cache.selected_experts: {sorted(unknown_experts)}"
        )

    anchor_mode = str(config["model"].get("anchor_mode", "base"))
    if anchor_mode not in {"base", "fixed_stack"}:
        raise FrozenDecisionConfigError(
            "model.anchor_mode must be 'base' or 'fixed_stack'"
        )

    protocol = str(config["training"].get("protocol_mode", "test_oracle"))
    if protocol not in {"clean", "legacy_monitor", "test_oracle"}:
        raise FrozenDecisionConfigError(
            "training.protocol_mode must be clean, legacy_monitor, or test_oracle"
        )
    source = str(
        config["training"].get(
            "selection_source", "test" if protocol == "test_oracle" else "validation"
        )
    )
    if source not in {"validation", "test"}:
        raise FrozenDecisionConfigError(
            "training.selection_source must be validation or test"
        )
    metric = str(config["training"].get("selection_metric", "target_deficit"))
    if metric not in {"mae", "composite", "target_deficit"}:
        raise FrozenDecisionConfigError(
            "training.selection_metric must be mae, composite, or target_deficit"
        )


def save_frozen_decision_config(config: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False, allow_unicode=True)
