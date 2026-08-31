from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch

from qfsd.data import build_dataloaders
from qfsd.models import QFSDModel
from qfsd.models.factorization import MODALITIES
from qfsd.models.lfhe import EXPERT_NAMES
from qfsd.training.checkpoint import load_checkpoint
from qfsd.types import MultimodalBatch
from qfsd.utils.serialization import write_json


@dataclass(frozen=True)
class FrozenFeatureCache:
    arrays: dict[str, np.ndarray]
    split: str
    source: Path

    @property
    def labels(self) -> np.ndarray:
        return np.asarray(self.arrays["target"], dtype=np.float32).reshape(-1, 1)

    @property
    def base_prediction(self) -> np.ndarray:
        return np.asarray(self.arrays["base_prediction"], dtype=np.float32).reshape(-1, 1)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _as_numpy(value: torch.Tensor | None, rows: int, width: int = 1) -> np.ndarray:
    if value is None:
        return np.zeros((rows, width), dtype=np.float32)
    array = value.detach().float().cpu().numpy()
    if array.ndim == 1:
        array = array[:, None]
    return np.asarray(array, dtype=np.float32)


def _group_summary(output: Any, prefix: str) -> torch.Tensor:
    if prefix == "global":
        names = [f"C_{m}" for m in MODALITIES]
    elif prefix == "pair":
        names = ["S_LA", "S_LV", "S_AV"]
    elif prefix == "private":
        names = [f"P_{m}" for m in MODALITIES]
    elif prefix == "nuisance":
        names = [f"N_{m}" for m in MODALITIES]
    else:
        raise ValueError(prefix)
    return torch.stack([output.pooled_factors[name] for name in names], dim=1).mean(dim=1)


def _collect_split(
    model: QFSDModel,
    loader: Any,
    device: torch.device,
) -> dict[str, np.ndarray]:
    model.eval()
    values: dict[str, list[np.ndarray]] = defaultdict(list)
    ids: list[object] = []
    raw_text: list[str] = []

    with torch.no_grad():
        for batch in loader:
            if not isinstance(batch, MultimodalBatch):
                raise TypeError(f"Expected MultimodalBatch, got {type(batch)!r}")
            batch = batch.to(device)
            output = model(batch, calibration_active=True)
            rows = int(batch.labels.shape[0])

            values["target"].append(_as_numpy(batch.labels, rows))
            values["base_prediction"].append(_as_numpy(output.prediction, rows))
            values["regression_prediction"].append(
                _as_numpy(output.regression_prediction, rows)
            )
            values["ordinal_prediction"].append(
                _as_numpy(output.ordinal_prediction, rows)
            )
            values["binary_logit"].append(_as_numpy(output.binary_logit, rows))
            values["language_base_prediction"].append(
                _as_numpy(output.language_base_prediction, rows)
            )
            values["final_representation"].append(
                _as_numpy(output.final_representation, rows, output.final_representation.shape[1])
            )
            values["factor_weights"].append(
                _as_numpy(output.factor_weights, rows, output.factor_weights.shape[1])
            )
            values["mbsa_weights"].append(
                _as_numpy(output.mbsa_weights, rows, output.mbsa_weights.shape[1])
            )
            trust = torch.cat([output.trust[m] for m in MODALITIES], dim=1)
            values["modality_trust"].append(_as_numpy(trust, rows, trust.shape[1]))

            for name in EXPERT_NAMES:
                prediction = output.expert_predictions.get(name)
                feature = output.expert_features.get(name)
                values[f"expert_prediction_{name}"].append(
                    _as_numpy(prediction, rows)
                )
                if feature is None:
                    feature = torch.zeros(
                        rows,
                        output.final_representation.shape[1],
                        device=device,
                        dtype=output.final_representation.dtype,
                    )
                values[f"expert_feature_{name}"].append(
                    _as_numpy(feature, rows, feature.shape[1])
                )

            if output.expert_weights is None:
                values["expert_weights"].append(
                    np.full((rows, len(EXPERT_NAMES)), 1.0 / len(EXPERT_NAMES), dtype=np.float32)
                )
            else:
                values["expert_weights"].append(
                    _as_numpy(output.expert_weights, rows, len(EXPERT_NAMES))
                )

            for gate_name in ("A_to_L", "V_to_L", "expert_blend"):
                values[f"attractor_gate_{gate_name}"].append(
                    _as_numpy(output.attractor_gates.get(gate_name), rows)
                )

            for group in ("global", "pair", "private", "nuisance"):
                summary = _group_summary(output, group)
                values[f"group_feature_{group}"].append(
                    _as_numpy(summary, rows, summary.shape[1])
                )

            ids.extend(batch.ids)
            raw_text.extend(batch.raw_text)

    arrays = {key: np.concatenate(parts, axis=0) for key, parts in values.items()}
    arrays["ids"] = np.asarray(ids, dtype=object)
    arrays["raw_text"] = np.asarray(raw_text, dtype=object)
    return arrays


def export_backbone_cache(
    checkpoint_path: str | Path,
    data_path: str | Path,
    output_dir: str | Path,
    device: torch.device,
    splits: Iterable[str] = ("train", "valid", "test"),
    num_workers: int | None = 0,
) -> dict[str, Any]:
    checkpoint_path = Path(checkpoint_path).resolve()
    data_path = Path(data_path).resolve()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint = load_checkpoint(checkpoint_path, map_location=device)
    config = checkpoint["config"]
    config["data"]["path"] = str(data_path)
    if num_workers is not None:
        config["training"]["num_workers"] = int(num_workers)
    config["training"]["evaluate_test"] = True

    loaders, metadata = build_dataloaders(config)
    feature_dims = checkpoint.get("feature_dims", metadata["feature_dims"])
    model = QFSDModel(config, feature_dims).to(device)
    missing, unexpected = model.load_state_dict(checkpoint["model"], strict=False)
    if missing or unexpected:
        raise RuntimeError(
            "Backbone checkpoint is not structurally compatible with this code. "
            f"missing={missing[:20]} unexpected={unexpected[:20]}"
        )

    split_records: dict[str, Any] = {}
    for split in splits:
        if split not in loaders:
            raise KeyError(f"Unknown split {split!r}; available={sorted(loaders)}")
        arrays = _collect_split(model, loaders[split], device)
        path = output_dir / f"{split}.npz"
        np.savez_compressed(path, **arrays)
        split_records[split] = {
            "path": str(path),
            "samples": int(arrays["target"].shape[0]),
            "target_mean": float(arrays["target"].mean()),
            "target_std": float(arrays["target"].std()),
        }

    manifest = {
        "format": "qfsd_frozen_backbone_cache_v09",
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": _sha256(checkpoint_path),
        "checkpoint_epoch": int(checkpoint.get("epoch", -1)),
        "checkpoint_prediction_mode": str(config["model"].get("prediction_mode", "")),
        "data_path": str(data_path),
        "data_sha256": _sha256(data_path),
        "feature_dims": feature_dims,
        "expert_names": list(EXPERT_NAMES),
        "splits": split_records,
    }
    write_json(manifest, output_dir / "cache_manifest.json")
    return manifest


def load_cache_split(cache_dir: str | Path, split: str) -> FrozenFeatureCache:
    path = Path(cache_dir).resolve() / f"{split}.npz"
    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=True) as handle:
        arrays = {key: handle[key] for key in handle.files}
    return FrozenFeatureCache(arrays=arrays, split=split, source=path)


def _column(arrays: dict[str, np.ndarray], key: str) -> np.ndarray:
    if key not in arrays:
        raise KeyError(f"Frozen feature cache is missing {key!r}")
    value = np.asarray(arrays[key], dtype=np.float32)
    if value.ndim == 1:
        value = value[:, None]
    return value


def build_feature_matrix(
    cache: FrozenFeatureCache,
    feature_groups: Iterable[str],
    selected_experts: Iterable[str] = ("language", "pair", "private", "fused"),
) -> tuple[np.ndarray, list[str]]:
    arrays = cache.arrays
    selected_experts = tuple(selected_experts)
    groups = tuple(feature_groups)
    pieces: list[np.ndarray] = []
    names: list[str] = []

    def append(key: str, prefix: str | None = None) -> None:
        value = _column(arrays, key)
        pieces.append(value)
        base = prefix or key
        if value.shape[1] == 1:
            names.append(base)
        else:
            names.extend([f"{base}[{index}]" for index in range(value.shape[1])])

    if "decision_scalars" in groups:
        for key in (
            "base_prediction",
            "regression_prediction",
            "ordinal_prediction",
            "binary_logit",
            "language_base_prediction",
        ):
            append(key)
        expert_prediction_matrix = np.concatenate(
            [_column(arrays, f"expert_prediction_{name}") for name in EXPERT_NAMES],
            axis=1,
        )
        pieces.append(expert_prediction_matrix)
        names.extend([f"expert_prediction_{name}" for name in EXPERT_NAMES])
        append("expert_weights")
        append("attractor_gate_A_to_L")
        append("attractor_gate_V_to_L")
        append("attractor_gate_expert_blend")

        mean = expert_prediction_matrix.mean(axis=1, keepdims=True)
        std = expert_prediction_matrix.std(axis=1, keepdims=True)
        minimum = expert_prediction_matrix.min(axis=1, keepdims=True)
        maximum = expert_prediction_matrix.max(axis=1, keepdims=True)
        spread = maximum - minimum
        summary = np.concatenate([mean, std, minimum, maximum, spread], axis=1)
        pieces.append(summary.astype(np.float32))
        names.extend(
            [
                "expert_prediction_mean",
                "expert_prediction_std",
                "expert_prediction_min",
                "expert_prediction_max",
                "expert_prediction_range",
            ]
        )
        language = _column(arrays, "expert_prediction_language")
        base = _column(arrays, "base_prediction")
        for name in selected_experts:
            prediction = _column(arrays, f"expert_prediction_{name}")
            pieces.extend([prediction - language, prediction - base])
            names.extend([f"{name}_minus_language", f"{name}_minus_base"])

    if "final_representation" in groups:
        append("final_representation")

    if "selected_expert_features" in groups:
        for name in selected_experts:
            append(f"expert_feature_{name}")

    if "all_expert_features" in groups:
        for name in EXPERT_NAMES:
            append(f"expert_feature_{name}")

    if "factor_group_features" in groups:
        for group in ("global", "pair", "private", "nuisance"):
            append(f"group_feature_{group}")

    if not pieces:
        raise ValueError("At least one frozen-decision feature group must be enabled")
    matrix = np.concatenate(pieces, axis=1).astype(np.float32, copy=False)
    matrix = np.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0)
    return matrix, names


def save_schema(path: str | Path, names: list[str], config: dict[str, Any]) -> None:
    Path(path).write_text(
        json.dumps({"features": names, "config": config}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
