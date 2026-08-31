from __future__ import annotations

import csv
import json
import math
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Dataset

from qfsd.evaluation.metrics import regression_metrics
from qfsd.training.exposed_protocol import (
    get_protocol,
    selection_score,
    write_protocol_notice,
)
from qfsd.utils.serialization import write_json

from .cache import (
    EXPERT_NAMES,
    FrozenFeatureCache,
    build_feature_matrix,
    load_cache_split,
    save_schema,
)
from .config import save_frozen_decision_config
from .model import FrozenBackboneDualDecisionHead, FrozenDecisionOutput


PREDICTOR_NAMES = ("final_v07",) + tuple(EXPERT_NAMES)


class _FrozenTensorDataset(Dataset):
    def __init__(
        self,
        features: np.ndarray,
        base: np.ndarray,
        predictors: np.ndarray,
        target: np.ndarray,
    ) -> None:
        self.features = torch.from_numpy(np.asarray(features, dtype=np.float32))
        self.base = torch.from_numpy(np.asarray(base, dtype=np.float32).reshape(-1, 1))
        self.predictors = torch.from_numpy(np.asarray(predictors, dtype=np.float32))
        self.target = torch.from_numpy(np.asarray(target, dtype=np.float32).reshape(-1, 1))
        lengths = {
            len(self.features),
            len(self.base),
            len(self.predictors),
            len(self.target),
        }
        if len(lengths) != 1:
            raise ValueError(f"Frozen feature lengths do not match: {sorted(lengths)}")

    def __len__(self) -> int:
        return int(self.target.shape[0])

    def __getitem__(self, index: int) -> tuple[torch.Tensor, ...]:
        return (
            self.features[index],
            self.base[index],
            self.predictors[index],
            self.target[index],
        )


def _predictor_matrix(cache: FrozenFeatureCache) -> np.ndarray:
    arrays = cache.arrays
    pieces = [np.asarray(arrays["base_prediction"], dtype=np.float32).reshape(-1, 1)]
    for name in EXPERT_NAMES:
        key = f"expert_prediction_{name}"
        if key not in arrays:
            raise KeyError(f"Frozen cache is missing {key}")
        pieces.append(np.asarray(arrays[key], dtype=np.float32).reshape(-1, 1))
    return np.concatenate(pieces, axis=1).astype(np.float32, copy=False)


def _prepare_split(
    cache_dir: Path,
    split: str,
    config: dict[str, Any],
) -> dict[str, Any]:
    cache = load_cache_split(cache_dir, split)
    cache_cfg = config["cache"]
    features, names = build_feature_matrix(
        cache,
        feature_groups=cache_cfg["feature_groups"],
        selected_experts=cache_cfg.get(
            "selected_experts", ["language", "pair", "private", "fused"]
        ),
    )
    return {
        "cache": cache,
        "features": features,
        "feature_names": names,
        "base": cache.base_prediction,
        "predictors": _predictor_matrix(cache),
        "target": cache.labels,
        "ids": np.asarray(cache.arrays.get("ids", np.arange(len(features))), dtype=object),
        "raw_text": np.asarray(
            cache.arrays.get("raw_text", [""] * len(features)), dtype=object
        ),
    }


def _fit_scaler(matrices: list[np.ndarray], enabled: bool) -> tuple[np.ndarray, np.ndarray]:
    width = int(matrices[0].shape[1])
    if not enabled:
        return np.zeros(width, dtype=np.float32), np.ones(width, dtype=np.float32)
    matrix = np.concatenate(matrices, axis=0).astype(np.float64)
    mean = matrix.mean(axis=0)
    std = matrix.std(axis=0)
    std = np.where(std < 1.0e-6, 1.0, std)
    return mean.astype(np.float32), std.astype(np.float32)


def _scale(matrix: np.ndarray, mean: np.ndarray, std: np.ndarray, clip: float) -> np.ndarray:
    result = (matrix - mean[None, :]) / std[None, :]
    if clip > 0.0:
        result = np.clip(result, -clip, clip)
    return np.asarray(result, dtype=np.float32)


def _regression_loss(name: str, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    if name == "l1":
        return F.l1_loss(prediction, target)
    if name == "mse":
        return F.mse_loss(prediction, target)
    if name == "huber":
        return F.smooth_l1_loss(prediction, target)
    raise ValueError(f"Unsupported loss.task_loss={name!r}")


def _ordinal_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    classes = torch.round(labels.squeeze(1)).long().add(3).clamp(0, 6)
    thresholds = torch.arange(6, device=labels.device).unsqueeze(0)
    targets = (classes.unsqueeze(1) > thresholds).to(logits.dtype)
    return F.binary_cross_entropy_with_logits(logits, targets)


def _binary_loss(
    logit: torch.Tensor,
    labels: torch.Tensor,
    positive_weight: float = 1.0,
) -> torch.Tensor:
    keep = labels.squeeze(1) != 0
    if not bool(keep.any()):
        return logit.sum() * 0.0
    target = (labels[keep] > 0).to(logit.dtype)
    pos_weight = torch.as_tensor(
        max(float(positive_weight), 1.0e-6),
        device=logit.device,
        dtype=logit.dtype,
    )
    return F.binary_cross_entropy_with_logits(
        logit[keep], target, pos_weight=pos_weight
    )


def _rounded_interval_loss(
    prediction: torch.Tensor,
    labels: torch.Tensor,
    margin: float,
) -> torch.Tensor:
    """Penalize predictions outside the target's Acc-7 rounding interval.

    CMU-MOSI Acc-7 is computed after rounding a continuous prediction to the
    nearest integer in [-3, 3]. This loss is zero whenever the prediction lies
    inside the interval that maps to the target's rounded class. It therefore
    sharpens fine-grained boundaries without replacing the continuous output.
    """

    target_class = torch.round(labels).clamp(-3.0, 3.0)
    safe_margin = max(0.0, min(float(margin), 0.49))
    lower = torch.where(
        target_class <= -3.0,
        torch.full_like(target_class, -3.0),
        target_class - 0.5 + safe_margin,
    )
    upper = torch.where(
        target_class >= 3.0,
        torch.full_like(target_class, 3.0),
        target_class + 0.5 - safe_margin,
    )
    return (torch.relu(lower - prediction) + torch.relu(prediction - upper)).mean()


def _sign_margin_loss(
    prediction: torch.Tensor,
    labels: torch.Tensor,
    margin: float,
    positive_weight: float = 1.0,
) -> torch.Tensor:
    """Require a signed margin on the final continuous prediction.

    Neutral labels are ignored, matching the standard positive/negative MOSI
    metric. A fixed train-split class weight prevents the positive-heavy
    development data from overwhelming the negative decision boundary.
    """

    label = labels.squeeze(1)
    pred = prediction.squeeze(1)
    keep = label != 0
    if not bool(keep.any()):
        return prediction.sum() * 0.0
    label = label[keep]
    pred = pred[keep]
    signed_margin = max(float(margin), 0.0)
    loss = torch.where(
        label > 0,
        torch.relu(signed_margin - pred),
        torch.relu(signed_margin + pred),
    )
    weights = torch.where(
        label > 0,
        torch.full_like(loss, max(float(positive_weight), 1.0e-6)),
        torch.ones_like(loss),
    )
    return (loss * weights).sum() / weights.sum().clamp_min(1.0e-6)


def _utility_target(
    reference: torch.Tensor,
    candidate: torch.Tensor,
    labels: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    reference_error = (labels - reference.detach()).abs()
    candidate_error = (labels - candidate.detach()).abs()
    return torch.sigmoid(
        (reference_error - candidate_error) / max(temperature, 1.0e-6)
    ).detach()


def _decision_losses(
    output: FrozenDecisionOutput,
    target: torch.Tensor,
    predictors: torch.Tensor,
    model: FrozenBackboneDualDecisionHead,
    config: dict[str, Any],
    binary_positive_weight: float = 1.0,
) -> dict[str, torch.Tensor]:
    loss_cfg = config["loss"]
    task = _regression_loss(
        str(loss_cfg.get("task_loss", "l1")), output.prediction, target
    )
    base_task = F.l1_loss(output.base_prediction, target)
    anchor_task = F.l1_loss(output.anchor_prediction, target)

    safe_margin = float(loss_cfg.get("safe_margin", 0.0))
    safe = torch.relu(
        (output.prediction - target).abs()
        - (output.anchor_prediction.detach() - target).abs()
        + safe_margin
    ).mean()
    correction_l2 = output.correction.square().mean()
    ordinal = _ordinal_loss(output.ordinal_logits, target)
    binary = _binary_loss(
        output.sign_logit, target, positive_weight=binary_positive_weight
    )
    boundary = _rounded_interval_loss(
        output.prediction,
        target,
        margin=float(loss_cfg.get("boundary_margin", 0.0)),
    )
    sign_margin = _sign_margin_loss(
        output.prediction,
        target,
        margin=float(loss_cfg.get("sign_margin", 0.0)),
        positive_weight=binary_positive_weight,
    )

    # Gate 0 chooses whether the learned expert blend should replace the
    # configured anchor. Gate 1 controls ordinal correction. Gate 2 controls
    # the near-zero sign correction. Targets are detached utility estimates.
    blend_target = _utility_target(
        output.anchor_prediction,
        output.expert_blend_prediction,
        target,
        float(loss_cfg.get("utility_temperature", 0.15)),
    )
    ordinal_shift = torch.clamp(
        output.ordinal_prediction - output.regression_prediction,
        min=-model.ordinal_limit,
        max=model.ordinal_limit,
    )
    ordinal_candidate = (
        output.regression_prediction + model.ordinal_scale * ordinal_shift
    )
    ordinal_target = _utility_target(
        output.regression_prediction,
        ordinal_candidate,
        target,
        float(loss_cfg.get("utility_temperature", 0.15)),
    )
    boundary_weight = torch.exp(
        -output.regression_prediction.abs()
        / max(model.sign_bandwidth, model.epsilon)
    )
    sign_shift = model.sign_scale * torch.tanh(output.sign_logit) * boundary_weight
    sign_candidate = ordinal_candidate + sign_shift
    sign_target = _utility_target(
        ordinal_candidate,
        sign_candidate,
        target,
        float(loss_cfg.get("utility_temperature", 0.15)),
    )
    utility_targets = torch.cat([blend_target, ordinal_target, sign_target], dim=1)
    gate_utility = F.binary_cross_entropy_with_logits(
        output.gate_logits, utility_targets.to(output.gate_logits.dtype)
    )

    # Sample-conditioned blend supervision. Unlike the v0.7 router, this head
    # cannot alter the backbone and its contribution is capped by blend_limit.
    predictor_errors = (target - predictors.detach()).abs()
    blend_temperature = max(
        float(loss_cfg.get("blend_target_temperature", 0.25)), 1.0e-6
    )
    blend_target_distribution = torch.softmax(
        -predictor_errors / blend_temperature, dim=1
    ).detach()
    blend_utility = F.kl_div(
        torch.log_softmax(output.expert_blend_logits, dim=1),
        blend_target_distribution,
        reduction="batchmean",
    )

    weights = {
        "safe": float(loss_cfg.get("lambda_safe", 0.25)),
        "correction_l2": float(loss_cfg.get("lambda_correction_l2", 0.01)),
        "ordinal": float(loss_cfg.get("lambda_ordinal", 0.08)),
        "binary": float(loss_cfg.get("lambda_binary", 0.08)),
        "boundary": float(loss_cfg.get("lambda_boundary", 0.0)),
        "sign_margin": float(loss_cfg.get("lambda_sign_margin", 0.0)),
        "gate_utility": float(loss_cfg.get("lambda_gate_utility", 0.08)),
        "blend_utility": float(loss_cfg.get("lambda_blend_utility", 0.04)),
    }
    total = task
    total = total + weights["safe"] * safe
    total = total + weights["correction_l2"] * correction_l2
    total = total + weights["ordinal"] * ordinal
    total = total + weights["binary"] * binary
    total = total + weights["boundary"] * boundary
    total = total + weights["sign_margin"] * sign_margin
    total = total + weights["gate_utility"] * gate_utility
    total = total + weights["blend_utility"] * blend_utility
    return {
        "total": total,
        "task": task,
        "base_task": base_task,
        "anchor_task": anchor_task,
        "safe": safe,
        "correction_l2": correction_l2,
        "ordinal": ordinal,
        "binary": binary,
        "boundary": boundary,
        "sign_margin": sign_margin,
        "gate_utility": gate_utility,
        "blend_utility": blend_utility,
    }


def _evaluate(
    model: FrozenBackboneDualDecisionHead,
    loader: DataLoader,
    device: torch.device,
    config: dict[str, Any],
    binary_positive_weight: float = 1.0,
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    model.eval()
    records: dict[str, list[np.ndarray]] = defaultdict(list)
    loss_sums: dict[str, float] = defaultdict(float)
    batches = 0
    with torch.no_grad():
        for features, base, predictors, target in loader:
            features = features.to(device)
            base = base.to(device)
            predictors = predictors.to(device)
            target = target.to(device)
            output = model(features, base, predictors)
            losses = _decision_losses(
                output,
                target,
                predictors,
                model,
                config,
                binary_positive_weight=binary_positive_weight,
            )
            for name, value in losses.items():
                loss_sums[name] += float(value.detach().cpu())
            records["prediction"].append(output.prediction.cpu().numpy())
            records["base_prediction"].append(output.base_prediction.cpu().numpy())
            records["anchor_prediction"].append(output.anchor_prediction.cpu().numpy())
            records["regression_prediction"].append(
                output.regression_prediction.cpu().numpy()
            )
            records["ordinal_prediction"].append(
                output.ordinal_prediction.cpu().numpy()
            )
            records["sign_logit"].append(output.sign_logit.cpu().numpy())
            records["delta"].append(output.delta.cpu().numpy())
            records["correction"].append(output.correction.cpu().numpy())
            records["expert_blend_prediction"].append(
                output.expert_blend_prediction.cpu().numpy()
            )
            records["expert_blend_weights"].append(
                output.expert_blend_weights.cpu().numpy()
            )
            records["gates"].append(output.gates.cpu().numpy())
            records["target"].append(target.cpu().numpy())
            batches += 1
    arrays = {name: np.concatenate(values, axis=0) for name, values in records.items()}
    metrics = regression_metrics(arrays["prediction"], arrays["target"])
    base_metrics = regression_metrics(arrays["base_prediction"], arrays["target"])
    anchor_metrics = regression_metrics(arrays["anchor_prediction"], arrays["target"])
    for name, value in base_metrics.items():
        metrics[f"base_{name}"] = value
    for name, value in anchor_metrics.items():
        metrics[f"anchor_{name}"] = value
    for name, value in loss_sums.items():
        metrics[f"loss_{name}"] = value / max(1, batches)
    return metrics, arrays


def _write_history(path: Path, history: list[dict[str, Any]]) -> None:
    if not history:
        return
    keys = sorted(set().union(*(row.keys() for row in history)))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(history)


def _save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    epoch: int,
    score: float,
    config: dict[str, Any],
    feature_names: list[str],
    scaler_mean: np.ndarray,
    scaler_std: np.ndarray,
    cache_manifest: dict[str, Any],
) -> None:
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": int(epoch),
            "score": float(score),
            "config": config,
            "feature_names": feature_names,
            "scaler_mean": scaler_mean,
            "scaler_std": scaler_std,
            "cache_manifest": cache_manifest,
        },
        path,
    )


def train_frozen_decision_experiment(
    config: dict[str, Any],
    cache_dir: str | Path,
    run_dir: str | Path,
    device: torch.device,
) -> dict[str, Any]:
    cache_dir = Path(cache_dir).resolve()
    run_dir = Path(run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    save_frozen_decision_config(config, run_dir / "config.resolved.yaml")

    manifest_path = cache_dir / "cache_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    cache_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    split_data = {
        split: _prepare_split(cache_dir, split, config)
        for split in ("train", "valid", "test")
    }
    reference_names = split_data["train"]["feature_names"]
    for split in ("valid", "test"):
        if split_data[split]["feature_names"] != reference_names:
            raise RuntimeError(f"Feature schema differs for split {split}")

    train_cfg = config["training"]
    train_splits = tuple(train_cfg.get("train_splits", ["train"]))
    if not train_splits or any(split not in {"train", "valid"} for split in train_splits):
        raise ValueError("training.train_splits may contain only train and valid")
    standardize = bool(config["cache"].get("standardize", True))
    clip = float(config["cache"].get("standardize_clip", 8.0))
    scaler_mean, scaler_std = _fit_scaler(
        [split_data[split]["features"] for split in train_splits], standardize
    )
    for split in split_data:
        split_data[split]["features_scaled"] = _scale(
            split_data[split]["features"], scaler_mean, scaler_std, clip
        )

    np.savez_compressed(
        run_dir / "feature_scaler.npz", mean=scaler_mean, std=scaler_std
    )
    save_schema(run_dir / "feature_schema.json", reference_names, config["cache"])

    train_features = np.concatenate(
        [split_data[split]["features_scaled"] for split in train_splits], axis=0
    )
    train_base = np.concatenate(
        [split_data[split]["base"] for split in train_splits], axis=0
    )
    train_predictors = np.concatenate(
        [split_data[split]["predictors"] for split in train_splits], axis=0
    )
    train_target = np.concatenate(
        [split_data[split]["target"] for split in train_splits], axis=0
    )
    non_neutral = train_target.reshape(-1) != 0
    positives = int(np.sum(train_target.reshape(-1)[non_neutral] > 0))
    negatives = int(np.sum(train_target.reshape(-1)[non_neutral] < 0))
    if bool(config["loss"].get("binary_balance", True)) and positives > 0:
        binary_positive_weight = float(negatives / positives)
    else:
        binary_positive_weight = 1.0

    datasets = {
        "train": _FrozenTensorDataset(
            train_features, train_base, train_predictors, train_target
        ),
        "valid": _FrozenTensorDataset(
            split_data["valid"]["features_scaled"],
            split_data["valid"]["base"],
            split_data["valid"]["predictors"],
            split_data["valid"]["target"],
        ),
        "test": _FrozenTensorDataset(
            split_data["test"]["features_scaled"],
            split_data["test"]["base"],
            split_data["test"]["predictors"],
            split_data["test"]["target"],
        ),
    }
    batch_size = int(train_cfg.get("batch_size", 64))
    num_workers = int(train_cfg.get("num_workers", 0))
    seed = int(config["experiment"].get("seed", 1111))
    generator = torch.Generator().manual_seed(seed)
    loaders = {
        "train": DataLoader(
            datasets["train"],
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            generator=generator,
        ),
        "valid": DataLoader(
            datasets["valid"], batch_size=batch_size, shuffle=False, num_workers=0
        ),
        "test": DataLoader(
            datasets["test"], batch_size=batch_size, shuffle=False, num_workers=0
        ),
    }

    model = FrozenBackboneDualDecisionHead(
        input_dim=int(train_features.shape[1]),
        blend_width=int(train_predictors.shape[1]),
        config=config,
    ).to(device)
    optimizer = AdamW(
        model.parameters(),
        lr=float(train_cfg.get("learning_rate", 1.0e-3)),
        weight_decay=float(train_cfg.get("weight_decay", 1.0e-4)),
    )
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=float(train_cfg.get("lr_factor", 0.5)),
        patience=int(train_cfg.get("lr_patience", 6)),
        min_lr=float(train_cfg.get("min_lr", 1.0e-6)),
    )

    protocol = get_protocol(train_cfg)
    write_protocol_notice(run_dir, protocol)
    (run_dir / "FROZEN_BACKBONE_NOTICE.txt").write_text(
        "\n".join(
            [
                "QFSD v0.9 frozen-backbone decision correction",
                "================================================",
                f"cache={cache_dir}",
                f"backbone_checkpoint={cache_manifest.get('checkpoint')}",
                f"backbone_sha256={cache_manifest.get('checkpoint_sha256')}",
                f"train_splits={list(train_splits)}",
                "The QFSD-v0.7 backbone is never updated by this run.",
                "Only the small dual-decision correction head is optimized.",
                "",
            ]
        ),
        encoding="utf-8",
    )

    epochs = int(train_cfg.get("epochs", 100))
    patience = int(train_cfg.get("early_stop_patience", 20))
    grad_clip = float(train_cfg.get("grad_clip", 2.0))
    best_score = float("inf")
    best_epoch = -1
    best_valid: dict[str, float] = {}
    best_test: dict[str, float] = {}
    test_exposure_count = 0
    history: list[dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        started = time.time()
        model.train()
        running: dict[str, float] = defaultdict(float)
        for features, base, predictors, target in loaders["train"]:
            features = features.to(device)
            base = base.to(device)
            predictors = predictors.to(device)
            target = target.to(device)
            optimizer.zero_grad(set_to_none=True)
            output = model(features, base, predictors)
            losses = _decision_losses(
                output,
                target,
                predictors,
                model,
                config,
                binary_positive_weight=binary_positive_weight,
            )
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            for name, value in losses.items():
                running[name] += float(value.detach().cpu())

        valid_metrics, _ = _evaluate(
            model, loaders["valid"], device, config, binary_positive_weight
        )
        test_metrics: dict[str, float] = {}
        if protocol["monitor_test_each_epoch"]:
            test_metrics, _ = _evaluate(
                model, loaders["test"], device, config, binary_positive_weight
            )
            test_exposure_count += 1

        selection_metrics = (
            test_metrics if protocol["selection_source"] == "test" else valid_metrics
        )
        scheduler_metrics = (
            test_metrics if protocol["scheduler_source"] == "test" else valid_metrics
        )
        score = selection_score(selection_metrics, train_cfg)
        scheduler.step(selection_score(scheduler_metrics, train_cfg))

        row: dict[str, Any] = {
            "epoch": epoch,
            "seconds": time.time() - started,
            "lr": optimizer.param_groups[0]["lr"],
            "selection_source": protocol["selection_source"],
            "selection_score": score,
            "train_total": running["total"] / max(1, len(loaders["train"])),
            "train_task": running["task"] / max(1, len(loaders["train"])),
            "train_boundary": running["boundary"] / max(1, len(loaders["train"])),
            "train_sign_margin": running["sign_margin"] / max(1, len(loaders["train"])),
            "train_safe": running["safe"] / max(1, len(loaders["train"])),
            "val_MAE": valid_metrics["MAE"],
            "val_Corr": valid_metrics.get("Corr", float("nan")),
            "val_Acc7": valid_metrics.get("Acc7", float("nan")),
            "val_Acc2": valid_metrics.get("Acc2_posneg", float("nan")),
            "val_F1": valid_metrics.get("F1_posneg", float("nan")),
        }
        if test_metrics:
            row.update(
                {
                    "test_MAE": test_metrics["MAE"],
                    "test_Corr": test_metrics.get("Corr", float("nan")),
                    "test_Acc7": test_metrics.get("Acc7", float("nan")),
                    "test_Acc2": test_metrics.get("Acc2_posneg", float("nan")),
                    "test_F1": test_metrics.get("F1_posneg", float("nan")),
                }
            )
        history.append(row)
        _write_history(run_dir / "history.csv", history)

        print(
            f"epoch={epoch:03d} train={row['train_total']:.5f} "
            f"val_MAE={valid_metrics['MAE']:.5f} "
            + (
                f"test_MAE={test_metrics['MAE']:.5f} "
                f"test_Acc7={100*test_metrics.get('Acc7', float('nan')):.2f} "
                f"test_Acc2={100*test_metrics.get('Acc2_posneg', float('nan')):.2f} "
                if test_metrics
                else ""
            )
            + f"score={score:.6f}",
            flush=True,
        )

        if score < best_score - 1.0e-8:
            best_score = score
            best_epoch = epoch
            best_valid = dict(valid_metrics)
            best_test = dict(test_metrics)
            _save_checkpoint(
                run_dir / "best.pt",
                model,
                optimizer,
                scheduler,
                epoch,
                score,
                config,
                reference_names,
                scaler_mean,
                scaler_std,
                cache_manifest,
            )
        if best_epoch > 0 and epoch - best_epoch >= patience:
            break

    if best_epoch < 0:
        raise RuntimeError("No frozen-decision checkpoint was selected")
    try:
        checkpoint = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(run_dir / "best.pt", map_location=device)
    model.load_state_dict(checkpoint["model"])
    valid_metrics, valid_arrays = _evaluate(
        model, loaders["valid"], device, config, binary_positive_weight
    )
    test_metrics, test_arrays = _evaluate(
        model, loaders["test"], device, config, binary_positive_weight
    )
    valid_arrays["ids"] = split_data["valid"]["ids"]
    valid_arrays["raw_text"] = split_data["valid"]["raw_text"]
    test_arrays["ids"] = split_data["test"]["ids"]
    test_arrays["raw_text"] = split_data["test"]["raw_text"]
    np.savez_compressed(run_dir / "valid_predictions.npz", **valid_arrays)
    np.savez_compressed(run_dir / "test_predictions.npz", **test_arrays)

    summary = {
        "protocol": {
            **protocol,
            "test_exposure_count": test_exposure_count,
            "not_for_clean_holdout_comparison": bool(protocol["exposed"]),
            "train_splits": list(train_splits),
            "frozen_backbone": True,
        },
        "best_epoch": best_epoch,
        "best_selection_score": best_score,
        "best_validation_metrics_at_selection": best_valid,
        "best_test_metrics_at_selection": best_test,
        "valid": valid_metrics,
        "test": test_metrics,
        "base_valid": {
            key.removeprefix("base_"): value
            for key, value in valid_metrics.items()
            if key.startswith("base_")
        },
        "base_test": {
            key.removeprefix("base_"): value
            for key, value in test_metrics.items()
            if key.startswith("base_")
        },
        "anchor_valid": {
            key.removeprefix("anchor_"): value
            for key, value in valid_metrics.items()
            if key.startswith("anchor_")
        },
        "anchor_test": {
            key.removeprefix("anchor_"): value
            for key, value in test_metrics.items()
            if key.startswith("anchor_")
        },
        "cache_manifest": cache_manifest,
        "feature_width": int(train_features.shape[1]),
        "predictor_names": list(PREDICTOR_NAMES),
        "train_sign_balance": {
            "positive": positives,
            "negative": negatives,
            "positive_weight": binary_positive_weight,
        },
    }
    write_json(summary, run_dir / "metrics.json")
    return summary
