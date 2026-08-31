from __future__ import annotations

import csv
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.optim import Adam, AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from tqdm import tqdm

from qfsd.config import save_config
from qfsd.evaluation.metrics import regression_metrics
from qfsd.losses import QFSDObjective
from qfsd.models import QFSDModel
from qfsd.types import MultimodalBatch
from qfsd.utils.logging import get_logger
from qfsd.utils.serialization import write_json

from .checkpoint import load_checkpoint, save_checkpoint
from .exposed_protocol import get_protocol, selection_score, write_protocol_notice


def _parameter_groups(model: QFSDModel, training_cfg: dict[str, Any]) -> list[dict[str, Any]]:
    base_lr = float(training_cfg.get("learning_rate", 1e-4))
    bert_lr = float(training_cfg.get("bert_learning_rate", 2e-5))
    bert_params: list[torch.nn.Parameter] = []
    other_params: list[torch.nn.Parameter] = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if name.startswith("text_encoder.bert"):
            bert_params.append(parameter)
        else:
            other_params.append(parameter)
    groups = [{"params": other_params, "lr": base_lr, "name": "qfsd"}]
    if bert_params:
        groups.append({"params": bert_params, "lr": bert_lr, "name": "bert"})
    return groups


def _build_optimizer(model: QFSDModel, training_cfg: dict[str, Any]) -> torch.optim.Optimizer:
    name = str(training_cfg.get("optimizer", "adamw")).lower()
    kwargs = {
        "lr": float(training_cfg.get("learning_rate", 1e-4)),
        "weight_decay": float(training_cfg.get("weight_decay", 1e-5)),
    }
    groups = _parameter_groups(model, training_cfg)
    if name == "adam":
        return Adam(groups, **kwargs)
    if name == "adamw":
        return AdamW(groups, **kwargs)
    raise ValueError(f"Unsupported training.optimizer: {name}")


def _set_bert_trainable(model: QFSDModel, trainable: bool) -> None:
    bert = getattr(model.text_encoder, "bert", None)
    if bert is None:
        return
    for parameter in bert.parameters():
        parameter.requires_grad_(trainable)


def _selection_score(metrics: dict[str, float], training_cfg: dict[str, Any]) -> float:
    metric = str(training_cfg.get("selection_metric", "mae")).lower()
    if metric == "mae":
        return float(metrics["MAE"])
    if metric == "composite":
        weights = training_cfg.get("selection_weights", {})
        return (
            float(metrics["MAE"])
            - float(weights.get("acc7", 0.10)) * float(metrics.get("Acc7", 0.0))
            - float(weights.get("acc2", 0.05)) * float(metrics.get("Acc2_posneg", 0.0))
            - float(weights.get("f1", 0.05)) * float(metrics.get("F1_posneg", 0.0))
            - float(weights.get("corr", 0.02)) * float(metrics.get("Corr", 0.0))
        )
    raise ValueError(f"Unsupported training.selection_metric: {metric}")


def evaluate_loader(
    model: QFSDModel,
    objective: QFSDObjective,
    loader: DataLoader,
    device: torch.device,
    calibration_active: bool = True,
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    model.eval()
    predictions: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    ids: list[object] = []
    expert_weights: list[np.ndarray] = []
    expert_predictions: dict[str, list[np.ndarray]] = defaultdict(list)
    attractor_gates: dict[str, list[np.ndarray]] = defaultdict(list)
    loss_sums: dict[str, float] = defaultdict(float)
    batches = 0
    with torch.no_grad():
        for batch in loader:
            assert isinstance(batch, MultimodalBatch)
            batch = batch.to(device)
            output = model(batch, calibration_active=calibration_active)
            losses = objective(output, batch)
            if not bool(torch.isfinite(output.prediction).all()):
                raise FloatingPointError(
                    f"Non-finite evaluation predictions for ids={list(batch.ids)[:8]}"
                )
            nonfinite_losses = {
                key: float(value.detach().float().cpu())
                for key, value in losses.items()
                if not bool(torch.isfinite(value).all())
            }
            if nonfinite_losses:
                raise FloatingPointError(
                    f"Non-finite evaluation losses for ids={list(batch.ids)[:8]}: "
                    f"{nonfinite_losses}"
                )
            for key, value in losses.items():
                loss_sums[key] += float(value.detach().cpu())
            predictions.append(output.prediction.detach().cpu().numpy())
            targets.append(batch.labels.detach().cpu().numpy())
            if output.expert_weights is not None:
                expert_weights.append(output.expert_weights.detach().cpu().numpy())
                for name, value in output.expert_predictions.items():
                    expert_predictions[name].append(value.detach().cpu().numpy())
                for name, value in output.attractor_gates.items():
                    attractor_gates[name].append(value.detach().cpu().numpy())
            ids.extend(batch.ids)
            batches += 1

    pred = np.concatenate(predictions, axis=0)
    true = np.concatenate(targets, axis=0)
    metrics = regression_metrics(pred, true)
    for key, value in loss_sums.items():
        metrics[f"loss_{key}"] = value / max(1, batches)
    arrays = {"prediction": pred, "target": true, "ids": np.asarray(ids, dtype=object)}
    if expert_weights:
        arrays["expert_weights"] = np.concatenate(expert_weights, axis=0)
        for name, values in expert_predictions.items():
            arrays[f"expert_prediction_{name}"] = np.concatenate(values, axis=0)
        for name, values in attractor_gates.items():
            arrays[f"attractor_gate_{name}"] = np.concatenate(values, axis=0)
    return metrics, arrays


def _write_history(path: Path, history: list[dict[str, Any]]) -> None:
    if not history:
        return
    keys = sorted(set().union(*(record.keys() for record in history)))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(history)


def train_experiment(
    config: dict[str, Any],
    loaders: dict[str, DataLoader],
    feature_dims: dict[str, int],
    run_dir: str | Path,
    device: torch.device,
) -> dict[str, Any]:
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = get_logger(f"qfsd.{run_dir.name}", run_dir / "train.log")
    save_config(config, run_dir / "config.resolved.yaml")

    train_cfg = config["training"]
    protocol = get_protocol(train_cfg)
    write_protocol_notice(run_dir, protocol)

    model = QFSDModel(config, feature_dims).to(device)
    objective = QFSDObjective(config).to(device)
    optimizer = _build_optimizer(model, train_cfg)
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=float(train_cfg.get("lr_factor", 0.5)),
        patience=int(train_cfg.get("lr_patience", 3)),
        min_lr=float(train_cfg.get("min_lr", 1e-7)),
    )

    epochs = int(train_cfg.get("epochs", 50))
    warmup_epochs = int(train_cfg.get("factor_warmup_epochs", 0))
    bert_freeze_epochs = int(train_cfg.get("bert_freeze_epochs", 0))
    early_stop = int(train_cfg.get("early_stop_patience", 10))
    grad_clip = float(train_cfg.get("grad_clip", 1.0))
    accumulation = max(1, int(train_cfg.get("gradient_accumulation", 1)))
    evaluate_test = bool(train_cfg.get("evaluate_test", True)) or bool(
        protocol["exposed"]
    )
    amp_enabled = bool(train_cfg.get("amp", True) and device.type == "cuda")
    # A lower initial scale is safer for the long unaligned audio/visual path.
    # Dynamic scaling will still grow it after stable optimizer steps.
    amp_init_scale = float(train_cfg.get("amp_init_scale", 4096.0))
    amp_growth_interval = int(train_cfg.get("amp_growth_interval", 2000))
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        try:
            scaler = torch.amp.GradScaler(
                "cuda",
                enabled=amp_enabled,
                init_scale=amp_init_scale,
                growth_interval=amp_growth_interval,
            )
        except TypeError:
            scaler = torch.cuda.amp.GradScaler(
                enabled=amp_enabled,
                init_scale=amp_init_scale,
                growth_interval=amp_growth_interval,
            )
    else:
        scaler = torch.cuda.amp.GradScaler(
            enabled=amp_enabled,
            init_scale=amp_init_scale,
            growth_interval=amp_growth_interval,
        )

    best_score = float("inf")
    best_mae = float("inf")
    best_epoch = -1
    best_validation_metrics: dict[str, float] = {}
    best_test_metrics: dict[str, float] = {}
    history: list[dict[str, Any]] = []

    oracle_best_test_score = float("inf")
    oracle_best_test_epoch = -1
    oracle_best_test_metrics: dict[str, float] = {}
    test_exposure_count = 0

    # AMP can legitimately encounter a transient fp16 overflow.  GradScaler is
    # designed to skip that optimizer step and reduce its scale.  Treat only
    # repeated overflows as a hard numerical failure.
    amp_overflow_skips = 0
    amp_consecutive_overflows = 0
    amp_max_consecutive_overflows = int(
        train_cfg.get("amp_max_consecutive_overflows", 8)
    )

    for epoch in range(1, epochs + 1):
        start = time.time()
        model.train()
        _set_bert_trainable(model, trainable=epoch > bert_freeze_epochs)
        calibration_active = epoch > warmup_epochs
        running: dict[str, float] = defaultdict(float)
        optimizer.zero_grad(set_to_none=True)

        progress = tqdm(loaders["train"], desc=f"epoch {epoch}/{epochs}", leave=False)
        for step, batch in enumerate(progress, start=1):
            assert isinstance(batch, MultimodalBatch)
            batch = batch.to(device)
            with torch.autocast(device_type=device.type, enabled=amp_enabled):
                output = model(batch, calibration_active=calibration_active)
                losses = objective(output, batch)
                nonfinite_losses = {
                    key: float(value.detach().float().cpu())
                    for key, value in losses.items()
                    if not bool(torch.isfinite(value).all())
                }
                if nonfinite_losses:
                    raise FloatingPointError(
                        f"Non-finite losses at epoch={epoch}, step={step}, "
                        f"ids={list(batch.ids)[:8]}: {nonfinite_losses}"
                    )
                scaled_loss = losses["total"] / accumulation
            scaler.scale(scaled_loss).backward()
            if step % accumulation == 0 or step == len(loaders["train"]):
                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), grad_clip, error_if_nonfinite=False
                )
                grad_norm_finite = bool(torch.isfinite(grad_norm).all())

                if not grad_norm_finite:
                    bad_parameters = [
                        name
                        for name, parameter in model.named_parameters()
                        if parameter.grad is not None
                        and not bool(torch.isfinite(parameter.grad).all())
                    ]
                    if not amp_enabled:
                        raise FloatingPointError(
                            f"Non-finite gradients without AMP at epoch={epoch}, "
                            f"step={step}, ids={list(batch.ids)[:8]}, "
                            f"bad_parameters={bad_parameters[:20]}"
                        )

                    old_scale = float(scaler.get_scale())
                    new_scale = max(old_scale * 0.5, 1.0)
                    # Do not call optimizer.step on a non-finite update.  Reset
                    # GradScaler explicitly, then clear the contaminated grads.
                    scaler.update(new_scale=new_scale)
                    optimizer.zero_grad(set_to_none=True)
                    amp_overflow_skips += 1
                    amp_consecutive_overflows += 1
                    logger.warning(
                        "AMP overflow: skipped optimizer update at epoch=%d "
                        "step=%d scale=%.1f->%.1f consecutive=%d/%d "
                        "bad_parameters=%s ids=%s",
                        epoch,
                        step,
                        old_scale,
                        new_scale,
                        amp_consecutive_overflows,
                        amp_max_consecutive_overflows,
                        bad_parameters[:8],
                        list(batch.ids)[:8],
                    )
                    if (
                        amp_consecutive_overflows
                        >= amp_max_consecutive_overflows
                        or (new_scale <= 1.0 and old_scale <= 1.0)
                    ):
                        raise FloatingPointError(
                            f"Persistent AMP gradient overflow at epoch={epoch}, "
                            f"step={step}; scale={new_scale}; "
                            f"consecutive={amp_consecutive_overflows}; "
                            f"bad_parameters={bad_parameters[:20]}; "
                            f"ids={list(batch.ids)[:8]}"
                        )
                    # Keep epoch loss accounting complete even though this
                    # optimizer update was intentionally skipped.
                    for key, value in losses.items():
                        running[key] += float(value.detach().cpu())
                    progress.set_postfix(loss=f"{running['total'] / step:.4f}")
                    continue

                amp_consecutive_overflows = 0
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            for key, value in losses.items():
                running[key] += float(value.detach().cpu())
            progress.set_postfix(loss=f"{running['total'] / step:.4f}")

        val_metrics, _ = evaluate_loader(
            model,
            objective,
            loaders["valid"],
            device,
            calibration_active,
        )
        test_metrics_epoch: dict[str, float] = {}
        if protocol["monitor_test_each_epoch"]:
            test_metrics_epoch, _ = evaluate_loader(
                model,
                objective,
                loaders["test"],
                device,
                calibration_active,
            )
            test_exposure_count += 1
            test_score_epoch = selection_score(test_metrics_epoch, train_cfg)
            if test_score_epoch < oracle_best_test_score - 1.0e-12:
                oracle_best_test_score = test_score_epoch
                oracle_best_test_epoch = epoch
                oracle_best_test_metrics = dict(test_metrics_epoch)

        selection_metrics = (
            test_metrics_epoch
            if protocol["selection_source"] == "test"
            else val_metrics
        )
        scheduler_metrics = (
            test_metrics_epoch
            if protocol["scheduler_source"] == "test"
            else val_metrics
        )
        current_score = selection_score(selection_metrics, train_cfg)
        if calibration_active:
            scheduler.step(selection_score(scheduler_metrics, train_cfg))

        train_total = running["total"] / max(1, len(loaders["train"]))
        record: dict[str, Any] = {
            "epoch": epoch,
            "seconds": time.time() - start,
            "train_total": train_total,
            "selection_source": protocol["selection_source"],
            "selection_score": current_score,
            "val_MAE": val_metrics["MAE"],
            "val_Corr": val_metrics.get("Corr", float("nan")),
            "val_Acc7": val_metrics.get("Acc7", float("nan")),
            "val_Acc2": val_metrics["Acc2_posneg"],
            "val_F1": val_metrics["F1_posneg"],
            "calibration_active": int(calibration_active),
            "bert_trainable": int(epoch > bert_freeze_epochs),
            "lr": optimizer.param_groups[0]["lr"],
            "amp_scale": float(scaler.get_scale()),
            "amp_overflow_skips": int(amp_overflow_skips),
        }
        if test_metrics_epoch:
            record.update(
                {
                    "test_MAE": test_metrics_epoch["MAE"],
                    "test_Corr": test_metrics_epoch.get("Corr", float("nan")),
                    "test_Acc7": test_metrics_epoch.get("Acc7", float("nan")),
                    "test_Acc2": test_metrics_epoch.get(
                        "Acc2_posneg", float("nan")
                    ),
                    "test_F1": test_metrics_epoch.get(
                        "F1_posneg", float("nan")
                    ),
                }
            )
        history.append(record)
        _write_history(run_dir / "history.csv", history)

        if test_metrics_epoch:
            logger.info(
                "epoch=%d train=%.4f val_MAE=%.4f test_MAE=%.4f "
                "test_Acc7=%.4f score=%.4f source=%s active=%s",
                epoch,
                train_total,
                val_metrics["MAE"],
                test_metrics_epoch["MAE"],
                test_metrics_epoch.get("Acc7", float("nan")),
                current_score,
                protocol["selection_source"],
                calibration_active,
            )
        else:
            logger.info(
                "epoch=%d train=%.4f val_MAE=%.4f val_Acc7=%.4f "
                "score=%.4f active=%s",
                epoch,
                train_total,
                val_metrics["MAE"],
                val_metrics.get("Acc7", float("nan")),
                current_score,
                calibration_active,
            )

        if calibration_active and current_score < best_score - 1e-6:
            best_score = current_score
            best_mae = float(selection_metrics["MAE"])
            best_epoch = epoch
            best_validation_metrics = dict(val_metrics)
            best_test_metrics = dict(test_metrics_epoch)
            save_checkpoint(
                run_dir / "best.pt",
                model,
                optimizer,
                scheduler,
                epoch,
                best_score,
                config,
                feature_dims,
            )
        if calibration_active and best_epoch >= 0 and epoch - best_epoch >= early_stop:
            logger.info(
                "early stopping at epoch %d (best=%d; source=%s)",
                epoch,
                best_epoch,
                protocol["selection_source"],
            )
            break

    if best_epoch < 0 or not (run_dir / "best.pt").exists():
        raise RuntimeError(
            "No checkpoint was selected. Ensure epochs exceed factor_warmup_epochs and "
            "selection metrics are finite."
        )

    checkpoint = load_checkpoint(run_dir / "best.pt", map_location=device)
    model.load_state_dict(checkpoint["model"])
    valid_metrics, valid_arrays = evaluate_loader(
        model, objective, loaders["valid"], device, True
    )
    np.savez_compressed(run_dir / "valid_predictions.npz", **valid_arrays)

    test_metrics: dict[str, float] = {}
    if evaluate_test:
        test_metrics, test_arrays = evaluate_loader(
            model, objective, loaders["test"], device, True
        )
        np.savez_compressed(run_dir / "test_predictions.npz", **test_arrays)
        logger.info("test metrics: %s", test_metrics)
    else:
        logger.info("test evaluation skipped by training.evaluate_test=false")

    summary = {
        "protocol": {
            **protocol,
            "test_exposure_count": test_exposure_count,
            "not_for_clean_holdout_comparison": bool(protocol["exposed"]),
        },
        "best_epoch": best_epoch,
        "best_selection_source": protocol["selection_source"],
        "best_selection_score": best_score,
        "best_selection_MAE": best_mae,
        "best_validation_score": (
            best_score if protocol["selection_source"] == "validation" else None
        ),
        "best_validation_MAE": (
            best_mae if protocol["selection_source"] == "validation" else None
        ),
        "best_validation_metrics_at_selection": best_validation_metrics,
        "best_test_metrics_at_selection": best_test_metrics,
        "oracle_best_test_epoch": oracle_best_test_epoch,
        "oracle_best_test_score": (
            oracle_best_test_score
            if np.isfinite(oracle_best_test_score)
            else None
        ),
        "oracle_best_test_metrics": oracle_best_test_metrics,
        "valid": valid_metrics,
        "test": test_metrics,
        "feature_dims": feature_dims,
    }
    write_json(summary, run_dir / "metrics.json")
    return summary
