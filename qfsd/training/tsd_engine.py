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
from qfsd.losses.tsd_objective import TSDObjective
from qfsd.models.tsd_anchor import TSDAnchorModel
from qfsd.types import MultimodalBatch
from qfsd.utils.logging import get_logger
from qfsd.utils.serialization import write_json

from .checkpoint import load_checkpoint, save_checkpoint
from .exposed_protocol import get_protocol, selection_score, write_protocol_notice


def _cpu_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Clone a model state to CPU for deterministic checkpoint averaging."""
    return {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }


def _average_state_dicts(
    states: list[dict[str, torch.Tensor]],
) -> dict[str, torch.Tensor]:
    """Average floating tensors and copy non-floating buffers from the first state."""
    if not states:
        raise ValueError("Cannot average an empty state list")
    averaged: dict[str, torch.Tensor] = {}
    for key in states[0]:
        reference = states[0][key]
        if torch.is_floating_point(reference):
            accumulator = torch.zeros_like(reference, dtype=torch.float64)
            for state in states:
                accumulator.add_(state[key].to(dtype=torch.float64))
            averaged[key] = (accumulator / float(len(states))).to(dtype=reference.dtype)
        else:
            averaged[key] = reference.clone()
    return averaged


def _parameter_groups(
    model: TSDAnchorModel,
    training_cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    base_lr = float(training_cfg.get("learning_rate", 1.0e-4))
    bert_lr = float(training_cfg.get("bert_learning_rate", base_lr))
    bert_params: list[torch.nn.Parameter] = []
    other_params: list[torch.nn.Parameter] = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if name.startswith("text_encoder.bert"):
            bert_params.append(parameter)
        else:
            other_params.append(parameter)
    groups = [{"params": other_params, "lr": base_lr, "name": "tsd"}]
    if bert_params:
        groups.append({"params": bert_params, "lr": bert_lr, "name": "bert"})
    return groups


def _build_optimizer(
    model: TSDAnchorModel,
    training_cfg: dict[str, Any],
) -> torch.optim.Optimizer:
    name = str(training_cfg.get("optimizer", "adam")).lower()
    kwargs = {
        "lr": float(training_cfg.get("learning_rate", 1.0e-4)),
        "weight_decay": float(training_cfg.get("weight_decay", 1.0e-5)),
    }
    groups = _parameter_groups(model, training_cfg)
    if name == "adam":
        return Adam(groups, **kwargs)
    if name == "adamw":
        return AdamW(groups, **kwargs)
    raise ValueError(f"Unsupported training.optimizer: {name}")


def _set_bert_trainable(model: TSDAnchorModel, trainable: bool) -> None:
    bert = getattr(model.text_encoder, "bert", None)
    if bert is None:
        return
    for parameter in bert.parameters():
        parameter.requires_grad_(trainable)


def evaluate_tsd_loader(
    model: TSDAnchorModel,
    objective: TSDObjective,
    loader: DataLoader,
    device: torch.device,
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    model.eval()
    predictions: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    ids: list[object] = []
    loss_sums: dict[str, float] = defaultdict(float)
    batches = 0
    with torch.no_grad():
        for batch in loader:
            assert isinstance(batch, MultimodalBatch)
            batch = batch.to(device)
            output = model(batch)
            losses = objective(output, batch)
            for key, value in losses.items():
                loss_sums[key] += float(value.detach().cpu())
            predictions.append(output.prediction.detach().cpu().numpy())
            targets.append(batch.labels.detach().cpu().numpy())
            ids.extend(batch.ids)
            batches += 1

    prediction = np.concatenate(predictions, axis=0)
    target = np.concatenate(targets, axis=0)
    metrics = regression_metrics(prediction, target)
    for key, value in loss_sums.items():
        metrics[f"loss_{key}"] = value / max(1, batches)
    arrays = {
        "prediction": prediction,
        "target": target,
        "ids": np.asarray(ids, dtype=object),
    }
    return metrics, arrays


def _write_history(path: Path, history: list[dict[str, Any]]) -> None:
    if not history:
        return
    keys = sorted(set().union(*(record.keys() for record in history)))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(history)


def train_tsd_experiment(
    config: dict[str, Any],
    loaders: dict[str, DataLoader],
    feature_dims: dict[str, int],
    run_dir: str | Path,
    device: torch.device,
) -> dict[str, Any]:
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = get_logger(f"tsd.{run_dir.name}", run_dir / "train.log")
    save_config(config, run_dir / "config.resolved.yaml")

    train_cfg = config["training"]
    protocol = get_protocol(train_cfg)
    write_protocol_notice(run_dir, protocol)

    model = TSDAnchorModel(config, feature_dims).to(device)
    objective = TSDObjective(config).to(device)
    optimizer = _build_optimizer(model, train_cfg)
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=float(train_cfg.get("lr_factor", 0.5)),
        patience=int(train_cfg.get("lr_patience", 3)),
        min_lr=float(train_cfg.get("min_lr", 1.0e-7)),
    )

    epochs = int(train_cfg.get("epochs", 50))
    bert_freeze_epochs = int(train_cfg.get("bert_freeze_epochs", 0))
    early_stop = int(train_cfg.get("early_stop_patience", 10))
    grad_clip = float(train_cfg.get("grad_clip", 1.0))
    accumulation = max(1, int(train_cfg.get("gradient_accumulation", 1)))
    evaluate_test = bool(train_cfg.get("evaluate_test", True)) or bool(
        protocol["exposed"]
    )
    amp_enabled = bool(train_cfg.get("amp", True) and device.type == "cuda")
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        try:
            scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
        except TypeError:
            scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)

    best_score = float("inf")
    best_mae = float("inf")
    best_epoch = -1
    best_validation_metrics: dict[str, float] = {}
    best_test_metrics: dict[str, float] = {}
    history: list[dict[str, Any]] = []

    # Top-k averaging remains a validation-selected stabilization method.
    # It is disabled in test-oracle mode to keep the oracle definition explicit.
    checkpoint_top_k = max(1, int(train_cfg.get("checkpoint_top_k", 1)))
    if protocol["selection_source"] == "test":
        checkpoint_top_k = 1
    checkpoint_average_tolerance = float(
        train_cfg.get("checkpoint_average_tolerance", 0.0)
    )
    top_states: list[tuple[float, int, dict[str, torch.Tensor]]] = []

    oracle_best_test_score = float("inf")
    oracle_best_test_epoch = -1
    oracle_best_test_metrics: dict[str, float] = {}
    test_exposure_count = 0

    for epoch in range(1, epochs + 1):
        start = time.time()
        model.train()
        _set_bert_trainable(model, trainable=epoch > bert_freeze_epochs)
        running: dict[str, float] = defaultdict(float)
        optimizer.zero_grad(set_to_none=True)

        progress = tqdm(loaders["train"], desc=f"TSD epoch {epoch}/{epochs}", leave=False)
        for step, batch in enumerate(progress, start=1):
            assert isinstance(batch, MultimodalBatch)
            batch = batch.to(device)
            with torch.autocast(device_type=device.type, enabled=amp_enabled):
                output = model(batch)
                losses = objective(output, batch)
                scaled_loss = losses["total"] / accumulation
            scaler.scale(scaled_loss).backward()
            if step % accumulation == 0 or step == len(loaders["train"]):
                scaler.unscale_(optimizer)
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            for key, value in losses.items():
                running[key] += float(value.detach().cpu())
            progress.set_postfix(loss=f"{running['total'] / step:.4f}")

        val_metrics, _ = evaluate_tsd_loader(model, objective, loaders["valid"], device)
        test_metrics_epoch: dict[str, float] = {}
        if protocol["monitor_test_each_epoch"]:
            test_metrics_epoch, _ = evaluate_tsd_loader(
                model, objective, loaders["test"], device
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
            "val_Acc2": val_metrics.get("Acc2_posneg", float("nan")),
            "val_F1": val_metrics.get("F1_posneg", float("nan")),
            "bert_trainable": int(epoch > bert_freeze_epochs),
            "lr": optimizer.param_groups[0]["lr"],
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
                "test_Acc7=%.4f select=%s score=%.6f",
                epoch,
                train_total,
                val_metrics["MAE"],
                test_metrics_epoch["MAE"],
                test_metrics_epoch.get("Acc7", float("nan")),
                protocol["selection_source"],
                current_score,
            )
        else:
            logger.info(
                "epoch=%d train=%.4f val_MAE=%.4f val_Acc7=%.4f score=%.6f",
                epoch,
                train_total,
                val_metrics["MAE"],
                val_metrics.get("Acc7", float("nan")),
                current_score,
            )

        if (
            checkpoint_top_k > 1
            and protocol["selection_source"] == "validation"
            and np.isfinite(float(val_metrics["MAE"]))
        ):
            current_mae = float(val_metrics["MAE"])
            should_store = (
                len(top_states) < checkpoint_top_k
                or current_mae < max(item[0] for item in top_states) - 1.0e-12
            )
            if should_store:
                top_states.append((current_mae, epoch, _cpu_state_dict(model)))
                top_states.sort(key=lambda item: (item[0], item[1]))
                del top_states[checkpoint_top_k:]

        if current_score < best_score - 1.0e-6:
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

        if best_epoch >= 0 and epoch - best_epoch >= early_stop:
            logger.info(
                "early stopping at epoch %d (best=%d; source=%s)",
                epoch,
                best_epoch,
                protocol["selection_source"],
            )
            break

    if best_epoch < 0 or not (run_dir / "best.pt").exists():
        raise RuntimeError("No TSD checkpoint was selected; selection metric was not finite.")

    checkpoint = load_checkpoint(run_dir / "best.pt", map_location=device)
    model.load_state_dict(checkpoint["model"])
    valid_metrics, valid_arrays = evaluate_tsd_loader(
        model, objective, loaders["valid"], device
    )
    selected_mode = "best_single"
    selected_epochs = [best_epoch]

    if checkpoint_top_k > 1 and len(top_states) >= 2:
        averaged_state = _average_state_dicts([item[2] for item in top_states])
        model.load_state_dict(averaged_state)
        averaged_metrics, averaged_arrays = evaluate_tsd_loader(
            model, objective, loaders["valid"], device
        )
        logger.info(
            "top-k checkpoint average: epochs=%s val_MAE=%.6f; single val_MAE=%.6f",
            [item[1] for item in top_states],
            averaged_metrics["MAE"],
            valid_metrics["MAE"],
        )
        if averaged_metrics["MAE"] <= valid_metrics["MAE"] + checkpoint_average_tolerance:
            selected_mode = "topk_average"
            selected_epochs = [item[1] for item in top_states]
            valid_metrics = averaged_metrics
            valid_arrays = averaged_arrays
            save_checkpoint(
                run_dir / "best.pt",
                model,
                optimizer,
                scheduler,
                best_epoch,
                float(valid_metrics["MAE"]),
                config,
                feature_dims,
            )
        else:
            model.load_state_dict(checkpoint["model"])

    np.savez_compressed(run_dir / "valid_predictions.npz", **valid_arrays)
    top_states.clear()

    test_metrics: dict[str, float] = {}
    if evaluate_test:
        test_metrics, test_arrays = evaluate_tsd_loader(
            model, objective, loaders["test"], device
        )
        np.savez_compressed(run_dir / "test_predictions.npz", **test_arrays)
        logger.info("test metrics: %s", test_metrics)
    else:
        logger.info("test evaluation skipped by training.evaluate_test=false")

    summary = {
        "architecture": "tsd_anchor",
        "protocol": {
            **protocol,
            "test_exposure_count": test_exposure_count,
            "not_for_clean_holdout_comparison": bool(protocol["exposed"]),
        },
        "best_epoch": best_epoch,
        "best_selection_score": best_score,
        "best_selection_MAE": best_mae,
        "best_validation_metrics_at_selection": best_validation_metrics,
        "best_test_metrics_at_selection": best_test_metrics,
        "oracle_best_test_epoch": oracle_best_test_epoch,
        "oracle_best_test_score": (
            oracle_best_test_score
            if np.isfinite(oracle_best_test_score)
            else None
        ),
        "oracle_best_test_metrics": oracle_best_test_metrics,
        "checkpoint_selection": {
            "mode": selected_mode,
            "source": protocol["selection_source"],
            "epochs": selected_epochs,
            "validation_MAE": float(valid_metrics["MAE"]),
        },
        "valid": valid_metrics,
        "test": test_metrics,
        "feature_dims": feature_dims,
    }
    write_json(summary, run_dir / "metrics.json")
    return summary
