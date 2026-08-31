#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

from qfsd.config import load_config, save_config
from qfsd.data.group_cv import (
    build_subset_loader,
    build_test_dataset,
    build_train_valid_combined,
    extract_group_id,
    make_group_folds,
)
from qfsd.evaluation.metrics import regression_metrics
from qfsd.losses.tsd_objective import TSDObjective
from qfsd.models.tsd_anchor import TSDAnchorModel
from qfsd.training.checkpoint import load_checkpoint
from qfsd.training.tsd_engine import evaluate_tsd_loader, train_tsd_experiment
from qfsd.utils import resolve_device, seed_everything
from qfsd.utils.serialization import write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Group-aware train+valid cross-validation ensemble for the TSD anchor. "
            "Test evaluation is opt-in and occurs only after all folds are frozen."
        )
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-path")
    parser.add_argument("--seed", type=int, default=1111)
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-dir")
    parser.add_argument("--set", action="append", default=[])
    parser.add_argument("--evaluate-test", action="store_true")
    parser.add_argument("--prune-checkpoints", action="store_true")
    parser.add_argument("--calibration-min-gain", type=float, default=0.002)
    parser.add_argument("--calibration-ridge", type=float, default=1.0e-3)
    return parser.parse_args()


def _fit_affine_calibration(
    prediction: np.ndarray,
    target: np.ndarray,
    ridge: float,
) -> tuple[float, float]:
    pred = np.asarray(prediction, dtype=np.float64).reshape(-1)
    truth = np.asarray(target, dtype=np.float64).reshape(-1)
    design = np.column_stack([pred, np.ones_like(pred)])
    gram = design.T @ design
    penalty = np.diag([float(ridge), 0.0])
    rhs = design.T @ truth
    slope, intercept = np.linalg.solve(gram + penalty, rhs)
    # Keep calibration rank-preserving and bounded; this is a dev-only rule.
    slope = float(np.clip(slope, 0.50, 1.50))
    intercept = float(np.clip(intercept, -0.75, 0.75))
    return slope, intercept


def _apply_calibration(
    prediction: np.ndarray,
    slope: float,
    intercept: float,
) -> np.ndarray:
    return np.clip(slope * prediction + intercept, -3.0, 3.0)


def _load_model_for_fold(
    config: dict[str, Any],
    feature_dims: dict[str, int],
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[TSDAnchorModel, TSDObjective]:
    model = TSDAnchorModel(config, feature_dims).to(device)
    checkpoint = load_checkpoint(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model"])
    objective = TSDObjective(config).to(device)
    return model, objective


def main() -> None:
    args = parse_args()
    overrides = list(args.set)
    if args.data_path:
        overrides.append(f"data.path={args.data_path}")
    overrides.extend(
        [
            f"experiment.seed={args.seed}",
            f"experiment.device={args.device}",
            "training.evaluate_test=false",
        ]
    )
    config = load_config(args.config, overrides)
    config["experiment"]["seed"] = int(args.seed)
    config["training"]["evaluate_test"] = False

    root = Path(config["experiment"].get("output_root", "runs"))
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        output_dir = root / f"{config['experiment'].get('name', 'tsd')}_cv{args.folds}_{stamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    save_config(config, output_dir / "config.resolved.yaml")

    combined = build_train_valid_combined(config["data"])
    feature_dims = combined.feature_dims()
    folds = make_group_folds(combined, int(args.folds), int(args.seed))
    device = resolve_device(args.device)
    train_cfg = config["training"]

    oof_prediction = np.full((len(combined), 1), np.nan, dtype=np.float32)
    oof_target = combined.labels_array.astype(np.float32).copy()
    fold_records: list[dict[str, Any]] = []
    checkpoint_records: list[tuple[int, Path, dict[str, Any]]] = []

    all_groups = [extract_group_id(item) for item in combined.ids]
    fold_manifest: list[dict[str, Any]] = []

    for fold_index, (train_indices, valid_indices) in enumerate(folds):
        fold_seed = int(args.seed) + 1009 * fold_index
        fold_dir = output_dir / f"fold_{fold_index}"
        fold_dir.mkdir(parents=True, exist_ok=True)

        fold_config = copy.deepcopy(config)
        fold_config["experiment"]["seed"] = fold_seed
        fold_config["experiment"]["name"] = (
            f"{config['experiment'].get('name', 'tsd')}_fold{fold_index}"
        )
        fold_config["training"]["evaluate_test"] = False

        loaders = {
            "train": build_subset_loader(
                combined,
                train_indices,
                batch_size=int(train_cfg.get("batch_size", 16)),
                shuffle=True,
                num_workers=int(train_cfg.get("num_workers", 0)),
                pin_memory=bool(train_cfg.get("pin_memory", True)),
                seed=fold_seed,
            ),
            "valid": build_subset_loader(
                combined,
                valid_indices,
                batch_size=int(train_cfg.get("batch_size", 16)),
                shuffle=False,
                num_workers=int(train_cfg.get("num_workers", 0)),
                pin_memory=bool(train_cfg.get("pin_memory", True)),
                seed=fold_seed + 10_000,
            ),
            # Placeholder required by the common engine interface.  Because
            # fold_config.training.evaluate_test is False, it is never read as
            # a test split; reusing the held-out fold keeps official test data
            # unopened during all development decisions.
            "test": build_subset_loader(
                combined,
                valid_indices,
                batch_size=int(train_cfg.get("batch_size", 16)),
                shuffle=False,
                num_workers=int(train_cfg.get("num_workers", 0)),
                pin_memory=bool(train_cfg.get("pin_memory", True)),
                seed=fold_seed + 20_000,
            ),
        }

        seed_everything(fold_seed)
        summary = train_tsd_experiment(
            fold_config,
            loaders,
            feature_dims,
            fold_dir,
            device,
        )
        valid_npz = np.load(fold_dir / "valid_predictions.npz", allow_pickle=True)
        fold_prediction = valid_npz["prediction"].astype(np.float32)
        fold_target = valid_npz["target"].astype(np.float32)
        if len(fold_prediction) != len(valid_indices):
            raise RuntimeError(
                f"Fold {fold_index} prediction count mismatch: "
                f"{len(fold_prediction)} vs {len(valid_indices)}"
            )
        oof_prediction[valid_indices] = fold_prediction
        if not np.allclose(oof_target[valid_indices], fold_target, atol=1e-6):
            raise RuntimeError(f"Fold {fold_index} target order mismatch")

        checkpoint_path = fold_dir / "best.pt"
        checkpoint_records.append((fold_index, checkpoint_path, fold_config))
        fold_records.append(
            {
                "fold": fold_index,
                "seed": fold_seed,
                "best_epoch": summary["best_epoch"],
                "validation": summary["valid"],
                "checkpoint_selection": summary.get("checkpoint_selection", {}),
                "train_size": int(len(train_indices)),
                "valid_size": int(len(valid_indices)),
                "checkpoint": str(checkpoint_path.resolve()),
            }
        )
        fold_manifest.append(
            {
                "fold": fold_index,
                "seed": fold_seed,
                "train_indices": train_indices.tolist(),
                "valid_indices": valid_indices.tolist(),
                "train_groups": sorted({all_groups[i] for i in train_indices}),
                "valid_groups": sorted({all_groups[i] for i in valid_indices}),
            }
        )
        print(
            f"fold={fold_index} seed={fold_seed} "
            f"vMAE={summary['valid']['MAE']:.6f} "
            f"vAcc7={100 * summary['valid'].get('Acc7', 0.0):.3f}"
        )

    if np.isnan(oof_prediction).any():
        raise RuntimeError("OOF prediction array contains missing entries")

    oof_raw_metrics = regression_metrics(oof_prediction, oof_target)
    slope, intercept = _fit_affine_calibration(
        oof_prediction,
        oof_target,
        ridge=float(args.calibration_ridge),
    )
    oof_calibrated = _apply_calibration(oof_prediction, slope, intercept)
    oof_calibrated_metrics = regression_metrics(oof_calibrated, oof_target)
    calibration_gain = oof_raw_metrics["MAE"] - oof_calibrated_metrics["MAE"]
    classification_guard = bool(
        oof_calibrated_metrics.get("Acc7", 0.0)
        >= oof_raw_metrics.get("Acc7", 0.0) - 0.005
        and oof_calibrated_metrics.get("Acc2_posneg", 0.0)
        >= oof_raw_metrics.get("Acc2_posneg", 0.0) - 0.005
        and oof_calibrated_metrics.get("F1_posneg", 0.0)
        >= oof_raw_metrics.get("F1_posneg", 0.0) - 0.005
    )
    use_calibration = bool(
        slope > 0.0
        and calibration_gain >= float(args.calibration_min_gain)
        and classification_guard
    )

    np.savez_compressed(
        output_dir / "oof_predictions.npz",
        prediction=oof_prediction,
        calibrated_prediction=oof_calibrated,
        target=oof_target,
        ids=np.asarray(combined.ids, dtype=object),
        groups=np.asarray(all_groups, dtype=object),
    )
    write_json(fold_manifest, output_dir / "fold_manifest.json")
    write_json(fold_records, output_dir / "fold_metrics.json")

    result: dict[str, Any] = {
        "protocol": "grouped_train_valid_cv_ensemble",
        "base_seed": int(args.seed),
        "folds": int(args.folds),
        "data_sizes": {
            "train_valid": len(combined),
            "test": None,
            "groups": len(set(all_groups)),
        },
        "oof": {
            "raw": oof_raw_metrics,
            "calibrated": oof_calibrated_metrics,
        },
        "calibration": {
            "slope": slope,
            "intercept": intercept,
            "oof_MAE_gain": calibration_gain,
            "selected": use_calibration,
            "classification_guard_passed": classification_guard,
            "selection_rule": (
                f"OOF MAE gain >= {float(args.calibration_min_gain):.6f}, "
                "positive slope, and OOF Acc7/Acc2/F1 each decline by no "
                "more than 0.5 percentage points"
            ),
        },
        "test": {},
    }

    # Test is deliberately untouched until every fold and every OOF decision is frozen.
    if args.evaluate_test:
        # All folds, checkpoint choices, and OOF calibration are frozen above.
        # Only now is the official test split opened.
        test_dataset = build_test_dataset(config["data"])
        result["data_sizes"]["test"] = len(test_dataset)
        write_json(
            {
                "status": "development_frozen_before_test_open",
                "fold_metrics_sha": [
                    record["checkpoint_selection"] for record in fold_records
                ],
                "calibration_selected": use_calibration,
                "calibration_slope": slope,
                "calibration_intercept": intercept,
            },
            output_dir / "PRE_TEST_FREEZE.json",
        )
        fold_test_predictions: list[np.ndarray] = []
        test_target: np.ndarray | None = None
        test_ids: np.ndarray | None = None
        per_fold_test: list[dict[str, Any]] = []
        for fold_index, checkpoint_path, fold_config in checkpoint_records:
            test_loader = build_subset_loader(
                test_dataset,
                None,
                batch_size=int(train_cfg.get("batch_size", 16)),
                shuffle=False,
                num_workers=int(train_cfg.get("num_workers", 0)),
                pin_memory=bool(train_cfg.get("pin_memory", True)),
                seed=int(args.seed) + 1009 * fold_index + 20_000,
            )
            model, objective = _load_model_for_fold(
                fold_config,
                feature_dims,
                checkpoint_path,
                device,
            )
            metrics, arrays = evaluate_tsd_loader(model, objective, test_loader, device)
            prediction = arrays["prediction"].astype(np.float32)
            current_target = arrays["target"].astype(np.float32)
            current_ids = arrays["ids"]
            if test_target is None:
                test_target = current_target
                test_ids = current_ids
            else:
                if not np.allclose(test_target, current_target, atol=1e-6):
                    raise RuntimeError("Test target order differs across folds")
                if not np.array_equal(test_ids, current_ids):
                    raise RuntimeError("Test ID order differs across folds")
            fold_test_predictions.append(prediction)
            per_fold_test.append({"fold": fold_index, "metrics": metrics})

        assert test_target is not None and test_ids is not None
        test_stack = np.stack(fold_test_predictions, axis=0)
        ensemble_prediction = test_stack.mean(axis=0)
        calibrated_prediction = _apply_calibration(
            ensemble_prediction,
            slope,
            intercept,
        )
        raw_test_metrics = regression_metrics(ensemble_prediction, test_target)
        calibrated_test_metrics = regression_metrics(calibrated_prediction, test_target)
        selected_prediction = calibrated_prediction if use_calibration else ensemble_prediction
        selected_test_metrics = (
            calibrated_test_metrics if use_calibration else raw_test_metrics
        )
        np.savez_compressed(
            output_dir / "test_ensemble_predictions.npz",
            prediction=ensemble_prediction,
            calibrated_prediction=calibrated_prediction,
            selected_prediction=selected_prediction,
            fold_predictions=test_stack,
            target=test_target,
            ids=test_ids,
        )
        result["test"] = {
            "raw_ensemble": raw_test_metrics,
            "calibrated_ensemble": calibrated_test_metrics,
            "selected": selected_test_metrics,
            "selected_mode": "calibrated" if use_calibration else "raw",
            "per_fold": per_fold_test,
        }

    write_json(result, output_dir / "metrics.json")

    if args.prune_checkpoints:
        for _, checkpoint_path, _ in checkpoint_records:
            if checkpoint_path.exists():
                checkpoint_path.unlink()

    print(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"Saved grouped CV ensemble to: {output_dir}")


if __name__ == "__main__":
    main()
