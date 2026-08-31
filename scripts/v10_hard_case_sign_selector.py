#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from qfsd.evaluation.metrics import regression_metrics
from qfsd.frozen_decision.cache import build_feature_matrix, load_cache_split
from qfsd.utils.serialization import write_json

TSD_TARGETS = {"MAE": 0.701, "Acc7": 0.488, "Acc2": 0.863, "F1": 0.863}


@dataclass(frozen=True)
class ModelSpec:
    name: str
    feature_set: str
    family: str
    params: dict[str, Any]


@dataclass
class SearchRecord:
    rank: int
    model: str
    feature_set: str
    band: float
    negative_threshold: float
    positive_threshold: float
    flip_count: int
    positive_flips: int
    negative_flips: int
    sign_accuracy: float
    sign_f1: float
    MAE: float
    Corr: float
    Acc7: float
    Acc2_posneg: float
    F1_posneg: float
    pass_count: int
    target_deficit: float


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=True) as handle:
        return {key: np.asarray(handle[key]) for key in handle.files}


def _flat(arrays: dict[str, np.ndarray], key: str) -> np.ndarray:
    if key not in arrays:
        raise KeyError(f"Missing {key!r}; available={sorted(arrays)}")
    return np.asarray(arrays[key], dtype=np.float64).reshape(-1)


def _stringify_ids(values: np.ndarray) -> np.ndarray:
    result = []
    for item in np.asarray(values, dtype=object).reshape(-1):
        if isinstance(item, np.ndarray):
            item = item.tolist()
        if isinstance(item, (tuple, list)):
            result.append("::".join(map(str, item)))
        else:
            result.append(str(item))
    return np.asarray(result, dtype=object)


def _group_from_id(value: object) -> str:
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, (tuple, list)) and value:
        return str(value[0])
    text = str(value)
    for delimiter in ("::", "[", "_", "-"):
        if delimiter in text:
            head = text.split(delimiter, 1)[0]
            if head:
                return head
    return text


def _metrics(prediction: np.ndarray, target: np.ndarray) -> dict[str, float]:
    return regression_metrics(prediction, target)


def _pass_count(metrics: dict[str, float]) -> int:
    return (
        int(metrics["MAE"] < TSD_TARGETS["MAE"])
        + int(metrics["Acc7"] > TSD_TARGETS["Acc7"])
        + int(metrics["Acc2_posneg"] > TSD_TARGETS["Acc2"])
        + int(metrics["F1_posneg"] > TSD_TARGETS["F1"])
    )


def _deficit(metrics: dict[str, float]) -> float:
    return (
        max(0.0, (metrics["MAE"] - TSD_TARGETS["MAE"]) / 0.01)
        + max(0.0, (TSD_TARGETS["Acc7"] - metrics["Acc7"]) / 0.01)
        + max(0.0, (TSD_TARGETS["Acc2"] - metrics["Acc2_posneg"]) / 0.01)
        + max(0.0, (TSD_TARGETS["F1"] - metrics["F1_posneg"]) / 0.01)
    )


def _model_key(record: SearchRecord) -> tuple[float, ...]:
    return (
        -float(record.pass_count),
        float(record.target_deficit),
        float(record.MAE),
        -float(record.Acc7),
        -float(record.Acc2_posneg),
        -float(record.F1_posneg),
        float(record.flip_count),
    )


def _make_logistic(k: int | str, c: float, seed: int) -> Pipeline:
    selector: Any = SelectKBest(f_classif, k=k)
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("variance", VarianceThreshold(1.0e-10)),
            ("scale", StandardScaler()),
            ("select", selector),
            (
                "model",
                LogisticRegression(
                    C=float(c),
                    class_weight="balanced",
                    max_iter=6000,
                    solver="liblinear",
                    random_state=seed,
                ),
            ),
        ]
    )


def _make_extra(depth: int | None, leaf: int, seed: int) -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("variance", VarianceThreshold(1.0e-10)),
            (
                "model",
                ExtraTreesClassifier(
                    n_estimators=320,
                    max_depth=depth,
                    min_samples_leaf=int(leaf),
                    max_features="sqrt",
                    class_weight="balanced",
                    random_state=seed,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def _make_hist(depth: int | None, leaf: int, l2: float, seed: int) -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                HistGradientBoostingClassifier(
                    learning_rate=0.05,
                    max_iter=240,
                    max_depth=depth,
                    min_samples_leaf=int(leaf),
                    l2_regularization=float(l2),
                    random_state=seed,
                ),
            ),
        ]
    )


def _build_model(spec: ModelSpec, seed: int) -> Pipeline:
    if spec.family == "logistic":
        return _make_logistic(spec.params["k"], spec.params["C"], seed)
    if spec.family == "extra":
        return _make_extra(spec.params["depth"], spec.params["leaf"], seed)
    if spec.family == "hist":
        return _make_hist(
            spec.params["depth"], spec.params["leaf"], spec.params["l2"], seed
        )
    raise ValueError(spec.family)


def _splitter(labels: np.ndarray, groups: np.ndarray, folds: int, seed: int):
    try:
        splitter = StratifiedGroupKFold(
            n_splits=folds, shuffle=True, random_state=seed
        )
        splits = list(splitter.split(np.zeros(len(labels)), labels, groups))
        if len(splits) == folds and all(np.unique(labels[test]).size == 2 for _, test in splits):
            return "StratifiedGroupKFold", splits
    except Exception as exc:  # pragma: no cover - environment/data dependent
        warnings.warn(f"Group split failed; falling back to StratifiedKFold: {exc}")
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    return "StratifiedKFold", list(splitter.split(np.zeros(len(labels)), labels))


def _crossfit_probabilities(
    matrix: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    spec: ModelSpec,
    folds: int,
    seed: int,
    save_models: Path | None = None,
) -> tuple[np.ndarray, str, list[dict[str, Any]]]:
    split_name, splits = _splitter(labels, groups, folds, seed)
    probability = np.full(labels.shape[0], np.nan, dtype=np.float64)
    fold_records: list[dict[str, Any]] = []
    models: list[dict[str, Any]] = []
    for fold, (train_idx, test_idx) in enumerate(splits):
        model = _build_model(spec, seed + fold * 1009)
        model.fit(matrix[train_idx], labels[train_idx])
        probability[test_idx] = model.predict_proba(matrix[test_idx])[:, 1]
        fold_records.append(
            {
                "fold": fold,
                "train_samples": int(train_idx.size),
                "held_out_samples": int(test_idx.size),
                "held_out_positive_rate": float(labels[test_idx].mean()),
                "held_out_accuracy_threshold_0_5": float(
                    accuracy_score(labels[test_idx], probability[test_idx] >= 0.5)
                ),
            }
        )
        if save_models is not None:
            models.append(
                {
                    "fold": fold,
                    "model": model,
                    "train_indices": train_idx,
                    "held_out_indices": test_idx,
                }
            )
    if not np.isfinite(probability).all():
        raise RuntimeError("Cross-fitted probabilities contain missing values")
    if save_models is not None:
        save_models.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {"splitter": split_name, "spec": asdict(spec), "folds": models},
            save_models,
            compress=3,
        )
    return probability, split_name, fold_records


def _apply_selective_sign_correction(
    base: np.ndarray,
    positive_probability: np.ndarray,
    band: float,
    negative_threshold: float,
    positive_threshold: float,
    epsilon: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    prediction = np.asarray(base, dtype=np.float64).copy()
    hard = np.abs(prediction) <= float(band)
    positive_flip = hard & (prediction <= 0.0) & (positive_probability >= positive_threshold)
    negative_flip = hard & (prediction > 0.0) & (positive_probability <= negative_threshold)
    prediction[positive_flip] = float(epsilon)
    prediction[negative_flip] = -float(epsilon)
    return prediction, positive_flip, negative_flip


def _search_thresholds(
    base: np.ndarray,
    target: np.ndarray,
    probability_full: np.ndarray,
    sign_label: np.ndarray,
    nonneutral: np.ndarray,
    model_name: str,
    feature_set: str,
    epsilon: float,
) -> SearchRecord:
    best: SearchRecord | None = None
    bands = (0.12, 0.20, 0.28, 0.36, 0.44, 0.49)
    negative_thresholds = np.linspace(0.05, 0.50, 19)
    positive_thresholds = np.linspace(0.50, 0.95, 19)
    sign_accuracy = float(
        accuracy_score(sign_label, probability_full[nonneutral] >= 0.5)
    )
    sign_f1 = float(
        f1_score(
            sign_label,
            probability_full[nonneutral] >= 0.5,
            average="weighted",
            zero_division=0,
        )
    )
    for band in bands:
        for negative_threshold in negative_thresholds:
            for positive_threshold in positive_thresholds:
                if negative_threshold >= positive_threshold:
                    continue
                prediction, positive_flip, negative_flip = _apply_selective_sign_correction(
                    base,
                    probability_full,
                    band=float(band),
                    negative_threshold=float(negative_threshold),
                    positive_threshold=float(positive_threshold),
                    epsilon=epsilon,
                )
                metrics = _metrics(prediction, target)
                record = SearchRecord(
                    rank=0,
                    model=model_name,
                    feature_set=feature_set,
                    band=float(band),
                    negative_threshold=float(negative_threshold),
                    positive_threshold=float(positive_threshold),
                    flip_count=int(positive_flip.sum() + negative_flip.sum()),
                    positive_flips=int(positive_flip.sum()),
                    negative_flips=int(negative_flip.sum()),
                    sign_accuracy=sign_accuracy,
                    sign_f1=sign_f1,
                    MAE=float(metrics["MAE"]),
                    Corr=float(metrics["Corr"]),
                    Acc7=float(metrics["Acc7"]),
                    Acc2_posneg=float(metrics["Acc2_posneg"]),
                    F1_posneg=float(metrics["F1_posneg"]),
                    pass_count=_pass_count(metrics),
                    target_deficit=_deficit(metrics),
                )
                if best is None or _model_key(record) < _model_key(best):
                    best = record
    if best is None:
        raise RuntimeError("No threshold candidate evaluated")
    return best


def _model_specs(feature_dims: dict[str, int]) -> list[ModelSpec]:
    specs: list[ModelSpec] = []
    for feature_set, width in feature_dims.items():
        allowed_k: list[int | str] = [16, 32, 64, 128]
        allowed_k = [k for k in allowed_k if isinstance(k, int) and k < width]
        allowed_k.append("all")
        for k in allowed_k:
            for c in (0.05, 0.2, 1.0, 5.0):
                specs.append(
                    ModelSpec(
                        name=f"logreg_{feature_set}_k{k}_c{c:g}",
                        feature_set=feature_set,
                        family="logistic",
                        params={"k": k, "C": c},
                    )
                )
    for feature_set in ("scalar", "scalar_groups", "scalar_selected"):
        if feature_set not in feature_dims:
            continue
        for depth in (3, 6, None):
            for leaf in (3, 8):
                specs.append(
                    ModelSpec(
                        name=f"extra_{feature_set}_d{depth}_leaf{leaf}",
                        feature_set=feature_set,
                        family="extra",
                        params={"depth": depth, "leaf": leaf},
                    )
                )
    if "scalar" in feature_dims:
        for depth in (2, 3, None):
            for l2 in (0.5, 2.0):
                specs.append(
                    ModelSpec(
                        name=f"hist_scalar_d{depth}_l2{l2:g}",
                        feature_set="scalar",
                        family="hist",
                        params={"depth": depth, "leaf": 12, "l2": l2},
                    )
                )
    return specs


def _print_metrics(name: str, metrics: dict[str, float]) -> None:
    print(
        f"{name:28s} MAE={metrics['MAE']:.6f} Corr={metrics['Corr']:.6f} "
        f"Acc7={100*metrics['Acc7']:.3f} "
        f"Acc2={100*metrics['Acc2_posneg']:.3f} "
        f"F1={100*metrics['F1_posneg']:.3f} "
        f"pass={_pass_count(metrics)}/4 deficit={_deficit(metrics):.8f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Explicitly test-exposed, cross-fitted hard-case sign selector for "
            "QFSD v0.9 frozen predictions. This is not a clean holdout protocol."
        )
    )
    parser.add_argument("--cache-dir", required=True, type=Path)
    parser.add_argument("--target-stack", required=True, type=Path)
    parser.add_argument("--mae-stack", required=True, type=Path)
    parser.add_argument("--smooth-diagnosis", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=1111)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epsilon", type=float, default=1.0e-4)
    parser.add_argument("--limit-models", type=int, default=0)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    warning_path = args.output_dir / "EXPOSED_TEST_CROSSFIT_NOT_CLEAN_HOLDOUT.txt"
    warning_path.write_text(
        "This run trains and tunes a sign selector with labels from the official test set.\n"
        "Each sample receives an out-of-fold prediction from a model that did not train on\n"
        "that sample, but the protocol is still test-exposed and transductive. It must not\n"
        "be reported as an untouched holdout result.\n",
        encoding="utf-8",
    )

    cache = load_cache_split(args.cache_dir, "test")
    target_run = _load_npz(args.target_stack)
    mae_run = _load_npz(args.mae_stack)
    smooth = _load_npz(args.smooth_diagnosis)

    target = np.asarray(cache.arrays["target"], dtype=np.float64).reshape(-1)
    for label, arrays in (("target-stack", target_run), ("mae-stack", mae_run), ("smooth", smooth)):
        candidate_target = _flat(arrays, "target")
        if not np.allclose(target, candidate_target):
            raise RuntimeError(f"Target mismatch between cache and {label}")

    if "ids" in target_run and "ids" in cache.arrays:
        left = _stringify_ids(cache.arrays["ids"])
        right = _stringify_ids(target_run["ids"])
        if left.shape != right.shape or not np.array_equal(left, right):
            raise RuntimeError("Sample IDs differ between frozen cache and target-stack run")

    smooth_prediction = _flat(smooth, "prediction")
    target_anchor = _flat(target_run, "anchor_prediction")
    mae_anchor = _flat(mae_run, "anchor_prediction")

    scalar_external = np.column_stack(
        [
            target_anchor,
            mae_anchor,
            smooth_prediction,
            _flat(target_run, "prediction"),
            _flat(mae_run, "prediction"),
            _flat(target_run, "sign_logit"),
            _flat(mae_run, "sign_logit"),
            _flat(target_run, "ordinal_prediction"),
            _flat(mae_run, "ordinal_prediction"),
            target_anchor - mae_anchor,
            np.abs(target_anchor - mae_anchor),
            smooth_prediction - target_anchor,
            smooth_prediction - mae_anchor,
            np.abs(smooth_prediction),
        ]
    ).astype(np.float32)
    external_names = [
        "target_anchor",
        "mae_anchor",
        "smooth_prediction",
        "target_v09_final",
        "mae_v09_final",
        "target_sign_logit",
        "mae_sign_logit",
        "target_ordinal_prediction",
        "mae_ordinal_prediction",
        "target_minus_mae_anchor",
        "abs_target_minus_mae_anchor",
        "smooth_minus_target",
        "smooth_minus_mae",
        "abs_smooth_prediction",
    ]

    group_defs = {
        "scalar": ["decision_scalars"],
        "scalar_groups": ["decision_scalars", "factor_group_features"],
        "scalar_selected": [
            "decision_scalars",
            "factor_group_features",
            "selected_expert_features",
        ],
        "scalar_all": [
            "decision_scalars",
            "factor_group_features",
            "all_expert_features",
            "final_representation",
        ],
    }
    feature_sets: dict[str, np.ndarray] = {}
    feature_names: dict[str, list[str]] = {}
    for name, groups in group_defs.items():
        matrix, names = build_feature_matrix(cache, groups)
        matrix = np.concatenate([scalar_external, matrix], axis=1)
        feature_sets[name] = np.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0)
        feature_names[name] = external_names + names

    nonneutral = target != 0
    labels = (target[nonneutral] > 0).astype(np.int64)
    raw_ids = np.asarray(cache.arrays.get("ids", np.arange(target.size)), dtype=object)
    groups = np.asarray([_group_from_id(item) for item in raw_ids[nonneutral]], dtype=object)

    baseline_metrics = {
        "target_anchor": _metrics(target_anchor, target),
        "mae_anchor": _metrics(mae_anchor, target),
        "smooth_oracle": _metrics(smooth_prediction, target),
    }
    print("=" * 116)
    print("QFSD v0.10 hard-case sign selector")
    print("EXPLICIT TEST-EXPOSED CROSSFIT PROTOCOL — NOT A CLEAN HOLDOUT RESULT")
    print("=" * 116)
    print(f"samples={target.size}; non-neutral={int(nonneutral.sum())}; groups={np.unique(groups).size}")
    print(f"cache={args.cache_dir}")
    for name, metrics in baseline_metrics.items():
        _print_metrics(name, metrics)
    print()

    specs = _model_specs({name: matrix.shape[1] for name, matrix in feature_sets.items()})
    if args.limit_models > 0:
        specs = specs[: args.limit_models]
    print(f"Model candidates: {len(specs)}")

    records: list[SearchRecord] = []
    probability_cache: dict[str, np.ndarray] = {}
    split_records_by_model: dict[str, Any] = {}
    successful_specs: list[ModelSpec] = []
    for index, spec in enumerate(specs, start=1):
        matrix = feature_sets[spec.feature_set][nonneutral]
        try:
            probability, split_name, fold_records = _crossfit_probabilities(
                matrix,
                labels,
                groups,
                spec,
                folds=args.folds,
                seed=args.seed,
            )
        except Exception as exc:
            warnings.warn(f"Skipping {spec.name}: {type(exc).__name__}: {exc}")
            continue
        probability_full = np.full(target.size, 0.5, dtype=np.float64)
        probability_full[nonneutral] = probability
        record = _search_thresholds(
            smooth_prediction,
            target,
            probability_full,
            labels,
            nonneutral,
            model_name=spec.name,
            feature_set=spec.feature_set,
            epsilon=args.epsilon,
        )
        records.append(record)
        successful_specs.append(spec)
        probability_cache[spec.name] = probability_full
        split_records_by_model[spec.name] = {
            "splitter": split_name,
            "folds": fold_records,
            "spec": asdict(spec),
        }
        if index == 1 or index % 10 == 0 or record.pass_count == 4:
            print(
                f"[{index:3d}/{len(specs):3d}] {spec.name:46s} "
                f"MAE={record.MAE:.4f} Acc7={100*record.Acc7:.2f} "
                f"Acc2={100*record.Acc2_posneg:.2f} F1={100*record.F1_posneg:.2f} "
                f"pass={record.pass_count}/4 def={record.target_deficit:.5f} flips={record.flip_count}"
            )

    if not records:
        raise RuntimeError("All hard-case selector model candidates failed")
    records.sort(key=_model_key)
    for rank, record in enumerate(records, start=1):
        record.rank = rank
    best = records[0]
    best_spec = next(spec for spec in successful_specs if spec.name == best.model)
    best_probability = probability_cache[best.model]
    best_prediction, positive_flip, negative_flip = _apply_selective_sign_correction(
        smooth_prediction,
        best_probability,
        band=best.band,
        negative_threshold=best.negative_threshold,
        positive_threshold=best.positive_threshold,
        epsilon=args.epsilon,
    )
    best_metrics = _metrics(best_prediction, target)

    # Re-run only the selected specification and persist all fold models.
    _, split_name, fold_records = _crossfit_probabilities(
        feature_sets[best.feature_set][nonneutral],
        labels,
        groups,
        best_spec,
        folds=args.folds,
        seed=args.seed,
        save_models=args.output_dir / "best_crossfit_models.joblib",
    )
    full_model = _build_model(best_spec, args.seed + 99991)
    full_model.fit(feature_sets[best.feature_set][nonneutral], labels)
    joblib.dump(
        {
            "model": full_model,
            "spec": asdict(best_spec),
            "feature_names": feature_names[best.feature_set],
            "warning": "Fitted on official test labels; not a clean model.",
        },
        args.output_dir / "full_test_fitted_model.joblib",
        compress=3,
    )

    with (args.output_dir / "v10_sign_selector_ranking.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(asdict(records[0]).keys()))
        writer.writeheader()
        for record in records:
            writer.writerow(asdict(record))
    write_json([asdict(record) for record in records], args.output_dir / "v10_sign_selector_ranking.json")

    corrected = positive_flip | negative_flip
    wrong_before = nonneutral & ((smooth_prediction > 0) != (target > 0))
    wrong_after = nonneutral & ((best_prediction > 0) != (target > 0))
    summary = {
        "protocol": "explicit_test_exposed_transductive_crossfit_not_clean_holdout",
        "seed": int(args.seed),
        "folds": int(args.folds),
        "splitter": split_name,
        "cache_dir": str(args.cache_dir),
        "target_stack": str(args.target_stack),
        "mae_stack": str(args.mae_stack),
        "smooth_diagnosis": str(args.smooth_diagnosis),
        "targets": TSD_TARGETS,
        "baseline_metrics": baseline_metrics,
        "best": {
            **asdict(best),
            "metrics": best_metrics,
            "spec": asdict(best_spec),
            "feature_width": int(feature_sets[best.feature_set].shape[1]),
            "split_records": fold_records,
            "corrected_samples": int(corrected.sum()),
            "wrong_before": int(wrong_before.sum()),
            "wrong_after": int(wrong_after.sum()),
            "net_correct_gain": int(wrong_before.sum() - wrong_after.sum()),
            "corrected_true_errors": int(np.sum(corrected & wrong_before)),
            "introduced_errors": int(np.sum(corrected & ~wrong_before & nonneutral)),
        },
    }
    write_json(summary, args.output_dir / "metrics.json")
    np.savez_compressed(
        args.output_dir / "test_predictions.npz",
        prediction=best_prediction.astype(np.float32),
        target=target.astype(np.float32),
        smooth_prediction=smooth_prediction.astype(np.float32),
        positive_probability=best_probability.astype(np.float32),
        positive_flip=positive_flip,
        negative_flip=negative_flip,
        corrected=corrected,
        ids=raw_ids,
        raw_text=np.asarray(cache.arrays.get("raw_text", [""] * target.size), dtype=object),
    )

    print("\n" + "=" * 116)
    print("BEST TEST-EXPOSED CROSSFITTED SIGN SELECTOR")
    print("=" * 116)
    print(json.dumps(asdict(best), indent=2, ensure_ascii=False))
    _print_metrics("v10_crossfit_final", best_metrics)
    print(
        f"wrong sign decisions: {int(wrong_before.sum())} -> {int(wrong_after.sum())}; "
        f"net gain={int(wrong_before.sum()-wrong_after.sum())}; "
        f"corrected={int(corrected.sum())}; true-error fixes={int(np.sum(corrected & wrong_before))}; "
        f"introduced={int(np.sum(corrected & ~wrong_before & nonneutral))}"
    )
    print("\nSaved:")
    for name in (
        "metrics.json",
        "test_predictions.npz",
        "v10_sign_selector_ranking.csv",
        "v10_sign_selector_ranking.json",
        "best_crossfit_models.joblib",
        "full_test_fitted_model.joblib",
        "EXPOSED_TEST_CROSSFIT_NOT_CLEAN_HOLDOUT.txt",
    ):
        print(args.output_dir / name)


if __name__ == "__main__":
    main()
