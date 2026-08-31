from __future__ import annotations

import math

import numpy as np
from sklearn.metrics import accuracy_score, f1_score


def _safe_corr(pred: np.ndarray, truth: np.ndarray) -> float:
    if pred.size < 2 or np.std(pred) < 1e-12 or np.std(truth) < 1e-12:
        return float("nan")
    return float(np.corrcoef(pred, truth)[0, 1])


def _acc_k(pred: np.ndarray, truth: np.ndarray, low: int, high: int) -> float:
    pred_i = np.clip(np.rint(pred), low, high)
    truth_i = np.clip(np.rint(truth), low, high)
    return float(np.mean(pred_i == truth_i))


def regression_metrics(
    prediction: np.ndarray,
    target: np.ndarray,
    label_min: float = -3.0,
    label_max: float = 3.0,
) -> dict[str, float]:
    pred = np.asarray(prediction, dtype=np.float64).reshape(-1)
    true = np.asarray(target, dtype=np.float64).reshape(-1)
    if pred.shape != true.shape:
        raise ValueError(f"Prediction/target shape mismatch: {pred.shape} vs {true.shape}")

    mae = float(np.mean(np.abs(pred - true)))
    mse = float(np.mean((pred - true) ** 2))
    corr = _safe_corr(pred, true)

    nonzero = true != 0
    if nonzero.any():
        posneg_true = true[nonzero] > 0
        posneg_pred = pred[nonzero] > 0
        acc2_posneg = float(accuracy_score(posneg_true, posneg_pred))
        f1_posneg = float(f1_score(posneg_true, posneg_pred, average="weighted", zero_division=0))
    else:
        acc2_posneg = float("nan")
        f1_posneg = float("nan")

    nonneg_true = true >= 0
    nonneg_pred = pred >= 0
    acc2_nonneg = float(accuracy_score(nonneg_true, nonneg_pred))
    f1_nonneg = float(f1_score(nonneg_true, nonneg_pred, average="weighted", zero_division=0))

    result = {
        "MAE": mae,
        "MSE": mse,
        "Corr": corr,
        "Acc2_posneg": acc2_posneg,
        "F1_posneg": f1_posneg,
        "Acc2_nonneg": acc2_nonneg,
        "F1_nonneg": f1_nonneg,
    }
    if label_min <= -3.0 and label_max >= 3.0:
        result["Acc7"] = _acc_k(pred, true, -3, 3)
    if label_min <= -2.0 and label_max >= 2.0:
        result["Acc5"] = _acc_k(pred, true, -2, 2)
    if label_min <= -1.0 and label_max >= 1.0:
        result["Acc3"] = _acc_k(pred, true, -1, 1)
    return result


def aggregate_seed_metrics(records: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    if not records:
        return {}
    keys = sorted(set().union(*(record.keys() for record in records)))
    output: dict[str, dict[str, float]] = {}
    for key in keys:
        values = np.asarray([r.get(key, math.nan) for r in records], dtype=np.float64)
        values = values[~np.isnan(values)]
        if values.size:
            output[key] = {
                "mean": float(values.mean()),
                "std": float(values.std(ddof=1)) if values.size > 1 else 0.0,
                "n": int(values.size),
            }
    return output
