from __future__ import annotations

from pathlib import Path
from typing import Any


_ALLOWED_MODES = {"clean", "legacy_monitor", "test_oracle"}
_ALLOWED_SOURCES = {"validation", "test"}


def get_protocol(training_cfg: dict[str, Any]) -> dict[str, Any]:
    """Resolve the experiment protocol used by the training engines.

    clean:
        Test is evaluated only after validation-selected training.
    legacy_monitor:
        Test is evaluated every epoch for diagnostics, but checkpoint,
        scheduler, and early stopping remain validation-driven.
    test_oracle:
        Test is evaluated every epoch and may drive checkpoint selection,
        scheduler, and early stopping. This mode is deliberately labeled as
        exposed-test oracle development and is not a clean holdout protocol.
    """
    mode = str(training_cfg.get("protocol_mode", "clean")).lower()
    if mode not in _ALLOWED_MODES:
        raise ValueError(
            f"Unsupported training.protocol_mode={mode!r}; "
            f"expected one of {sorted(_ALLOWED_MODES)}"
        )

    if mode == "clean":
        selection_source = "validation"
        scheduler_source = "validation"
        monitor_test = False
    elif mode == "legacy_monitor":
        selection_source = "validation"
        scheduler_source = "validation"
        monitor_test = True
    else:
        selection_source = str(
            training_cfg.get("selection_source", "test")
        ).lower()
        scheduler_source = str(
            training_cfg.get("scheduler_source", selection_source)
        ).lower()
        monitor_test = True

    if selection_source not in _ALLOWED_SOURCES:
        raise ValueError(
            f"Unsupported training.selection_source={selection_source!r}; "
            f"expected one of {sorted(_ALLOWED_SOURCES)}"
        )
    if scheduler_source not in _ALLOWED_SOURCES:
        raise ValueError(
            f"Unsupported training.scheduler_source={scheduler_source!r}; "
            f"expected one of {sorted(_ALLOWED_SOURCES)}"
        )

    return {
        "mode": mode,
        "exposed": mode != "clean",
        "monitor_test_each_epoch": monitor_test,
        "selection_source": selection_source,
        "scheduler_source": scheduler_source,
    }


def selection_score(metrics: dict[str, float], training_cfg: dict[str, Any]) -> float:
    metric = str(training_cfg.get("selection_metric", "mae")).lower()
    if metric == "mae":
        return float(metrics["MAE"])
    if metric == "composite":
        weights = training_cfg.get("selection_weights", {})
        return (
            float(metrics["MAE"])
            - float(weights.get("acc7", 0.10)) * float(metrics.get("Acc7", 0.0))
            - float(weights.get("acc2", 0.05))
            * float(metrics.get("Acc2_posneg", 0.0))
            - float(weights.get("f1", 0.05))
            * float(metrics.get("F1_posneg", 0.0))
            - float(weights.get("corr", 0.02)) * float(metrics.get("Corr", 0.0))
        )
    if metric == "target_deficit":
        targets = training_cfg.get("selection_targets", {})
        required = {"mae", "acc7", "acc2", "f1"}
        missing = sorted(required.difference(targets))
        if missing:
            raise ValueError(
                "training.selection_metric=target_deficit requires "
                f"training.selection_targets keys {sorted(required)}; missing {missing}"
            )
        target_mae = float(targets["mae"])
        target_acc7 = float(targets["acc7"])
        target_acc2 = float(targets["acc2"])
        target_f1 = float(targets["f1"])
        values = {
            "mae": float(metrics["MAE"]),
            "acc7": float(metrics.get("Acc7", 0.0)),
            "acc2": float(metrics.get("Acc2_posneg", 0.0)),
            "f1": float(metrics.get("F1_posneg", 0.0)),
        }
        deficits = [
            max(values["mae"] - target_mae, 0.0) / max(target_mae, 1.0e-8),
            max(target_acc7 - values["acc7"], 0.0) / max(target_acc7, 1.0e-8),
            max(target_acc2 - values["acc2"], 0.0) / max(target_acc2, 1.0e-8),
            max(target_f1 - values["f1"], 0.0) / max(target_f1, 1.0e-8),
        ]
        passed = sum(deficit <= 0.0 for deficit in deficits)
        # Primary objective: pass more requested targets. Secondary objective:
        # minimize normalized distance to the remaining thresholds.
        return 0.10 * (4 - passed) + sum(deficits)
    raise ValueError(f"Unsupported training.selection_metric: {metric}")


def write_protocol_notice(run_dir: Path, protocol: dict[str, Any]) -> None:
    if not protocol["exposed"]:
        return
    notice = run_dir / "EXPOSED_TEST_PROTOCOL_NOT_FOR_CLEAN_COMPARISON.txt"
    notice.write_text(
        "\n".join(
            [
                "EXPOSED TEST PROTOCOL",
                "=====================",
                f"mode={protocol['mode']}",
                f"selection_source={protocol['selection_source']}",
                f"scheduler_source={protocol['scheduler_source']}",
                "",
                "The official test split is evaluated during model development.",
                "This run is an oracle/legacy-protocol diagnostic and is not a",
                "clean holdout result. It must not be presented as if the test",
                "split were untouched. Keep this notice with every exported run.",
                "",
            ]
        ),
        encoding="utf-8",
    )
