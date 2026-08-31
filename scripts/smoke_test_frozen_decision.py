#!/usr/bin/env python3
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import torch

from qfsd.frozen_decision import (
    EXPERT_NAMES,
    load_frozen_decision_config,
    train_frozen_decision_experiment,
)


def _arrays(n: int, seed: int, width: int = 12) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    target = rng.uniform(-3.0, 3.0, size=(n, 1)).astype(np.float32)
    base = (target + rng.normal(0.0, 0.65, size=(n, 1))).astype(np.float32)
    arrays: dict[str, np.ndarray] = {
        "target": target,
        "base_prediction": base,
        "regression_prediction": base.copy(),
        "ordinal_prediction": base.copy(),
        "binary_logit": base.copy(),
        "language_base_prediction": base.copy(),
        "final_representation": rng.normal(size=(n, width)).astype(np.float32),
        "factor_weights": np.full((n, 9), 1.0 / 9.0, dtype=np.float32),
        "mbsa_weights": np.full((n, 3), 1.0 / 3.0, dtype=np.float32),
        "modality_trust": np.full((n, 3), 1.0 / 3.0, dtype=np.float32),
        "expert_weights": np.full((n, 7), 1.0 / 7.0, dtype=np.float32),
        "attractor_gate_A_to_L": np.full((n, 1), 0.4, dtype=np.float32),
        "attractor_gate_V_to_L": np.full((n, 1), 0.5, dtype=np.float32),
        "attractor_gate_expert_blend": np.full((n, 1), 0.5, dtype=np.float32),
        "ids": np.asarray([f"synthetic-{seed}-{i}" for i in range(n)], dtype=object),
        "raw_text": np.asarray(["synthetic"] * n, dtype=object),
    }
    for index, name in enumerate(EXPERT_NAMES):
        arrays[f"expert_prediction_{name}"] = (
            target + (0.18 + 0.025 * index) * rng.normal(size=(n, 1))
        ).astype(np.float32)
        arrays[f"expert_feature_{name}"] = rng.normal(size=(n, width)).astype(np.float32)
    for group in ("global", "pair", "private", "nuisance"):
        arrays[f"group_feature_{group}"] = rng.normal(size=(n, width)).astype(np.float32)
    return arrays


def main() -> None:
    project = Path(__file__).resolve().parents[1]
    config = load_frozen_decision_config(project / "configs/synthetic_fbdc_v09.yaml")
    config["training"]["epochs"] = 2
    config["training"]["early_stop_patience"] = 2

    with tempfile.TemporaryDirectory(prefix="qfsd_v09_smoke_") as temporary:
        root = Path(temporary)
        cache = root / "cache"
        cache.mkdir()
        for split, n, seed in (("train", 48, 1), ("valid", 16, 2), ("test", 18, 3)):
            np.savez_compressed(cache / f"{split}.npz", **_arrays(n, seed))
        (cache / "cache_manifest.json").write_text(
            json.dumps(
                {
                    "format": "qfsd_frozen_backbone_cache_v09",
                    "checkpoint": "synthetic.pt",
                    "checkpoint_sha256": "synthetic",
                    "splits": {},
                }
            ),
            encoding="utf-8",
        )
        run = root / "run"
        summary = train_frozen_decision_experiment(
            config=config,
            cache_dir=cache,
            run_dir=run,
            device=torch.device("cpu"),
        )
        assert summary["protocol"]["frozen_backbone"] is True
        assert np.isfinite(summary["test"]["MAE"])
        assert (run / "best.pt").is_file()
        assert (run / "metrics.json").is_file()
        assert (run / "test_predictions.npz").is_file()
    print("QFSD v0.9 frozen-backbone decision smoke test passed")


if __name__ == "__main__":
    main()
