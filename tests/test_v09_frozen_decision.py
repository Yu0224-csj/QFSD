from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from qfsd.frozen_decision import (
    FrozenBackboneDualDecisionHead,
    load_frozen_decision_config,
    train_frozen_decision_experiment,
)
from qfsd.models.lfhe import EXPERT_NAMES


def _model_config(**overrides):
    model = {
        "hidden_dim": 32,
        "bottleneck_dim": 16,
        "dropout": 0.0,
        "anchor_mode": "base",
        "use_expert_blend": False,
        "blend_limit": 0.2,
        "affine_scale_limit": 0.0,
        "affine_bias_limit": 0.0,
        "delta_limit": 0.15,
        "ordinal_limit": 0.25,
        "ordinal_scale": 0.4,
        "sign_scale": 0.15,
        "sign_bandwidth": 0.75,
        "prediction_bound": 0.0,
        "initial_gate_bias": -8.0,
    }
    model.update(overrides)
    return {"model": model}


def test_frozen_head_initializes_as_identity() -> None:
    torch.manual_seed(7)
    model = FrozenBackboneDualDecisionHead(24, 8, _model_config(ordinal_scale=0.0, sign_scale=0.0))
    model.eval()
    features = torch.randn(5, 24)
    base = torch.randn(5, 1)
    predictors = torch.randn(5, 8)
    output = model(features, base, predictors)
    assert torch.equal(output.prediction, base)
    assert torch.equal(output.anchor_prediction, base)
    assert torch.equal(output.correction, torch.zeros_like(base))


def test_fixed_stack_anchor_matches_recorded_formula() -> None:
    config = _model_config(
        anchor_mode="fixed_stack",
        fixed_stack_weights=[0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        fixed_stack_scale=1.25,
        fixed_stack_bias=-0.10,
        ordinal_scale=0.0,
        sign_scale=0.0,
    )
    model = FrozenBackboneDualDecisionHead(4, 8, config).eval()
    features = torch.zeros(3, 4)
    base = torch.tensor([[9.0], [8.0], [7.0]])
    predictors = torch.arange(24, dtype=torch.float32).reshape(3, 8)
    output = model(features, base, predictors)
    expected = 1.25 * predictors[:, 1:2] - 0.10
    assert torch.allclose(output.anchor_prediction, expected)
    assert torch.allclose(output.prediction, expected)


def _write_cache_split(path: Path, rows: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    target = rng.normal(size=(rows, 1)).astype(np.float32)
    base = (target + 0.30 * rng.normal(size=(rows, 1))).astype(np.float32)
    payload = {
        "target": target,
        "base_prediction": base,
        "regression_prediction": base.copy(),
        "ordinal_prediction": base.copy(),
        "binary_logit": base.copy(),
        "language_base_prediction": base.copy(),
        "final_representation": rng.normal(size=(rows, 8)).astype(np.float32),
        "factor_weights": np.full((rows, 9), 1 / 9, dtype=np.float32),
        "mbsa_weights": np.full((rows, 3), 1 / 3, dtype=np.float32),
        "modality_trust": np.full((rows, 3), 1 / 3, dtype=np.float32),
        "expert_weights": np.full((rows, 7), 1 / 7, dtype=np.float32),
        "attractor_gate_A_to_L": np.full((rows, 1), 0.3, dtype=np.float32),
        "attractor_gate_V_to_L": np.full((rows, 1), 0.4, dtype=np.float32),
        "attractor_gate_expert_blend": np.full((rows, 1), 0.5, dtype=np.float32),
        "group_feature_global": rng.normal(size=(rows, 8)).astype(np.float32),
        "group_feature_pair": rng.normal(size=(rows, 8)).astype(np.float32),
        "group_feature_private": rng.normal(size=(rows, 8)).astype(np.float32),
        "group_feature_nuisance": rng.normal(size=(rows, 8)).astype(np.float32),
        "ids": np.asarray([f"sample-{seed}-{i}" for i in range(rows)], dtype=object),
        "raw_text": np.asarray(["synthetic"] * rows, dtype=object),
    }
    for index, name in enumerate(EXPERT_NAMES):
        payload[f"expert_prediction_{name}"] = (
            target + (0.18 + 0.02 * index) * rng.normal(size=(rows, 1))
        ).astype(np.float32)
        payload[f"expert_feature_{name}"] = rng.normal(size=(rows, 8)).astype(np.float32)
    np.savez_compressed(path, **payload)


def test_frozen_decision_engine_smoke(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    cache.mkdir()
    _write_cache_split(cache / "train.npz", 48, 1)
    _write_cache_split(cache / "valid.npz", 16, 2)
    _write_cache_split(cache / "test.npz", 16, 3)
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

    config_path = Path(__file__).parents[1] / "configs/synthetic_fbdc_v09.yaml"
    config = load_frozen_decision_config(config_path)
    config["training"]["epochs"] = 2
    config["training"]["early_stop_patience"] = 2
    run = tmp_path / "run"
    summary = train_frozen_decision_experiment(
        config=config,
        cache_dir=cache,
        run_dir=run,
        device=torch.device("cpu"),
    )
    assert summary["protocol"]["frozen_backbone"] is True
    assert (run / "best.pt").is_file()
    assert (run / "metrics.json").is_file()
    assert (run / "test_predictions.npz").is_file()
    assert np.isfinite(summary["test"]["MAE"])


def test_all_v09_oracle_configs_resolve() -> None:
    root = Path(__file__).parents[1]
    config_dir = root / "configs/oracle_exposed_v09"
    paths = sorted(config_dir.glob("mosi_fbdc_*.yaml"))
    assert len(paths) == 7
    for path in paths:
        config = load_frozen_decision_config(path)
        assert config["training"]["protocol_mode"] == "test_oracle"
        assert config["cache"]["feature_groups"]


def test_final_prediction_boundary_and_sign_losses() -> None:
    from qfsd.frozen_decision.engine import (
        _rounded_interval_loss,
        _sign_margin_loss,
    )

    labels = torch.tensor([[-1.0], [1.0], [2.0]])
    inside = torch.tensor([[-1.1], [0.9], [2.2]])
    outside = torch.tensor([[0.2], [-0.1], [1.2]])
    assert float(_rounded_interval_loss(inside, labels, margin=0.03)) == 0.0
    assert float(_rounded_interval_loss(outside, labels, margin=0.03)) > 0.0
    assert float(_sign_margin_loss(inside, labels, margin=0.1)) == 0.0
    assert float(_sign_margin_loss(outside, labels, margin=0.1)) > 0.0
