from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import torch

from qfsd.config import load_config
from qfsd.data import build_dataloaders
from qfsd.losses import QFSDObjective
from qfsd.models import QFSDModel
from qfsd.models.lfhe import EXPERT_NAMES


ROOT = Path(__file__).resolve().parents[1]


def _config():
    config = deepcopy(load_config(ROOT / "configs" / "synthetic.yaml"))
    config["model"].update(
        {
            "prediction_mode": "hierarchical_experts",
            "enable_multitask_heads": True,
            "ordinal_blend": 0.10,
            "enable_mbsa": False,
            "enable_ngrf": False,
            "fusion_weight_mode": "content_only",
            "sai_parameter_sharing": "type",
            "use_factor_id_embeddings": True,
            "hierarchical_router_temperature": 0.75,
            "hierarchical_router_prior": [
                0.24,
                0.11,
                0.11,
                0.12,
                0.10,
                0.10,
                0.22,
            ],
        }
    )
    config["loss"].update(
        {
            "lambda_expert": 0.15,
            "lambda_expert_router": 0.05,
            "lambda_expert_balance": 0.01,
            "lambda_ord": 0.10,
            "lambda_bin": 0.05,
            "lambda_modality": 0.05,
        }
    )
    return config


def test_lfhe_forward_shapes_and_weights() -> None:
    config = _config()
    loaders, metadata = build_dataloaders(config)
    batch = next(iter(loaders["train"]))
    model = QFSDModel(config, metadata["feature_dims"])
    output = model(batch)

    assert output.prediction.shape == batch.labels.shape
    assert set(output.expert_predictions) == set(EXPERT_NAMES)
    assert output.expert_weights is not None
    assert output.expert_weights.shape == (batch.labels.shape[0], len(EXPERT_NAMES))
    assert torch.allclose(
        output.expert_weights.sum(dim=1),
        torch.ones(batch.labels.shape[0]),
        atol=1.0e-6,
    )
    assert set(output.attractor_gates) == {"A_to_L", "V_to_L", "expert_blend"}
    assert all(gate.shape == batch.labels.shape for gate in output.attractor_gates.values())


def test_lfhe_losses_are_active_and_backward() -> None:
    config = _config()
    loaders, metadata = build_dataloaders(config)
    batch = next(iter(loaders["train"]))
    model = QFSDModel(config, metadata["feature_dims"])
    objective = QFSDObjective(config)
    losses = objective(model(batch), batch)

    assert losses["expert"] > 0
    assert losses["expert_router"] >= 0
    assert losses["expert_balance"] >= 0
    assert torch.isfinite(losses["total"])
    losses["total"].backward()
    assert any(
        parameter.grad is not None
        for parameter in model.hierarchical_experts.parameters()
    )


def test_audio_to_language_branch_responds_to_audio() -> None:
    config = _config()
    loaders, metadata = build_dataloaders(config)
    batch = next(iter(loaders["train"]))
    model = QFSDModel(config, metadata["feature_dims"])
    model.eval()
    with torch.no_grad():
        base = model(batch).expert_predictions["audio_to_language"]
        perturbed = deepcopy(batch)
        perturbed.audio = perturbed.audio + 0.5
        shifted = model(perturbed).expert_predictions["audio_to_language"]
    assert (base - shifted).abs().mean() > 1.0e-7
