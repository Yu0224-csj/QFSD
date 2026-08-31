from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import torch

from qfsd.config import load_config
from qfsd.data import build_dataloaders
from qfsd.losses import QFSDObjective
from qfsd.models import QFSDModel
from qfsd.models.cre import CRE_EXPERT_NAMES, CRE_RESIDUAL_NAMES


ROOT = Path(__file__).resolve().parents[1]


def _config():
    config = deepcopy(load_config(ROOT / "configs" / "synthetic.yaml"))
    config["model"].update(
        {
            "prediction_mode": "complementary_residual_experts",
            "enable_multitask_heads": True,
            "ordinal_blend": 0.10,
            "enable_mbsa": False,
            "enable_ngrf": False,
            "fusion_weight_mode": "content_only",
            "sai_parameter_sharing": "type",
            "use_factor_id_embeddings": True,
            "cre_num_heads": 4,
            "cre_ffn_dim": 32,
            "cre_top_k": 2,
            "cre_router_temperature": 0.35,
            "cre_router_context_scale": 0.2,
            "cre_residual_limit": 1.0,
            "cre_enabled_experts": list(CRE_EXPERT_NAMES),
        }
    )
    config["loss"].update(
        {
            "lambda_expert": 0.10,
            "lambda_expert_residual": 0.15,
            "lambda_expert_router": 0.08,
            "lambda_expert_router_ce": 0.10,
            "lambda_attractor_utility": 0.05,
            "lambda_expert_balance": 0.0,
            "lambda_expert_diversity": 0.001,
            "lambda_ord": 0.08,
            "lambda_bin": 0.05,
            "cre_router_target_temperature": 0.20,
            "cre_attractor_utility_temperature": 0.15,
        }
    )
    return config


def test_cre_forward_sparse_weights_and_candidates() -> None:
    config = _config()
    loaders, metadata = build_dataloaders(config)
    batch = next(iter(loaders["train"]))
    model = QFSDModel(config, metadata["feature_dims"])
    model.eval()
    output = model(batch)

    assert output.prediction.shape == batch.labels.shape
    assert set(output.expert_predictions) == set(CRE_EXPERT_NAMES)
    assert output.expert_weights is not None
    assert output.expert_router_logits is not None
    assert output.expert_weights.shape == (batch.labels.shape[0], len(CRE_EXPERT_NAMES))
    assert torch.allclose(
        output.expert_weights.sum(dim=1),
        torch.ones(batch.labels.shape[0]),
        atol=1.0e-6,
    )
    assert bool((output.expert_weights > 0).sum(dim=1).le(2).all())
    base = output.expert_predictions["language"]
    assert any(
        not torch.allclose(output.expert_predictions[name], base)
        for name in CRE_RESIDUAL_NAMES
    )


def test_cre_losses_are_active_and_backward() -> None:
    config = _config()
    loaders, metadata = build_dataloaders(config)
    batch = next(iter(loaders["train"]))
    model = QFSDModel(config, metadata["feature_dims"])
    objective = QFSDObjective(config)
    losses = objective(model(batch), batch)

    for key in (
        "expert",
        "expert_residual",
        "expert_router",
        "expert_router_ce",
        "attractor_utility",
        "expert_diversity",
    ):
        assert key in losses
        assert torch.isfinite(losses[key])
    assert losses["expert_residual"] > 0
    assert losses["expert_router_ce"] > 0
    losses["total"].backward()
    assert model.hierarchical_experts is not None
    assert any(
        parameter.grad is not None
        for parameter in model.hierarchical_experts.parameters()
    )


def test_cre_audio_candidate_responds_to_audio() -> None:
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


def test_cre_enabled_expert_mask_is_respected() -> None:
    config = _config()
    config["model"]["cre_enabled_experts"] = ["language", "pair"]
    config["model"]["cre_top_k"] = 2
    loaders, metadata = build_dataloaders(config)
    batch = next(iter(loaders["train"]))
    model = QFSDModel(config, metadata["feature_dims"])
    model.eval()
    output = model(batch)
    assert output.expert_weights is not None
    enabled_indices = {CRE_EXPERT_NAMES.index("language"), CRE_EXPERT_NAMES.index("pair")}
    for index in range(len(CRE_EXPERT_NAMES)):
        if index not in enabled_indices:
            assert torch.count_nonzero(output.expert_weights[:, index]) == 0
