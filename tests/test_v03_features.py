from copy import deepcopy
from pathlib import Path

import torch

from qfsd.config import load_config
from qfsd.data import build_dataloaders
from qfsd.losses import QFSDObjective
from qfsd.models import QFSDModel


ROOT = Path(__file__).resolve().parents[1]


def _config():
    config = load_config(ROOT / "configs" / "synthetic.yaml")
    config = deepcopy(config)
    config["model"].update(
        {
            "enable_multitask_heads": True,
            "prediction_mode": "language_residual",
            "ordinal_blend": 0.1,
            "enable_mbsa": True,
            "enable_ngrf": True,
            "fusion_weight_mode": "content_trust",
            "sai_parameter_sharing": "type",
            "use_factor_id_embeddings": True,
        }
    )
    config["loss"].update(
        {
            "lambda_ord": 0.1,
            "lambda_bin": 0.05,
            "lambda_group": 0.05,
            "lambda_modality": 0.05,
            "lambda_trust": 0.05,
        }
    )
    return config


def test_multitask_and_relative_trust_shapes():
    config = _config()
    loaders, metadata = build_dataloaders(config)
    batch = next(iter(loaders["train"]))
    model = QFSDModel(config, metadata["feature_dims"])
    output = model(batch, calibration_active=True)
    assert output.ordinal_logits is not None and output.ordinal_logits.shape[1] == 6
    assert output.binary_logit is not None and output.binary_logit.shape == batch.labels.shape
    trust = torch.cat([output.trust[m] for m in ("L", "A", "V")], dim=1)
    assert torch.allclose(trust.sum(dim=1), torch.ones(trust.shape[0]), atol=1e-5)
    assert set(output.group_predictions) == {"global", "pair", "private"}
    assert set(output.modality_predictions) == {"L", "A", "V"}


def test_supervised_trust_and_ordinal_losses_are_active():
    config = _config()
    loaders, metadata = build_dataloaders(config)
    batch = next(iter(loaders["train"]))
    model = QFSDModel(config, metadata["feature_dims"])
    objective = QFSDObjective(config)
    losses = objective(model(batch, calibration_active=True), batch)
    assert losses["ord"] > 0
    assert losses["bin"] > 0
    assert losses["trust"] >= 0
    assert torch.isfinite(losses["total"])


def test_mbsa_logit_bias_changes_output():
    config = _config()
    loaders, metadata = build_dataloaders(config)
    batch = next(iter(loaders["train"]))
    model = QFSDModel(config, metadata["feature_dims"])
    encoded, masks = model._encode(batch)
    factorized = model.factorizer(encoded, masks)
    uniform = torch.full((batch.labels.shape[0], 3), 1 / 3)
    skewed = torch.tensor([[0.8, 0.1, 0.1]]).expand(batch.labels.shape[0], -1)
    with torch.no_grad():
        out_uniform = model.sai(factorized.factors, factorized.masks, uniform)
        out_skewed = model.sai(factorized.factors, factorized.masks, skewed)
    difference = (out_uniform["P_A"] - out_skewed["P_A"]).abs().mean()
    assert difference > 1e-7
