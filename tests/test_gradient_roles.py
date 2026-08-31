from pathlib import Path

import torch

from qfsd.config import load_config
from qfsd.data import build_dataloaders
from qfsd.losses import QFSDObjective
from qfsd.models import QFSDModel


ROOT = Path(__file__).resolve().parents[1]


def _grad_norm(parameters):
    total = 0.0
    for parameter in parameters:
        if parameter.grad is not None:
            total += float(parameter.grad.detach().abs().sum())
    return total


def test_task_loss_does_not_update_nuisance_encoder_through_trust():
    config = load_config(ROOT / "configs" / "synthetic.yaml")
    loaders, metadata = build_dataloaders(config)
    batch = next(iter(loaders["train"]))
    model = QFSDModel(config, metadata["feature_dims"])
    output = model(batch, calibration_active=True)
    output.prediction.abs().mean().backward()
    for modality in ("L", "A", "V"):
        assert _grad_norm(model.factorizer.nuisance_encoders[modality].parameters()) == 0.0
    assert _grad_norm(model.factorizer.global_encoder.parameters()) > 0.0


def test_reconstruction_loss_updates_nuisance_encoder():
    config = load_config(ROOT / "configs" / "synthetic.yaml")
    loaders, metadata = build_dataloaders(config)
    batch = next(iter(loaders["train"]))
    model = QFSDModel(config, metadata["feature_dims"])
    objective = QFSDObjective(config)
    losses = objective(model(batch), batch)
    losses["rec"].backward()
    assert any(
        _grad_norm(model.factorizer.nuisance_encoders[m].parameters()) > 0.0
        for m in ("L", "A", "V")
    )
