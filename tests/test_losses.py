from pathlib import Path

import torch

from qfsd.config import load_config
from qfsd.data import build_dataloaders
from qfsd.losses import QFSDObjective
from qfsd.models import QFSDModel


ROOT = Path(__file__).resolve().parents[1]


def test_all_losses_are_finite():
    config = load_config(ROOT / "configs" / "synthetic.yaml")
    loaders, metadata = build_dataloaders(config)
    batch = next(iter(loaders["train"]))
    model = QFSDModel(config, metadata["feature_dims"])
    objective = QFSDObjective(config)
    losses = objective(model(batch), batch)
    required = {"total", "task", "com", "pair", "pri", "aff", "nui", "orth", "rec", "bal"}
    assert required.issubset(losses)
    assert all(torch.isfinite(value) for value in losses.values())
