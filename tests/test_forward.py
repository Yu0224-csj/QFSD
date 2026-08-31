from pathlib import Path

import torch

from qfsd.config import load_config
from qfsd.data import build_dataloaders
from qfsd.models import QFSDModel


ROOT = Path(__file__).resolve().parents[1]


def test_forward_shapes():
    config = load_config(ROOT / "configs" / "synthetic.yaml")
    loaders, metadata = build_dataloaders(config)
    batch = next(iter(loaders["train"]))
    model = QFSDModel(config, metadata["feature_dims"])
    output = model(batch, calibration_active=True)
    assert output.prediction.shape == batch.labels.shape
    assert output.factor_weights.shape == (batch.labels.shape[0], 9)
    assert output.mbsa_weights.shape == (batch.labels.shape[0], 3)
    assert set(output.trust) == {"L", "A", "V"}
    assert torch.allclose(output.factor_weights.sum(dim=1), torch.ones(batch.labels.shape[0]), atol=1e-5)
    assert torch.allclose(output.mbsa_weights.sum(dim=1), torch.ones(batch.labels.shape[0]), atol=1e-5)
