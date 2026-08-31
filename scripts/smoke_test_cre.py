#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path

import torch

from qfsd.config import load_config
from qfsd.data import build_dataloaders
from qfsd.losses import QFSDObjective
from qfsd.models import QFSDModel
from qfsd.models.cre import CRE_EXPERT_NAMES


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    config = load_config(root / "configs" / "synthetic_cre_v08.yaml")
    loaders, metadata = build_dataloaders(config)
    batch = next(iter(loaders["train"]))
    model = QFSDModel(config, metadata["feature_dims"])
    objective = QFSDObjective(config)
    output = model(batch)
    losses = objective(output, batch)
    assert output.prediction.shape == batch.labels.shape
    assert set(output.expert_predictions) == set(CRE_EXPERT_NAMES)
    assert output.expert_weights is not None
    assert torch.allclose(
        output.expert_weights.sum(dim=1),
        torch.ones(batch.labels.shape[0]),
        atol=1.0e-6,
    )
    assert torch.isfinite(losses["total"])
    losses["total"].backward()
    assert any(
        parameter.grad is not None
        for parameter in model.hierarchical_experts.parameters()
    )
    print("QFSD v0.8 CRE smoke test passed")
    print("prediction shape:", tuple(output.prediction.shape))
    print("router shape:", tuple(output.expert_weights.shape))
    print("total loss:", float(losses["total"].detach()))


if __name__ == "__main__":
    main()
