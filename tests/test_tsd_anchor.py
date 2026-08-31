from __future__ import annotations

import torch

from qfsd.config import load_config
from qfsd.data import build_dataloaders
from qfsd.losses.tsd_objective import TSDObjective
from qfsd.models.tsd_anchor import PAIRS, SUBSPACE_NAMES, TSDAnchorModel


def _fixture():
    config = load_config("configs/tsd_anchor/synthetic.yaml")
    loaders, metadata = build_dataloaders(config)
    batch = next(iter(loaders["train"]))
    model = TSDAnchorModel(config, metadata["feature_dims"])
    return config, batch, model


def test_tsd_anchor_forward_shapes_and_roles() -> None:
    config, batch, model = _fixture()
    del config
    output = model(batch)
    assert output.prediction.shape == (batch.labels.shape[0], 1)
    assert output.final_representation.shape == (batch.labels.shape[0], 16)
    assert output.subspace_weights.shape == (batch.labels.shape[0], 9)
    assert torch.allclose(
        output.subspace_weights.sum(dim=1),
        torch.ones(batch.labels.shape[0]),
        atol=1.0e-6,
    )
    assert tuple(output.subspace_names) == SUBSPACE_NAMES
    assert set(output.raw_subspaces) == set(SUBSPACE_NAMES)
    assert all(not name.startswith("N_") for name in output.raw_subspaces)
    assert set(output.directional_pairs) == set(PAIRS)


def test_tsd_anchor_objective_is_finite_and_backward() -> None:
    config, batch, model = _fixture()
    objective = TSDObjective(config)
    output = model(batch)
    losses = objective(output, batch)
    assert set(losses) == {"total", "task", "com", "pair", "pri", "orth", "sup"}
    assert all(torch.isfinite(value) for value in losses.values())
    losses["total"].backward()
    assert any(parameter.grad is not None for parameter in model.factorizer.parameters())
    assert any(parameter.grad is not None for parameter in model.saca.parameters())
    assert any(parameter.grad is not None for parameter in model.supervisor.parameters())


def test_pairwise_encoder_is_shared_within_each_pair() -> None:
    _, _, model = _fixture()
    assert len(model.factorizer.pair_encoders) == 3
    assert set(model.factorizer.pair_encoders.keys()) == set(PAIRS)
