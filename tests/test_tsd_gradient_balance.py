from __future__ import annotations

import torch

from qfsd.losses.tsd_objective import TSDObjective


def _objective(mode: str) -> TSDObjective:
    return TSDObjective({"loss": {"tsd_orth_reduction": mode}})


def test_cov_fro_is_true_frobenius_sum() -> None:
    torch.manual_seed(7)
    left = torch.randn(2, 5, 4)
    right = torch.randn(2, 5, 4)
    mask = torch.ones(2, 5, dtype=torch.bool)

    mean_value = _objective("cov_mean")._cross_orthogonality(left, right, mask)
    fro_value = _objective("cov_fro")._cross_orthogonality(left, right, mask)

    assert torch.allclose(fro_value, mean_value * 16.0, rtol=1e-5, atol=1e-6)
