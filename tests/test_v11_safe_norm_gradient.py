from __future__ import annotations

import itertools

import torch

from qfsd.losses.structural import cross_covariance_penalty
from qfsd.models.ops import masked_center_normalize


def _assert_finite_grad(tensor: torch.Tensor) -> None:
    assert tensor.grad is not None
    assert bool(torch.isfinite(tensor.grad).all())


def test_masked_center_normalize_zero_variance_has_finite_gradient() -> None:
    x = torch.zeros(3, 12, 7, requires_grad=True)
    mask = torch.zeros(3, 12, dtype=torch.bool)
    mask[0, :1] = True
    mask[1, :5] = True
    mask[2, :] = True

    y = masked_center_normalize(x, mask)
    assert bool(torch.isfinite(y).all())
    y.square().sum().backward()
    _assert_finite_grad(x)


def test_masked_center_normalize_constant_channels_have_finite_gradient() -> None:
    base = torch.randn(4, 1, 9)
    x = base.repeat(1, 16, 1).requires_grad_(True)
    mask = torch.ones(4, 16, dtype=torch.bool)

    y = masked_center_normalize(x, mask)
    assert bool(torch.isfinite(y).all())
    (y.square().mean() + y.sum() * 0.0).backward()
    _assert_finite_grad(x)


def test_cross_covariance_zero_variance_factors_have_finite_gradient() -> None:
    batch, time, dim = 3, 24, 8
    mask = torch.zeros(batch, time, dtype=torch.bool)
    mask[0, :1] = True
    mask[1, :7] = True
    mask[2, :] = True

    factors = [torch.zeros(batch, time, dim, requires_grad=True) for _ in range(5)]
    loss = cross_covariance_penalty({"A": factors}, {"A": mask})
    assert bool(torch.isfinite(loss))
    loss.backward()
    for factor in factors:
        _assert_finite_grad(factor)


def test_cross_covariance_mixed_constant_random_factors_have_finite_gradient() -> None:
    batch, time, dim = 4, 31, 10
    mask = torch.zeros(batch, time, dtype=torch.bool)
    mask[0, :1] = True
    mask[1, :3] = True
    mask[2, :14] = True
    mask[3, :] = True

    factors = []
    for index in range(5):
        if index % 2 == 0:
            tensor = torch.zeros(batch, time, dim)
        else:
            tensor = torch.randn(batch, time, dim)
        factors.append(tensor.requires_grad_(True))

    loss = cross_covariance_penalty({"V": factors}, {"V": mask})
    assert bool(torch.isfinite(loss))
    loss.backward()
    for factor in factors:
        _assert_finite_grad(factor)
