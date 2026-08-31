from __future__ import annotations

import torch


def _center_gram(gram: torch.Tensor) -> torch.Tensor:
    n = gram.shape[0]
    eye = torch.eye(n, device=gram.device, dtype=gram.dtype)
    ones = torch.ones((n, n), device=gram.device, dtype=gram.dtype) / float(n)
    h = eye - ones
    return h @ gram @ h


def _finite_zero(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    # Keep a valid autograd path while returning a float32 scalar.
    return (x.float().sum() + y.float().sum()) * 0.0


def linear_hsic(x: torch.Tensor, y: torch.Tensor, normalized: bool = True) -> torch.Tensor:
    """Linear HSIC evaluated in float32, even inside CUDA autocast.

    Normalized HSIC can become NaN in float16 when the Gram-energy
    denominator approaches zero: the historical 1e-12 clamp underflows in
    fp16.  Structural regularizers are small relative to the backbone cost,
    so computing them in fp32 is the numerically correct trade-off.
    """
    if x.ndim == 1:
        x = x.unsqueeze(1)
    if y.ndim == 1:
        y = y.unsqueeze(1)
    if x.shape[0] != y.shape[0]:
        raise ValueError(f"HSIC batch mismatch: {x.shape} vs {y.shape}")
    if x.shape[0] < 2:
        return _finite_zero(x, y)

    with torch.autocast(device_type=x.device.type, enabled=False):
        x32 = x.float()
        y32 = y.float()
        n = x32.shape[0]
        k = _center_gram(x32 @ x32.transpose(0, 1))
        l = _center_gram(y32 @ y32.transpose(0, 1))
        value = torch.trace(k @ l) / float((n - 1) ** 2)
        if not normalized:
            return value
        eps = torch.tensor(1.0e-12, device=x32.device, dtype=torch.float32)
        k_energy = torch.trace(k @ k).clamp_min(eps)
        l_energy = torch.trace(l @ l).clamp_min(eps)
        denom = torch.sqrt(k_energy * l_energy).clamp_min(eps)
        return value / denom


def _rbf_gram(x: torch.Tensor, sigma: float | None = None) -> torch.Tensor:
    dist2 = torch.cdist(x, x, p=2).square()
    if sigma is None:
        positive = dist2[dist2 > 0]
        if positive.numel() == 0:
            sigma_t = torch.tensor(1.0, device=x.device, dtype=x.dtype)
        else:
            sigma_t = torch.sqrt(torch.median(positive).detach()).clamp_min(1e-3)
    else:
        sigma_t = torch.tensor(float(sigma), device=x.device, dtype=x.dtype)
    return torch.exp(-dist2 / (2.0 * sigma_t.square()))


def rbf_hsic(
    x: torch.Tensor,
    y: torch.Tensor,
    sigma_x: float | None = None,
    sigma_y: float | None = None,
    normalized: bool = True,
) -> torch.Tensor:
    """RBF HSIC evaluated in float32, even inside CUDA autocast."""
    if x.ndim == 1:
        x = x.unsqueeze(1)
    if y.ndim == 1:
        y = y.unsqueeze(1)
    if x.shape[0] != y.shape[0]:
        raise ValueError(f"HSIC batch mismatch: {x.shape} vs {y.shape}")
    if x.shape[0] < 2:
        return _finite_zero(x, y)

    with torch.autocast(device_type=x.device.type, enabled=False):
        x32 = x.float()
        y32 = y.float()
        n = x32.shape[0]
        k = _center_gram(_rbf_gram(x32, sigma_x))
        l = _center_gram(_rbf_gram(y32, sigma_y))
        value = torch.trace(k @ l) / float((n - 1) ** 2)
        if not normalized:
            return value
        eps = torch.tensor(1.0e-12, device=x32.device, dtype=torch.float32)
        k_energy = torch.trace(k @ k).clamp_min(eps)
        l_energy = torch.trace(l @ l).clamp_min(eps)
        denom = torch.sqrt(k_energy * l_energy).clamp_min(eps)
        return value / denom
