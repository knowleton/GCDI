from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch

Dist = Dict[str, torch.Tensor]


def clamp_sigma(sigma: torch.Tensor, sigma_min: float = 1e-3) -> torch.Tensor:
    return torch.clamp(sigma, min=float(sigma_min))


def distribution_features(dist: Dist, sigma_min: float = 1e-3) -> torch.Tensor:
    return torch.cat([dist["mu"], torch.log(clamp_sigma(dist["sigma"], sigma_min))], dim=-1)


def fr_distance_squared(p: Dist, q: Dist, sigma_min: float = 1e-3) -> torch.Tensor:
    mu1, s1 = p["mu"], clamp_sigma(p["sigma"], sigma_min)
    mu2, s2 = q["mu"], clamp_sigma(q["sigma"], sigma_min)
    num = (mu1 - mu2).pow(2) + (s1 - s2).pow(2)
    den = 2.0 * s1 * s2
    arg = torch.clamp(1.0 + num / den, min=1.0 + 1e-6, max=1e6)
    comp = math.sqrt(2.0) * torch.acosh(arg)
    dist = torch.sqrt(comp.pow(2).sum(dim=-1) + 1e-8)
    return dist.pow(2)


def sample_group_params(
    k: int,
    batch_size: int,
    dim: int,
    device: torch.device,
    dtype: torch.dtype,
    scale_std: float,
    shift_std: float,
    *,
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    shape = (k, batch_size, dim)
    scale = torch.exp(torch.randn(shape, device=device, dtype=dtype, generator=generator) * float(scale_std))
    shift = torch.randn(shape, device=device, dtype=dtype, generator=generator) * float(shift_std)
    if k > 0:
        scale[0].fill_(1.0)
        shift[0].zero_()
    return scale, shift


def apply_group(dist: Dist, scale: torch.Tensor, shift: torch.Tensor, sigma_min: float = 1e-3) -> Dist:
    return {
        "mu": dist["mu"] * scale + shift,
        "sigma": clamp_sigma(dist["sigma"], sigma_min) * torch.abs(scale),
    }


def inverse_group(dist: Dist, scale: torch.Tensor, shift: torch.Tensor, sigma_min: float = 1e-3) -> Dist:
    scale = torch.where(torch.abs(scale) < 1e-6, torch.ones_like(scale), scale)
    return {
        "mu": (dist["mu"] - shift) / scale,
        "sigma": clamp_sigma(dist["sigma"], sigma_min) / torch.abs(scale),
    }


def barycenter_diag(
    candidates: Dist,
    weights: Optional[torch.Tensor] = None,
    sigma_min: float = 1e-3,
) -> Dist:
    mu = candidates["mu"]
    sigma = clamp_sigma(candidates["sigma"], sigma_min)
    if weights is None:
        w = torch.full(mu.shape[:2], 1.0 / float(mu.shape[0]), device=mu.device, dtype=mu.dtype)
    else:
        w = weights / torch.clamp(weights.sum(dim=0, keepdim=True), min=1e-8)
    w = w.unsqueeze(-1)
    center_mu = (w * mu).sum(dim=0)
    center_sigma = torch.exp((w * torch.log(sigma)).sum(dim=0))
    return {"mu": center_mu, "sigma": clamp_sigma(center_sigma, sigma_min)}
