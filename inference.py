from __future__ import annotations

from typing import Callable, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .geometry import (
    Dist,
    apply_group,
    barycenter_diag,
    fr_distance_squared,
    inverse_group,
    sample_group_params,
)


class DirectionScale(nn.Module):
    def __init__(self, modalities: Sequence[str], decay: float = 0.95, floor: float = 1e-8) -> None:
        super().__init__()
        names = tuple(modalities)
        self.pairs = tuple((s, t) for s in names for t in names if s != t)
        self.pair_to_idx = {pair: idx for idx, pair in enumerate(self.pairs)}
        self.decay = float(decay)
        self.floor = float(floor)
        self.register_buffer("scales", torch.ones(len(self.pairs), dtype=torch.float32))
        self.register_buffer("updates", torch.zeros(len(self.pairs), dtype=torch.long))

    def score_scale(
        self,
        pair: Tuple[str, str],
        squared_deviation: torch.Tensor,
        active: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        idx = self.pair_to_idx[tuple(pair)]
        vals = squared_deviation.detach().float()
        if active is not None:
            vals = vals[:, active]
        if self.training and vals.numel() > 0:
            med = vals.reshape(-1).median().clamp_min(self.floor)
            with torch.no_grad():
                if int(self.updates[idx]) == 0:
                    self.scales[idx].copy_(med)
                else:
                    self.scales[idx].mul_(self.decay).add_(med * (1.0 - self.decay))
                self.updates[idx].add_(1)
        return self.scales[idx].detach().clamp_min(self.floor)


def build_orbit_candidates(
    transporter: Callable[[Dist], Dist],
    source: Dist,
    num_candidates: int = 6,
    scale_std: float = 0.04,
    shift_std: float = 0.04,
    sigma_min: float = 1e-3,
    *,
    generator: Optional[torch.Generator] = None,
) -> Dist:
    b, d = source["mu"].shape
    k = max(1, int(num_candidates))
    scale, shift = sample_group_params(
        k,
        b,
        d,
        source["mu"].device,
        source["mu"].dtype,
        scale_std,
        shift_std,
        generator=generator,
    )
    expanded = {
        key: source[key].unsqueeze(0).expand(k, b, d).reshape(k * b, d)
        for key in ("mu", "sigma")
    }
    flat_scale = scale.reshape(k * b, d)
    flat_shift = shift.reshape(k * b, d)
    perturbed = apply_group(expanded, flat_scale, flat_shift, sigma_min)
    aligned = inverse_group(transporter(perturbed), flat_scale, flat_shift, sigma_min)
    return {key: aligned[key].reshape(k, b, d) for key in ("mu", "sigma")}


def candidate_scores(
    squared_deviation: torch.Tensor,
    score: torch.Tensor,
    gamma: float = 2.0,
    tau: float = 4.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    reliability = torch.exp(-float(gamma) * score.mean(dim=0)).clamp(0.0, 1.0)
    weights = F.softmax(-float(tau) * score, dim=0)
    dispersion = squared_deviation.mean(dim=0)
    return reliability, weights, dispersion


def infer_missing_distribution(
    transport: Callable[[str, str, Dist], Dist],
    source_dists: Mapping[str, Dist],
    source_names: Sequence[str],
    target: str,
    *,
    score_calibration: DirectionScale,
    num_orbit_candidates: int = 6,
    orbit_scale_std: float = 0.04,
    orbit_shift_std: float = 0.04,
    gamma: float = 2.0,
    tau: float = 4.0,
    sigma_min: float = 1e-3,
    generator: Optional[torch.Generator] = None,
) -> Tuple[Dist, torch.Tensor, dict]:
    sources = tuple(source_names)
    groups = [
        build_orbit_candidates(
            lambda dist, src=src: transport(src, target, dist),
            source_dists[src],
            num_orbit_candidates,
            orbit_scale_std,
            orbit_shift_std,
            sigma_min,
            generator=generator,
        )
        for src in sources
    ]
    candidates = {key: torch.cat([g[key] for g in groups], dim=0) for key in ("mu", "sigma")}
    ref = barycenter_diag(candidates, sigma_min=sigma_min)
    n_cand, b, d = candidates["mu"].shape
    flat_cand = {key: val.reshape(n_cand * b, d) for key, val in candidates.items()}
    flat_ref = {key: val.unsqueeze(0).expand(n_cand, b, d).reshape(n_cand * b, d) for key, val in ref.items()}
    sq_dev = fr_distance_squared(flat_cand, flat_ref, sigma_min).reshape(n_cand, b)

    parts = []
    offset = 0
    for src, grp in zip(sources, groups):
        cnt = grp["mu"].shape[0]
        seg = sq_dev[offset : offset + cnt]
        scale = score_calibration.score_scale((src, target), seg)
        parts.append(torch.log1p(seg.float() / scale))
        offset += cnt

    score = torch.cat(parts, dim=0)
    reliability, weights, dispersion = candidate_scores(sq_dev, score, gamma=gamma, tau=tau)
    estimate = barycenter_diag(candidates, weights=weights, sigma_min=sigma_min)
    return estimate, reliability, {
        "candidates": candidates,
        "dispersion": dispersion,
        "weights": weights,
        "reliability": reliability,
        "estimate": estimate,
    }
