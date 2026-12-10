from __future__ import annotations

from typing import Dict, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from .geometry import Dist
from .inference import DirectionScale, infer_missing_distribution
from .networks import GaussianHead, ReliabilityFusionHead, Transporter


class GCDIModel(nn.Module):
    def __init__(
        self,
        modalities: Sequence[str],
        backbone: Optional[nn.Module] = None,
        *,
        backbone_dim: int = 512,
        latent_dim: int = 128,
        feature_dim: int = 256,
        dropout: float = 0.25,
        sigma_min: float = 1e-3,
        num_orbit_candidates: int = 6,
        orbit_scale_std: float = 0.04,
        orbit_shift_std: float = 0.04,
        gamma: float = 2.0,
        tau: float = 4.0,
        ema_decay: float = 0.95,
    ) -> None:
        super().__init__()
        names = tuple(modalities)
        if len(names) < 2 or len(names) != len(set(names)):
            raise ValueError("At least two distinct modalities are required")

        if backbone is not None:
            backbone.requires_grad_(False)
            backbone.eval()

        self.modalities = names
        self.mod_to_idx = {name: idx for idx, name in enumerate(names)}
        self.backbone = backbone
        self.latent_dim = int(latent_dim)
        self.sigma_min = float(sigma_min)
        self.num_orbit_candidates = int(num_orbit_candidates)
        self.orbit_scale_std = float(orbit_scale_std)
        self.orbit_shift_std = float(orbit_shift_std)
        self.gamma = float(gamma)
        self.tau = float(tau)

        in_feat = int(getattr(backbone, "feature_dim", backbone_dim))
        self.feature_projection = nn.Sequential(
            nn.Linear(in_feat, feature_dim),
            nn.LayerNorm(feature_dim),
            nn.ReLU(inplace=True),
        )
        self.gaussian_heads = nn.ModuleDict(
            {name: GaussianHead(feature_dim, latent_dim, sigma_min) for name in names}
        )
        self.transporters = nn.ModuleDict(
            {
                self._pair_key(src, tgt): Transporter(
                    latent_dim,
                    hidden_dim=latent_dim * 2,
                    dropout=dropout,
                    sigma_min=sigma_min,
                )
                for src in names
                for tgt in names
                if src != tgt
            }
        )
        self.fusion = ReliabilityFusionHead(names, latent_dim, hidden_dim=256, dropout=dropout)
        self.score_calibration = DirectionScale(names, decay=ema_decay)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.backbone is not None:
            self.backbone.eval()
        return self

    def _pair_key(self, source: str, target: str) -> str:
        return f"{self.mod_to_idx[source]}_to_{self.mod_to_idx[target]}"

    def transport(self, source: str, target: str, dist: Dist) -> Dist:
        return self.transporters[self._pair_key(source, target)](dist)

    def encode_available(
        self,
        images: Mapping[str, torch.Tensor],
        available: torch.Tensor,
    ) -> Dict[str, Dist]:
        if self.backbone is None:
            raise RuntimeError("A pretrained 3D backbone module is required for image encoding")
        mask = available.bool()
        if not bool(mask.any(dim=1).all()):
            raise ValueError("Each sample must have at least one observed modality")
        batch = mask.shape[0]
        encoded: Dict[str, Dist] = {}
        for idx, name in enumerate(self.modalities):
            if not bool(mask[:, idx].any()):
                continue
            img = images[name]
            rows = mask[:, idx].to(img.device).nonzero(as_tuple=False).flatten()
            feat = self.feature_projection(self.backbone(img.index_select(0, rows)))
            vis = self.gaussian_heads[name](feat)
            encoded[name] = {
                "mu": vis["mu"].new_zeros(batch, self.latent_dim).index_copy(0, rows, vis["mu"]),
                "sigma": vis["sigma"].new_ones(batch, self.latent_dim).index_copy(0, rows, vis["sigma"]),
            }
        return encoded

    def infer_distributions(
        self,
        dists: Mapping[str, Dist],
        available: torch.Tensor,
        *,
        generator: Optional[torch.Generator] = None,
    ) -> Tuple[Dict[str, Dist], dict]:
        mask = available.bool()
        if not bool(mask.any(dim=1).all()):
            raise ValueError("Each sample must have at least one observed modality")
        batch = mask.shape[0]
        first_obs = next(name for idx, name in enumerate(self.modalities) if bool(mask[:, idx].any()))
        sample = dists[first_obs]["mu"]
        device, dtype = sample.device, sample.dtype
        mask = mask.to(device)

        sources: Dict[str, Dist] = {}
        for idx, name in enumerate(self.modalities):
            if bool(mask[:, idx].any()):
                rows = mask[:, idx].nonzero(as_tuple=False).flatten()
                mu = dists[name]["mu"].index_select(0, rows)
                sigma = dists[name]["sigma"].index_select(0, rows)
                sources[name] = {
                    "mu": sample.new_zeros(batch, self.latent_dim).index_copy(0, rows, mu),
                    "sigma": sample.new_ones(batch, self.latent_dim).index_copy(0, rows, sigma),
                }
            else:
                sources[name] = {
                    "mu": sample.new_zeros(batch, self.latent_dim),
                    "sigma": sample.new_ones(batch, self.latent_dim),
                }

        completed = {name: dict(d) for name, d in sources.items()}
        observed = {name: mask[:, idx] for idx, name in enumerate(self.modalities)}
        reliability = {name: observed[name].to(dtype) for name in self.modalities}

        for pattern in torch.unique(mask, dim=0):
            rows = (mask == pattern.unsqueeze(0)).all(dim=1).nonzero(as_tuple=False).flatten()
            src_names = tuple(name for idx, name in enumerate(self.modalities) if bool(pattern[idx]))
            obs_sources = {
                name: {k: v.index_select(0, rows) for k, v in sources[name].items()}
                for name in src_names
            }
            for idx, target in enumerate(self.modalities):
                if bool(pattern[idx]):
                    continue
                est, rel, _ = infer_missing_distribution(
                    self.transport,
                    obs_sources,
                    src_names,
                    target,
                    score_calibration=self.score_calibration,
                    num_orbit_candidates=self.num_orbit_candidates,
                    orbit_scale_std=self.orbit_scale_std,
                    orbit_shift_std=self.orbit_shift_std,
                    gamma=self.gamma,
                    tau=self.tau,
                    sigma_min=self.sigma_min,
                    generator=generator,
                )
                completed[target] = {
                    k: v.index_copy(0, rows, est[k].to(v.dtype))
                    for k, v in completed[target].items()
                }
                reliability[target] = reliability[target].index_copy(0, rows, rel.to(dtype))

        return completed, {
            "dists": completed,
            "reliability": reliability,
            "observed": observed,
        }

    def forward_from_distributions(
        self,
        dists: Mapping[str, Dist],
        available: torch.Tensor,
        *,
        generator: Optional[torch.Generator] = None,
    ) -> Tuple[torch.Tensor, dict]:
        completed, details = self.infer_distributions(dists, available, generator=generator)
        logits = self.fusion(completed, details["reliability"], details["observed"])
        return logits, details

    def forward(
        self,
        images: Mapping[str, torch.Tensor],
        available: torch.Tensor,
        *,
        generator: Optional[torch.Generator] = None,
    ) -> Tuple[torch.Tensor, dict]:
        dists = self.encode_available(images, available)
        return self.forward_from_distributions(dists, available, generator=generator)
