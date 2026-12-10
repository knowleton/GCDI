from __future__ import annotations

from typing import Dict, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .geometry import Dist, distribution_features


class GaussianHead(nn.Module):
    def __init__(self, feature_dim: int, latent_dim: int, sigma_min: float = 1e-3) -> None:
        super().__init__()
        self.mu = nn.Linear(feature_dim, latent_dim)
        self.raw_sigma = nn.Linear(feature_dim, latent_dim)
        self.sigma_min = float(sigma_min)

    def forward(self, feat: torch.Tensor) -> Dist:
        return {
            "mu": self.mu(feat),
            "sigma": F.softplus(self.raw_sigma(feat)) + self.sigma_min,
        }


class Transporter(nn.Module):
    def __init__(
        self,
        latent_dim: int,
        hidden_dim: Optional[int] = None,
        dropout: float = 0.25,
        sigma_min: float = 1e-3,
    ) -> None:
        super().__init__()
        h_dim = int(hidden_dim or latent_dim * 2)
        self.sigma_min = float(sigma_min)
        self.net = nn.Sequential(
            nn.Linear(latent_dim * 2, h_dim),
            nn.LayerNorm(h_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(h_dim, h_dim),
            nn.ReLU(inplace=True),
            nn.Linear(h_dim, latent_dim * 2),
        )

    def forward(self, dist: Dist) -> Dist:
        x = distribution_features(dist, sigma_min=self.sigma_min)
        delta_mu, delta_log_sigma = self.net(x).chunk(2, dim=-1)
        log_sigma = torch.log(dist["sigma"].clamp_min(self.sigma_min))
        return {
            "mu": dist["mu"] + delta_mu,
            "sigma": torch.exp(log_sigma + 0.5 * torch.tanh(delta_log_sigma)).clamp_min(self.sigma_min),
        }


class ReliabilityFusionHead(nn.Module):
    def __init__(
        self,
        modalities: Sequence[str],
        latent_dim: int,
        hidden_dim: int = 256,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.modalities = list(modalities)
        self.proj = nn.ModuleDict(
            {
                m: nn.Sequential(
                    nn.Linear(latent_dim * 2, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.ReLU(inplace=True),
                )
                for m in self.modalities
            }
        )
        in_dim = hidden_dim * len(self.modalities) + 2 * len(self.modalities)
        self.classifier = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 2),
        )

    def forward(
        self,
        dists: Dict[str, Dist],
        reliability: Dict[str, torch.Tensor],
        observed: Dict[str, torch.Tensor],
        use_reliability: bool = True,
    ) -> torch.Tensor:
        parts, aux = [], []
        for m in self.modalities:
            z = self.proj[m](distribution_features(dists[m]))
            r = reliability[m].unsqueeze(-1)
            if not use_reliability:
                r = torch.ones_like(r)
            parts.append(z * r)
            aux.append(r)
            aux.append(observed[m].float().unsqueeze(-1))
        return self.classifier(torch.cat(parts + aux, dim=-1))
