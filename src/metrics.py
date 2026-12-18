"""Deterministic, marginal probabilistic, and joint fleet metrics for UDGCN."""
from __future__ import annotations

import math

import numpy as np
import torch
from scipy.stats import norm as _norm

SQRT_PI = math.sqrt(math.pi)
SQRT_2 = math.sqrt(2.0)
INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
Z90 = float(_norm.ppf(0.95))   # 1.6448536... (two-sided 90% PI)
Z95 = float(_norm.ppf(0.975))


def crps_gaussian_torch(
    y: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor
) -> torch.Tensor:
    """Element-wise closed-form Gaussian CRPS in PyTorch."""
    sigma = sigma.clamp_min(1e-8)
    z = (y - mu) / sigma
    cdf = 0.5 * (1.0 + torch.erf(z / SQRT_2))
    pdf = INV_SQRT_2PI * torch.exp(-0.5 * z * z)
    return sigma * (z * (2.0 * cdf - 1.0) + 2.0 * pdf - 1.0 / SQRT_PI)


@torch.no_grad()
def fit_calibration_scale(
    model: torch.nn.Module,
    val_loader,
    capacity: np.ndarray,
    device: torch.device,
    mode: str = "daylight",
    day_threshold_mw: float = 0.5,
    level: float = 0.90,
) -> float:
    """Fit post-hoc quantile calibration scale tau on validation split.

    Parameters
    ----------
    mode : {"daylight", "24h", "none"}
        - "daylight": Eq. (24) daylight-conditioned tau_day over active P > 0.5 MW
        - "24h": global 24-hour tau_24h over all timestamps
        - "none": returns 1.0 (uncalibrated)
    """
    if mode == "none":
        return 1.0

    model.eval()
    cap_d = torch.from_numpy(np.asarray(capacity, dtype=np.float64)).to(device)
    z_crit = Z90 if abs(level - 0.90) < 1e-9 else Z95
    ratios = []

    for x, y in val_loader:
        mu, u, d = model(x)
        mu = mu.clamp(0.0, 1.0)
        sigma = (d + (u * u).sum(dim=-1)).clamp_min(1e-12).sqrt()
        r = torch.abs(y - mu) / sigma
        if mode == "daylight":
            mask = (y.double() * cap_d[None, None, :]) > day_threshold_mw
            if mask.any():
                ratios.append(r[mask].cpu())
        elif mode == "24h":
            ratios.append(r.reshape(-1).cpu())
        else:
            raise ValueError(f"Unknown calibration mode: {mode}")

    if not ratios:
        return 1.0
    all_r = torch.cat(ratios).numpy()
    return float(np.quantile(all_r, level) / z_crit)
