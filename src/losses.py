"""Exact O(N R^2) multivariate Gaussian negative log-likelihood via Woodbury identity.

For Sigma_h = diag(d_h) + U_h U_h^T (d_h > 0):
    M_h = I_R + U_h^T D_h^{-1} U_h = L_h L_h^T
    e_h^T Sigma_h^{-1} e_h = sum(e_h^2 / d_h) - || L_h^{-1} (U_h^T D_h^{-1} e_h) ||_2^2
    log det(Sigma_h)       = sum(log d_h) + 2 * sum(log diag(L_h))
"""
from __future__ import annotations

import math

import torch


def gaussian_nll(
    y: torch.Tensor,
    mu: torch.Tensor,
    u: torch.Tensor,
    d: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Mean exact multivariate Gaussian NLL over batch and horizon.

    Parameters
    ----------
    y, mu : [B, H, N]
    u     : [B, H, N, R]
    d     : [B, H, N]  strictly positive diagonal variance
    """
    e = y - mu
    d = d.clamp_min(eps)
    dinv = 1.0 / d

    quad_d = (e * e * dinv).sum(dim=-1)                        # [B, H]
    ut_dinv_e = torch.einsum("bhni,bhn->bhi", u, e * dinv)     # [B, H, R]

    r = u.shape[-1]
    eye = torch.eye(r, device=u.device, dtype=u.dtype)
    m = eye + torch.einsum("bhni,bhn,bhnj->bhij", u, dinv, u)  # [B, H, R, R]

    chol = torch.linalg.cholesky(m)
    z = torch.linalg.solve_triangular(chol, ut_dinv_e.unsqueeze(-1), upper=False)
    z = z.squeeze(-1)
    quad = (quad_d - (z * z).sum(dim=-1)).clamp_min(eps)

    log_det_d = torch.log(d).sum(dim=-1)
    log_det_m = 2.0 * torch.log(torch.diagonal(chol, dim1=-2, dim2=-1)).sum(dim=-1)
    log_det = log_det_d + log_det_m

    n = y.shape[-1]
    nll = 0.5 * (quad + log_det + n * math.log(2.0 * math.pi))
    return nll.mean()
