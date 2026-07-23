"""SH evaluation matching radfoam sh_utils.cuh (degree ≤ 3)."""

from __future__ import annotations

import torch

C0 = 0.28209479177387814
C1 = 0.4886025119029199
C2 = (
    1.0925484305920792,
    -1.0925484305920792,
    0.31539156525252005,
    -1.0925484305920792,
    0.5462742152960396,
)
C3 = (
    -0.5900435899266435,
    2.890611442640554,
    -0.4570457994644658,
    0.3731763325901154,
    -0.4570457994644658,
    1.445305721320277,
    -0.5900435899266435,
)


def sh_dimension(degree: int) -> int:
    return (degree + 1) * (degree + 1)


def sh_coefficients(dirs: torch.Tensor, degree: int = 3) -> torch.Tensor:
    """dirs (..., 3) → coeffs (..., B) with B=(degree+1)^2."""
    x, y, z = dirs[..., 0], dirs[..., 1], dirs[..., 2]
    bands = sh_dimension(degree)
    out = dirs.new_zeros(dirs.shape[:-1] + (bands,))
    out[..., 0] = C0
    if degree > 0:
        out[..., 1] = -C1 * y
        out[..., 2] = C1 * z
        out[..., 3] = -C1 * x
    if degree > 1:
        xx, yy, zz = x * x, y * y, z * z
        xy, yz, xz = x * y, y * z, x * z
        out[..., 4] = C2[0] * xy
        out[..., 5] = C2[1] * yz
        out[..., 6] = C2[2] * (2.0 * zz - xx - yy)
        out[..., 7] = C2[3] * xz
        out[..., 8] = C2[4] * (xx - yy)
    if degree > 2:
        xx, yy, zz = x * x, y * y, z * z
        out[..., 9] = C3[0] * y * (3.0 * xx - yy)
        out[..., 10] = C3[1] * x * y * z
        out[..., 11] = C3[2] * y * (4.0 * zz - xx - yy)
        out[..., 12] = C3[3] * z * (2.0 * zz - 3.0 * xx - 3.0 * yy)
        out[..., 13] = C3[4] * x * (4.0 * zz - xx - yy)
        out[..., 14] = C3[5] * z * (xx - yy)
        out[..., 15] = C3[6] * x * (xx - 3.0 * yy)
    return out


def eval_sh(
    dirs: torch.Tensor,
    coeffs: torch.Tensor,
    degree: int = 3,
    channels: int = 3,
) -> torch.Tensor:
    """Evaluate RGB (or multi-channel) SH.

    coeffs layout matches radfoam: interleaved RGB per band
      coeffs[..., 0:3] = SH0 rgb, coeffs[..., 3:6] = SH1 rgb, ...
    Shape: (..., channels * B) or (N, channels * B).
    """
    basis = sh_coefficients(dirs, degree)  # (..., B)
    B = basis.shape[-1]
    # reshape coeffs → (..., B, channels)
    lead = coeffs.shape[:-1]
    c = coeffs.reshape(*lead, B, channels)
    # rgb = 0.5 + sum_b basis[b] * c[b]
    rgb = 0.5 + (basis.unsqueeze(-1) * c).sum(dim=-2)
    return rgb.clamp_min(0.0)
