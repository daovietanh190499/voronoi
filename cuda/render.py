"""Transmittance accumulation (radfoam / NeRF density compositing)."""

from __future__ import annotations

from typing import Optional, Tuple

import torch


def accumulate(
    rgb: torch.Tensor,
    sigma: torch.Tensor,
    delta_t: torch.Tensor,
    T0: float = 1.0,
    white_bg: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Front-to-back compose along the last dim (steps).

    rgb:    (..., S, 3)
    sigma:  (..., S)
    delta_t:(..., S)
    returns rgba (..., 4), T_final (...,)
    """
    alpha = 1.0 - torch.exp(-sigma * delta_t.clamp_min(0.0))
    # transmittance
    one_m = (1.0 - alpha).clamp_min(1e-8)
    T = torch.cumprod(
        torch.cat(
            [
                torch.full_like(one_m[..., :1], float(T0)),
                one_m[..., :-1],
            ],
            dim=-1,
        ),
        dim=-1,
    )
    w = T * alpha
    rgb_acc = (w.unsqueeze(-1) * rgb).sum(dim=-2)
    opacity = 1.0 - T[..., -1] * one_m[..., -1]
    if white_bg:
        rgb_acc = rgb_acc + (1.0 - opacity).unsqueeze(-1)
    rgba = torch.cat([rgb_acc, opacity.unsqueeze(-1)], dim=-1)
    T_final = T0 * torch.prod(one_m, dim=-1)
    return rgba, T_final


def accumulate_scalar_steps(
    rgb_step: torch.Tensor,
    sigma_step: torch.Tensor,
    delta_t: float,
    T: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-step update: returns weight, new_T, contrib_rgb."""
    alpha = 1.0 - torch.exp(-sigma_step * max(delta_t, 0.0))
    weight = T * alpha
    contrib = weight.unsqueeze(-1) * rgb_step
    T_new = T * (1.0 - alpha)
    return weight, T_new, contrib
