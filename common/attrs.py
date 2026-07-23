"""Flexible per-site parameter packing (radfoam-compatible by default)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F


def sh_num_bands(degree: int) -> int:
    return (degree + 1) * (degree + 1)


def sh_coeff_channels(degree: int, rgb_channels: int = 3) -> int:
    """Total SH coefficient floats per site (all bands including DC)."""
    return rgb_channels * sh_num_bands(degree)


def radfoam_attr_dim(sh_degree: int, rgb_channels: int = 3) -> int:
    """Packed attribute width: all SH RGB coeffs + density."""
    return sh_coeff_channels(sh_degree, rgb_channels) + 1


@dataclass
class ParamLayout:
    """Named slices into params (N, P).

    Default radfoam layout:
      [0 : 3]                 color_dc (SH0 RGB)
      [3 : 3*B]               higher SH RGB  (B = (1+d)^2)
      [3*B : 3*B+1]           density (activated)
    """

    total: int
    slices: Dict[str, Tuple[int, int]] = field(default_factory=dict)

    @staticmethod
    def radfoam(sh_degree: int, rgb_channels: int = 3) -> "ParamLayout":
        bands = sh_num_bands(sh_degree)
        dc = rgb_channels
        sh_rest = rgb_channels * (bands - 1)
        dens_i = dc + sh_rest
        return ParamLayout(
            total=dens_i + 1,
            slices={
                "dc": (0, dc),
                "sh": (dc, dens_i),
                "sh_all": (0, dens_i),
                "density": (dens_i, dens_i + 1),
            },
        )

    def slice_params(self, params: torch.Tensor, key: str) -> torch.Tensor:
        a, b = self.slices[key]
        return params[..., a:b]

    def write_params(
        self, params: torch.Tensor, key: str, value: torch.Tensor
    ) -> None:
        a, b = self.slices[key]
        params[..., a:b] = value


def softplus_density(
    density_logit: torch.Tensor, activation_scale: float = 1.0, beta: float = 10.0
) -> torch.Tensor:
    return activation_scale * F.softplus(density_logit, beta=beta)


def pack_radfoam_attrs(
    color_dc: torch.Tensor,
    color_sh: torch.Tensor,
    density_activated: torch.Tensor,
    attr_dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    """Pack [dc | sh_rest | density] like radfoam get_trace_data."""
    dens = density_activated
    if dens.ndim == 1:
        dens = dens.unsqueeze(-1)
    return torch.cat([color_dc, color_sh, dens], dim=-1).to(attr_dtype)
