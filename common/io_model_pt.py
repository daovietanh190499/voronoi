"""Load radfoam model.pt into Voronoi-friendly tensors."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import torch
import torch.nn.functional as F

from .attrs import ParamLayout, pack_radfoam_attrs, softplus_density
from .types import AdjacencyCSR


@dataclass
class RadfoamCheckpoint:
    xyz: torch.Tensor
    density_logit: torch.Tensor
    color_dc: torch.Tensor
    color_sh: torch.Tensor
    adjacency: AdjacencyCSR
    sh_degree: int
    activation_scale: float = 1.0

    @property
    def num_sites(self) -> int:
        return int(self.xyz.shape[0])

    def attributes(
        self,
        attr_dtype: torch.dtype = torch.float16,
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        dens = softplus_density(self.density_logit, self.activation_scale)
        attrs = pack_radfoam_attrs(
            self.color_dc, self.color_sh, dens, attr_dtype=attr_dtype
        )
        if device is not None:
            attrs = attrs.to(device)
        return attrs

    def layout(self) -> ParamLayout:
        return ParamLayout.radfoam(self.sh_degree)


def infer_sh_degree(color_sh: torch.Tensor) -> int:
    """color_sh has shape (N, 3*((1+d)^2 - 1))."""
    rest = int(color_sh.shape[-1]) // 3
    # bands-1 = rest → bands = rest+1 = (1+d)^2
    bands = rest + 1
    # solve (1+d)^2 = bands
    for d in range(0, 5):
        if (1 + d) * (1 + d) == bands:
            return d
    raise ValueError(f"Cannot infer sh_degree from color_sh width {color_sh.shape[-1]}")


def load_radfoam_model_pt(
    path: Union[str, Path],
    device: Union[str, torch.device] = "cuda",
    activation_scale: float = 1.0,
) -> RadfoamCheckpoint:
    path = Path(path)
    data = torch.load(path, map_location="cpu", weights_only=False)
    xyz = data["xyz"].float()
    density = data["density"].float()
    if density.ndim == 1:
        density = density.unsqueeze(-1)
    color_dc = data["color_dc"].float()
    color_sh = data["color_sh"].float()
    sh_degree = infer_sh_degree(color_sh)

    adj_idx = data["adjacency"]
    adj_off = data["adjacency_offsets"]
    device = torch.device(device)
    ckpt = RadfoamCheckpoint(
        xyz=xyz.to(device),
        density_logit=density.to(device),
        color_dc=color_dc.to(device),
        color_sh=color_sh.to(device),
        adjacency=AdjacencyCSR(
            indices=adj_idx.to(device=device, dtype=torch.uint32),
            offsets=adj_off.to(device=device, dtype=torch.uint32),
        ),
        sh_degree=sh_degree,
        activation_scale=activation_scale,
    )
    return ckpt
