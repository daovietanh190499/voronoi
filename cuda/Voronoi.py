"""Voronoi site container (CUDA path) — flexible N and per-site params."""

from __future__ import annotations

from typing import Dict, Optional, Tuple, Union

import torch

from voronoi_utils.common.attrs import ParamLayout, radfoam_attr_dim
from voronoi_utils.common.types import AdjacencyCSR


class Voronoi:
    """Stores sites + flexible attribute matrix; topology lives outside."""

    def __init__(
        self,
        xyz: torch.Tensor,
        params: Optional[torch.Tensor] = None,
        layout: Optional[ParamLayout] = None,
        sh_degree: int = 3,
        device: Optional[torch.device] = None,
        named: Optional[Dict[str, torch.Tensor]] = None,
    ):
        if device is None:
            device = xyz.device
        self.device = torch.device(device)
        self.xyz = xyz.to(self.device).float().contiguous()
        self.sh_degree = int(sh_degree)

        if layout is None:
            layout = ParamLayout.radfoam(self.sh_degree)
        self.layout = layout

        if params is not None:
            self.params = params.to(self.device).contiguous()
        elif named is not None:
            self.params = torch.zeros(
                self.xyz.shape[0], layout.total, device=self.device
            )
            for k, v in named.items():
                self.write(k, v)
        else:
            self.params = torch.zeros(
                self.xyz.shape[0], layout.total, device=self.device
            )

        if self.params.shape[0] != self.xyz.shape[0]:
            raise ValueError("params N must match xyz N")
        if self.params.shape[1] != self.layout.total:
            # Allow oversize custom layouts
            if self.params.shape[1] < self.layout.total:
                raise ValueError(
                    f"params width {self.params.shape[1]} < layout {layout.total}"
                )

        self.adjacency: Optional[AdjacencyCSR] = None
        self.aabb_tree = None

    @property
    def num_sites(self) -> int:
        return int(self.xyz.shape[0])

    @property
    def num_params(self) -> int:
        return int(self.params.shape[1])

    def set_sites(self, xyz: torch.Tensor) -> None:
        if xyz.shape[0] != self.params.shape[0]:
            raise ValueError("resize sites with resize() when N changes")
        self.xyz = xyz.to(self.device).float().contiguous()

    def resize(self, n: int, fill: float = 0.0) -> None:
        old_n = self.num_sites
        new_xyz = torch.full(
            (n, 3), fill, device=self.device, dtype=torch.float32
        )
        new_params = torch.full(
            (n, self.params.shape[1]),
            fill,
            device=self.device,
            dtype=self.params.dtype,
        )
        m = min(old_n, n)
        new_xyz[:m] = self.xyz[:m]
        new_params[:m] = self.params[:m]
        self.xyz = new_xyz
        self.params = new_params
        self.adjacency = None
        self.aabb_tree = None

    def slice_params(self, key: str) -> torch.Tensor:
        return self.layout.slice_params(self.params, key)

    def write(self, key: str, value: torch.Tensor) -> None:
        value = value.to(self.params.device)
        if value.ndim == 1:
            value = value.unsqueeze(-1)
        self.layout.write_params(self.params, key, value)

    def attributes(self, attr_dtype: torch.dtype = torch.float16) -> torch.Tensor:
        return self.params.to(attr_dtype).contiguous()

    @classmethod
    def from_radfoam_checkpoint(cls, ckpt, attr_dtype: torch.dtype = torch.float16):
        layout = ckpt.layout()
        attrs = ckpt.attributes(attr_dtype=torch.float32)
        v = cls(
            xyz=ckpt.xyz,
            params=attrs,
            layout=layout,
            sh_degree=ckpt.sh_degree,
            device=ckpt.xyz.device,
        )
        v.adjacency = ckpt.adjacency
        return v
