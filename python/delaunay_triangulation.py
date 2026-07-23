"""Delaunay via gDel3D API (delegates to cuda._gdel3d_ext)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

from .Voronoi import Voronoi


@dataclass
class DelaunayResult:
    tets: torch.Tensor
    tet_adjacency: Optional[torch.Tensor] = None
    permutation: Optional[torch.Tensor] = None
    simplices: Optional[object] = None
    backend: str = "gdel3d"


def delaunay_triangulation(
    voronoi: Voronoi,
    backend: str = "gdel3d",
    **_kwargs,
) -> DelaunayResult:
    backend = backend.lower()
    if backend in ("scipy", "qhull", "radfoam"):
        raise ValueError(
            f"backend={backend!r} unsupported — use backend='gdel3d' only."
        )
    from voronoi_utils.cuda import _gdel3d_ext

    tets = _gdel3d_ext.triangulate(voronoi.xyz)
    perm = torch.arange(voronoi.num_sites, device=voronoi.device, dtype=torch.long)
    return DelaunayResult(
        tets=tets,
        tet_adjacency=None,
        permutation=perm,
        simplices=None,
        backend="gdel3d",
    )
