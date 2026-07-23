"""Delaunay triangulation — gDel3D only."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

from .Voronoi import Voronoi


@dataclass
class DelaunayResult:
    tets: Optional[torch.Tensor] = None
    tet_adjacency: Optional[torch.Tensor] = None
    permutation: Optional[torch.Tensor] = None
    triangulation: object = None
    backend: str = "gdel3d"


def delaunay_triangulation(
    voronoi: Voronoi,
    backend: str = "gdel3d",
    rebuild: bool = True,
) -> DelaunayResult:
    """Build Delaunay tetrahedralization via gDel3D API only.

    ``backend`` must be ``gdel3d`` (aliases ``gdel``, ``default`` accepted).
    SciPy is not a public backend; any CPU fallback lives inside ``_gdel3d_ext``.
    """
    del rebuild
    backend = backend.lower()
    if backend in ("scipy", "qhull", "radfoam", "cuda"):
        raise ValueError(
            f"backend={backend!r} is not supported. "
            "voronoi_utils uses gDel3D only (backend='gdel3d')."
        )
    if backend not in ("gdel3d", "gdel", "default", ""):
        raise ValueError(f"Unknown delaunay backend: {backend}")

    from .gdel3d_backend import gdel3d_triangulate

    return gdel3d_triangulate(voronoi)
