"""gDel3D-only Delaunay backend (no SciPy/radfoam public backends)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from .Voronoi import Voronoi
    from .delaunay_triangulation import DelaunayResult


def gdel3d_triangulate(voronoi: "Voronoi"):
    from .delaunay_triangulation import DelaunayResult
    from voronoi_utils.cuda import _gdel3d_ext

    pts = voronoi.xyz.detach().float().contiguous()
    tets = _gdel3d_ext.triangulate(pts)
    handle = _TetAdjacencyHandle(tets, voronoi.num_sites, voronoi.device)
    return DelaunayResult(
        tets=tets,
        tet_adjacency=None,
        permutation=torch.arange(
            voronoi.num_sites, device=voronoi.device, dtype=torch.long
        ),
        triangulation=handle,
        backend="gdel3d",
    )


class _TetAdjacencyHandle:
    def __init__(self, tets: torch.Tensor, n_sites: int, device: torch.device):
        from voronoi_utils.python.build_adjacency import adjacency_from_tets

        self._adj = adjacency_from_tets(tets, n_sites, device)

    def point_adjacency(self):
        return self._adj.indices

    def point_adjacency_offsets(self):
        return self._adj.offsets

    def permutation(self):
        n = self._adj.num_sites
        return torch.arange(n, device=self._adj.indices.device, dtype=torch.long)
