"""Build CSR adjacency — pure PyTorch / SciPy dual, no radfoam."""

from __future__ import annotations

from typing import Optional

import torch

from voronoi_utils.common.types import AdjacencyCSR

from .Voronoi import Voronoi
from .delaunay_triangulation import DelaunayResult, delaunay_triangulation


def build_adjacency(
    voronoi: Voronoi,
    delaunay: Optional[DelaunayResult] = None,
    source: str = "auto",
    knn_k: int = 16,
    backend: str = "gdel3d",
) -> AdjacencyCSR:
    """Build or fetch adjacency.

    source:
      - "auto": use voronoi.adjacency if set, else delaunay dual, else knn
      - "model_pt" / "cached": require voronoi.adjacency
      - "delaunay": build from DelaunayResult / run gDel3D triangulation
      - "knn": kNN CSR fallback
    """
    source = source.lower()
    if backend.lower() in ("scipy", "qhull", "radfoam", "cuda"):
        backend = "gdel3d"

    if source == "auto":
        if voronoi.adjacency is not None:
            return voronoi.adjacency
        try:
            return build_adjacency(
                voronoi, delaunay=delaunay, source="delaunay", backend=backend
            )
        except Exception:
            return build_adjacency(voronoi, source="knn", knn_k=knn_k)

    if source in ("model_pt", "cached", "existing"):
        if voronoi.adjacency is None:
            raise ValueError("voronoi.adjacency is None; load model.pt first")
        return voronoi.adjacency

    if source == "delaunay":
        if delaunay is None:
            delaunay = delaunay_triangulation(voronoi, backend=backend)
        tri = delaunay.triangulation
        if tri is not None and hasattr(tri, "point_adjacency"):
            adj = AdjacencyCSR(
                indices=tri.point_adjacency().to(torch.uint32),
                offsets=tri.point_adjacency_offsets().to(torch.uint32),
            )
        else:
            from voronoi_utils.python.build_adjacency import adjacency_from_tets

            if delaunay.tets is None:
                raise ValueError("DelaunayResult has no tets")
            adj = adjacency_from_tets(
                delaunay.tets, voronoi.num_sites, voronoi.device
            )
        voronoi.adjacency = adj
        return adj

    if source == "knn":
        return knn_adjacency(voronoi.xyz, k=knn_k)

    raise ValueError(f"Unknown adjacency source: {source}")


def knn_adjacency(xyz: torch.Tensor, k: int = 16) -> AdjacencyCSR:
    """Brute-force kNN CSR (exclude self)."""
    n = xyz.shape[0]
    k = min(k, max(n - 1, 1))
    chunk = min(2048, n)
    nbrs = torch.empty(n, k, device=xyz.device, dtype=torch.long)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        d = torch.cdist(xyz[s:e], xyz)
        for i, gi in enumerate(range(s, e)):
            d[i, gi] = float("inf")
        nbrs[s:e] = torch.topk(d, k, largest=False).indices
    offsets = torch.arange(
        0, n * k + 1, k, device=xyz.device, dtype=torch.int64
    ).to(torch.uint32)
    indices = nbrs.reshape(-1).to(torch.uint32)
    return AdjacencyCSR(indices=indices, offsets=offsets)
