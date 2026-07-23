"""Build CSR adjacency (Python): Delaunay dual or kNN fallback."""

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
) -> AdjacencyCSR:
    source = source.lower()
    if source == "auto":
        if voronoi.adjacency is not None:
            return voronoi.adjacency
        try:
            return build_adjacency(voronoi, delaunay=delaunay, source="delaunay")
        except Exception:
            return build_adjacency(voronoi, source="knn", knn_k=knn_k)

    if source in ("model_pt", "cached", "existing"):
        if voronoi.adjacency is None:
            raise ValueError("voronoi.adjacency is None")
        return voronoi.adjacency

    if source == "delaunay":
        if delaunay is None:
            delaunay = delaunay_triangulation(voronoi)
        adj = adjacency_from_tets(delaunay.tets, voronoi.num_sites, voronoi.device)
        voronoi.adjacency = adj
        return adj

    if source == "knn":
        adj = knn_adjacency(voronoi.xyz, k=knn_k)
        voronoi.adjacency = adj
        return adj

    raise ValueError(f"Unknown source: {source}")


def adjacency_from_tets(
    tets: torch.Tensor, n_sites: int, device: torch.device
) -> AdjacencyCSR:
    """Undirected edges from tetrahedra → CSR (sorted unique neighbors)."""
    t = tets.to(device=device, dtype=torch.long)
    # 6 edges per tet
    edges = torch.cat(
        [
            t[:, [0, 1]],
            t[:, [0, 2]],
            t[:, [0, 3]],
            t[:, [1, 2]],
            t[:, [1, 3]],
            t[:, [2, 3]],
        ],
        dim=0,
    )
    a = torch.minimum(edges[:, 0], edges[:, 1])
    b = torch.maximum(edges[:, 0], edges[:, 1])
    undirected = torch.stack([a, b], dim=1)
    # unique
    undirected = torch.unique(undirected, dim=0)
    # both directions
    both = torch.cat([undirected, undirected.flip(1)], dim=0)
    both = both[both[:, 0].argsort()]
    # build CSR via counts
    counts = torch.bincount(both[:, 0], minlength=n_sites)
    offsets = torch.zeros(n_sites + 1, device=device, dtype=torch.uint32)
    offsets[1:] = torch.cumsum(counts, dim=0).to(torch.uint32)
    indices = both[:, 1].to(torch.uint32)
    return AdjacencyCSR(indices=indices, offsets=offsets)


def knn_adjacency(xyz: torch.Tensor, k: int = 16) -> AdjacencyCSR:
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
    return AdjacencyCSR(indices=nbrs.reshape(-1).to(torch.uint32), offsets=offsets)
