"""Ray start-cell helpers (unique-camera NN) — no radfoam."""

from __future__ import annotations

from typing import Optional

import torch


def nearest_sites(
    points: torch.Tensor,
    queries: torch.Tensor,
    chunk: int = 4096,
) -> torch.Tensor:
    """Nearest site index for each query (CUDA ext if available, else cdist)."""
    try:
        from voronoi_utils.cuda.raytrace import nearest_sites as cuda_nn

        return cuda_nn(points, queries).long()
    except Exception:
        return _nearest_sites_torch(points, queries, chunk=chunk)


def _nearest_sites_torch(
    points: torch.Tensor,
    queries: torch.Tensor,
    chunk: int = 4096,
) -> torch.Tensor:
    n = queries.shape[0]
    out = torch.empty(n, device=queries.device, dtype=torch.long)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        d = torch.cdist(queries[s:e], points)
        out[s:e] = d.argmin(dim=-1)
    return out


def starting_points_from_rays(
    points: torch.Tensor,
    aabb_tree=None,
    rays: Optional[torch.Tensor] = None,
    nn_fn=None,
) -> torch.Tensor:
    """Nearest site per ray via unique camera origins, then scatter."""
    del aabb_tree
    if rays is None:
        raise ValueError("rays is required")
    origins = rays[..., :3].reshape(-1, 3).contiguous()
    unique_cameras, inverse = torch.unique(origins, dim=0, return_inverse=True)
    if nn_fn is not None:
        nn_inds = nn_fn(points, unique_cameras).long()
    else:
        nn_inds = nearest_sites(points, unique_cameras)
    start = nn_inds[inverse].to(torch.uint32)
    return start.reshape(rays.shape[:-1])
