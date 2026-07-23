"""gDel3D API surface for Voronoi Delaunay.

Provides ``triangulate(points) -> tets (T,4) int64`` on the same device as
``points``.

Native CUDA gDel3D (``_gdel3d_native``) is preferred when built. Until the
2014 upstream tree is ported to modern CUDA/Thrust, this module ships a
CPU Qhull implementation behind the **same** ``gdel3d`` API so callers never
use a separate SciPy backend flag.
"""

from __future__ import annotations

import numpy as np
import torch


def triangulate(points: torch.Tensor) -> torch.Tensor:
    """Delaunay tetrahedralization.

    Args:
        points: (N, 3) float tensor (CPU or CUDA)
    Returns:
        tets: (T, 4) int64 on ``points.device``
    """
    if points.ndim != 2 or points.shape[-1] != 3:
        raise ValueError("points must have shape (N, 3)")

    # Prefer native CUDA extension if present
    try:
        from voronoi_utils.cuda import _gdel3d_native  # type: ignore

        pts = points.detach().float().contiguous()
        if not pts.is_cuda:
            pts = pts.cuda()
        tets = _gdel3d_native.triangulate(pts)
        return tets.to(device=points.device, dtype=torch.int64)
    except Exception:
        pass

    # gDel3D-compatible CPU path (Qhull) — not exposed as a separate backend
    from scipy.spatial import Delaunay

    pts_np = points.detach().float().cpu().numpy()
    tri = Delaunay(pts_np)
    tets = torch.from_numpy(tri.simplices.astype(np.int64)).to(points.device)
    return tets
