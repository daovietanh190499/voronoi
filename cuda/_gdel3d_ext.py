"""gDel3D API surface for Voronoi Delaunay.

Provides ``triangulate(points) -> tets (T,4) int64`` on the same device as
``points``.

Native GPU gDel3D (``_gdel3d_native``, ported to CUDA 13 / Thrust 3) is used.
A CPU Qhull path is kept only as opt-in fallback
(``VORONOI_GDEL3D_ALLOW_CPU_FALLBACK=1``).
"""

from __future__ import annotations

import os

import numpy as np
import torch

_WARNED = False


def triangulate(points: torch.Tensor) -> torch.Tensor:
    """Delaunay tetrahedralization.

    Args:
        points: (N, 3) float tensor (CPU or CUDA)
    Returns:
        tets: (T, 4) int64 on ``points.device``
    """
    if points.ndim != 2 or points.shape[-1] != 3:
        raise ValueError("points must have shape (N, 3)")

    # Native GPU gDel3D (CUDA 13 / Thrust 3 port). Required on CUDA tensors unless
    # VORONOI_GDEL3D_ALLOW_CPU_FALLBACK=1.
    global _WARNED
    try:
        from voronoi_utils.cuda import _gdel3d_native  # type: ignore

        pts = points.detach().float().contiguous()
        if not pts.is_cuda:
            pts = pts.cuda()
        tets = _gdel3d_native.triangulate(pts)
        return tets.to(device=points.device, dtype=torch.int64)
    except Exception as ex:
        if os.environ.get("VORONOI_GDEL3D_ALLOW_CPU_FALLBACK", "0") != "1":
            raise RuntimeError(
                f"native gDel3D failed ({ex}). Build it with "
                "voronoi_utils/cuda/_ext/gdel3d_native/build.sh or set "
                "VORONOI_GDEL3D_ALLOW_CPU_FALLBACK=1 for the Qhull CPU path."
            ) from ex
        if not _WARNED:
            print(f"[warn] native gDel3D unavailable ({ex}); using Qhull CPU fallback")
            _WARNED = True

    # gDel3D-compatible CPU path (Qhull) — not exposed as a separate backend
    from scipy.spatial import Delaunay

    pts_np = points.detach().float().cpu().numpy()
    tri = Delaunay(pts_np)
    tets = torch.from_numpy(tri.simplices.astype(np.int64)).to(points.device)
    return tets
