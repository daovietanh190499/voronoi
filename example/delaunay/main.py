#!/usr/bin/env python3
"""Example: Voronoi → Delaunay dual (gDel3D) + tetrahedra / adjacency.

  cd /mnt/data/research
  PYTHONPATH=.:./voronoi_utils/cuda/_ext \\
    python voronoi_utils/example/delaunay/main.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from voronoi_utils.cuda import Voronoi, build_adjacency, delaunay_triangulation


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n = 128
    xyz = torch.rand(n, 3, device=device)

    voronoi = Voronoi(xyz=xyz, sh_degree=0, device=device)
    delaunay = delaunay_triangulation(voronoi, backend="gdel3d")

    tets = delaunay.tets
    assert tets is not None
    print(f"backend={delaunay.backend}  tets={tets.shape[0]}  (N={n})")
    print(f"tet vertex range=[{int(tets.min())}, {int(tets.max())}]")

    # Dual of Delaunay = Voronoi adjacency (CSR)
    adj = build_adjacency(voronoi, delaunay=delaunay, source="delaunay")
    degrees = adj.offsets[1:].to(torch.int64) - adj.offsets[:-1].to(torch.int64)
    print(
        f"dual CSR: nnz={adj.indices.numel()}  "
        f"avg degree={degrees.float().mean().item():.2f}"
    )

    # Handle from triangulation (same CSR)
    tri = delaunay.triangulation
    if tri is not None and hasattr(tri, "point_adjacency"):
        idx = tri.point_adjacency()
        off = tri.point_adjacency_offsets()
        print(f"triangulation.handle: indices={idx.shape} offsets={off.shape}")


if __name__ == "__main__":
    main()
