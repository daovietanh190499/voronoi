#!/usr/bin/env python3
"""Example: tạo Voronoi đơn giản và CSR adjacency (Delaunay dual hoặc kNN).

  cd /mnt/data/research
  PYTHONPATH=.:./voronoi_utils/cuda/_ext \\
    python voronoi_utils/example/voronoi_csr/main.py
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
    n = 256
    xyz = torch.rand(n, 3, device=device)

    voronoi = Voronoi(xyz=xyz, sh_degree=0, device=device)
    print(f"sites={voronoi.num_sites}  params={voronoi.num_params}  device={device}")

    # Delaunay dual → CSR adjacency
    delaunay = delaunay_triangulation(voronoi)
    adj = build_adjacency(voronoi, delaunay=delaunay, source="delaunay")
    degrees = (adj.offsets[1:].to(torch.int64) - adj.offsets[:-1].to(torch.int64))
    print(
        f"[delaunay] nnz={adj.indices.numel()}  "
        f"deg mean={degrees.float().mean().item():.2f}  "
        f"min={int(degrees.min())} max={int(degrees.max())}"
    )

    # kNN fallback (fixed degree)
    adj_knn = build_adjacency(voronoi, source="knn", knn_k=12)
    print(f"[knn] nnz={adj_knn.indices.numel()}  k≈{adj_knn.indices.numel() // n}")

    # Cached on the Voronoi object
    assert voronoi.adjacency is not None
    print(f"voronoi.adjacency offsets shape={voronoi.adjacency.offsets.shape}")


if __name__ == "__main__":
    main()
