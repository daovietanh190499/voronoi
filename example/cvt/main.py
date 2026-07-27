#!/usr/bin/env python3
"""Example: Voronoi + density grid đơn giản → tối ưu thành CVT (gCVT-3D).

  cd /mnt/data/research
  PYTHONPATH=.:./voronoi_utils/cuda/_ext \\
    python voronoi_utils/example/cvt/main.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from voronoi_utils.cuda import Voronoi, build_adjacency, optimize_gcvt3d


def make_blob_density(size: int, device: torch.device) -> torch.Tensor:
    """Density cao ở giữa khối [0,1]³, thấp ở biên."""
    coords = torch.linspace(0.0, 1.0, size, device=device)
    x, y, z = torch.meshgrid(coords, coords, coords, indexing="ij")
    r2 = (x - 0.5) ** 2 + (y - 0.5) ** 2 + (z - 0.5) ** 2
    return torch.exp(-r2 / (2 * 0.18**2)).float().clamp_min(1e-4)


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("gCVT-3D requires CUDA")

    device = torch.device("cuda")
    n_sites = 512
    grid = 64  # multiple of 32, >= 64
    # depth must be >= 1 (upstream default); depth=0 overflows seed buffer
    depth = 1
    max_iter = 50

    voronoi = Voronoi(
        xyz=torch.rand(n_sites, 3, device=device),
        sh_degree=0,
        device=device,
    )
    density = make_blob_density(grid, device)
    print(
        f"sites={n_sites}  grid={grid}^3  depth={depth}  "
        f"density mean={density.mean().item():.4f}"
    )

    result = optimize_gcvt3d(
        density,
        voronoi,
        depth=depth,
        max_iter=max_iter,
        return_labels=False,
        inplace=True,
    )
    print(
        f"CVT done: energy={result.energy:.4f}  "
        f"iters={result.num_iterations}  "
        f"elapsed={result.elapsed_ms:.1f}ms  "
        f"sites in [{voronoi.xyz.min().item():.3f}, {voronoi.xyz.max().item():.3f}]"
    )

    assert voronoi.adjacency is None
    adj = build_adjacency(voronoi, source="delaunay")
    print(f"rebuilt adjacency nnz={adj.indices.numel()}")


if __name__ == "__main__":
    main()
