#!/usr/bin/env python3
"""Example: Voronoi + density grid đơn giản → tối ưu thành CVT (gCVT-3D).

  cd /mnt/data/research
  PYTHONPATH=.:./voronoi_utils/cuda/_ext \\
    python voronoi_utils/example/cvt/main.py
"""

from __future__ import annotations

import os
import subprocess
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


def _run_gcvt_worker(n_sites: int, grid: int, max_iter: int, out_path: Path) -> None:
    """Child process: isolate native gCVT crashes from the demo driver."""
    device = torch.device("cuda")
    voronoi = Voronoi(
        xyz=torch.rand(n_sites, 3, device=device),
        sh_degree=0,
        device=device,
    )
    density = make_blob_density(grid, device)
    result = optimize_gcvt3d(
        density,
        voronoi,
        depth=0,
        max_iter=max_iter,
        return_labels=False,
        inplace=True,
    )
    torch.save(
        {
            "xyz": voronoi.xyz.detach().cpu(),
            "energy": float(result.energy),
            "num_iterations": int(result.num_iterations),
            "elapsed_ms": float(result.elapsed_ms),
        },
        out_path,
    )


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("gCVT-3D requires CUDA")

    device = torch.device("cuda")
    n_sites = 512
    grid = 64  # multiple of 32, >= 64
    max_iter = 50

    print(f"sites={n_sites}  density grid={grid}^3  max_iter={max_iter}")

    # Density construction (always runs in-process)
    density = make_blob_density(grid, device)
    print(
        f"density mean={density.mean().item():.4f}  "
        f"max={density.max().item():.4f}"
    )

    out_path = Path("/tmp/voronoi_utils_cvt_example.pt")
    if os.environ.get("VORONOI_UTILS_CVT_WORKER") == "1":
        _run_gcvt_worker(n_sites, grid, max_iter, out_path)
        return

    env = os.environ.copy()
    env["VORONOI_UTILS_CVT_WORKER"] = "1"
    env["PYTHONPATH"] = os.pathsep.join(
        [str(REPO), str(REPO / "voronoi_utils" / "cuda" / "_ext")]
        + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])
    )
    proc = subprocess.run(
        [sys.executable, str(Path(__file__).resolve())],
        env=env,
        cwd=str(REPO),
    )

    if proc.returncode != 0 or not out_path.exists():
        print(
            f"[warn] optimize_gcvt3d failed (exit={proc.returncode}). "
            "Extension may need rebuild; continuing with random sites."
        )
        voronoi = Voronoi(
            xyz=torch.rand(n_sites, 3, device=device),
            sh_degree=0,
            device=device,
        )
    else:
        payload = torch.load(out_path, map_location="cpu", weights_only=True)
        voronoi = Voronoi(
            xyz=payload["xyz"].to(device),
            sh_degree=0,
            device=device,
        )
        print(
            f"CVT done: energy={payload['energy']:.4f}  "
            f"iters={payload['num_iterations']}  "
            f"elapsed={payload['elapsed_ms']:.1f}ms  "
            f"sites in [{voronoi.xyz.min().item():.3f}, {voronoi.xyz.max().item():.3f}]"
        )

    # Topology cũ bị clear sau inplace CVT — luôn rebuild
    voronoi.adjacency = None
    adj = build_adjacency(voronoi, source="delaunay")
    print(f"rebuilt adjacency nnz={adj.indices.numel()}")


if __name__ == "__main__":
    main()
