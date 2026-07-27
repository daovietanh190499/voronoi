"""3D gCVT optimizer for voronoi_utils.

Runs the Parallel Banding Algorithm (PBA) based Centroidal Voronoi Tessellation
on a 3D density grid and updates site positions in a Voronoi object.

Ported from https://github.com/orzzzjq/gCentroidal-Voronoi-Tessellation
(MIT License, Zheng Jiaqi @NUSComputing, 2020).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

import torch

from voronoi_utils.cuda._ext import get_ext
from voronoi_utils.cuda.Voronoi import Voronoi


@dataclass
class GCVTResult:
    """Output of optimize_gcvt3d.

    Attributes
    ----------
    sites : (K, 3) float32 tensor — updated site world-space coordinates.
    sites_grid : (K, 3) int32 tensor — same sites in integer grid coords [0, S-1].
    labels : (S, S, S) int32 CUDA tensor — full Voronoi label volume, or None.
    energy : float — final CVT energy value (scaled).
    num_iterations : int — total Lloyd iterations executed.
    elapsed_ms : float — wall time of the CUDA pass only (ms).
    grid_size : int — grid side length S used.
    """

    sites: torch.Tensor
    sites_grid: torch.Tensor
    labels: Optional[torch.Tensor]
    energy: float
    num_iterations: int
    elapsed_ms: float
    grid_size: int


def optimize_gcvt3d(
    density: torch.Tensor,
    voronoi: Voronoi,
    *,
    depth: int = 1,
    max_iter: int = 200,
    grid_origin: Optional[torch.Tensor] = None,
    grid_spacing: Optional[float] = None,
    return_labels: bool = False,
    inplace: bool = False,
) -> GCVTResult:
    """Run 3D gCVT on a density volume, updating sites in a Voronoi object.

    Parameters
    ----------
    density : (S, S, S) float32 CUDA tensor, non-negative.
        S must be >= 64, < 1024, and a multiple of 32.
    voronoi : voronoi_utils.cuda.Voronoi — site container.
        voronoi.num_sites is used as the number of CVT seeds.
        voronoi.xyz (world-space) is ignored for seeding; the upstream CPU PRNG
        is always used to seed sites uniformly, matching the reference binary.
        After optimization, voronoi.xyz is updated if inplace=True.
    depth : int — multiscale depth. Must be >= 1 (upstream default is 1).
        depth=0 overflows the seed buffer (same quirk as the upstream binary).
        With 1M sites / 256³, depth=1 is the recommended setting.
    max_iter : int — max Lloyd iterations (convergence may stop earlier).
    grid_origin : (3,) float32 tensor — world-space min-corner of the grid.
        Defaults to zeros.
    grid_spacing : float — edge length of one voxel in world units.
        Defaults to 1.0 / (S - 1) so the grid spans [0, 1]³.
    return_labels : bool — whether to include the (S,S,S) int32 label volume in
        the result.  Adds ~64 MB transfer at 256³.
    inplace : bool — if True, write updated sites back to voronoi.xyz and clear
        voronoi.adjacency (topology must be rebuilt by the caller).

    Returns
    -------
    GCVTResult
    """
    # ---- Validate density ----
    if density.dim() == 4 and density.shape[0] == 1:
        density = density.squeeze(0)
    if density.dim() != 3:
        raise ValueError(f"density must be (S,S,S), got shape {tuple(density.shape)}")
    S = density.shape[0]
    if density.shape[1] != S or density.shape[2] != S:
        raise ValueError(f"density must be cubic, got {tuple(density.shape)}")
    if S < 64 or S % 32 != 0 or S >= 1024:
        raise ValueError(
            f"grid_size S={S} must be >= 64, < 1024, and a multiple of 32"
        )

    density = density.contiguous().to(torch.float32)
    if not density.is_cuda:
        density = density.cuda()

    n_points = voronoi.num_sites
    if n_points <= 0 or n_points >= S * S * S:
        raise ValueError(
            f"voronoi.num_sites={n_points} is invalid for grid_size={S}"
        )
    if depth < 1:
        raise ValueError(
            f"depth={depth} is invalid; use depth>=1 "
            "(depth=0 overflows the seed buffer, same as upstream gcvt3d)"
        )

    # ---- World-space mapping ----
    if grid_origin is None:
        origin = torch.zeros(3, dtype=torch.float32)
    else:
        origin = grid_origin.float().cpu()
    if grid_spacing is None:
        spacing = 1.0 / (S - 1) if S > 1 else 1.0
    else:
        spacing = float(grid_spacing)

    # ---- Call native kernel ----
    ext = get_ext()
    t0 = time.perf_counter()
    labels_d, sites_grid_t, energy, n_iter = ext.gcvt_run_full(
        density, n_points, depth, max_iter
    )
    torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1e3

    # ---- Convert grid coords to world space ----
    # sites_grid_t: (K, 3) int32, CPU
    sites_f = sites_grid_t.float() * spacing + origin.unsqueeze(0)

    # ---- Optionally write back to Voronoi ----
    if inplace:
        if sites_f.shape[0] != voronoi.num_sites:
            # Number of active sites may differ slightly after CVT (merges)
            voronoi.resize(sites_f.shape[0])
        voronoi.xyz = sites_f.to(voronoi.device)
        voronoi.adjacency = None  # topology is stale

    return GCVTResult(
        sites=sites_f,
        sites_grid=sites_grid_t,
        labels=labels_d if return_labels else None,
        energy=energy,
        num_iterations=n_iter,
        elapsed_ms=elapsed_ms,
        grid_size=S,
    )
