"""Shared data layouts for CUDA and Python backends."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch


@dataclass
class AdjacencyCSR:
    """CSR neighbor lists (radfoam dual / knn / model.pt).

    neighbors of site i live in indices[offsets[i] : offsets[i+1]].
    """

    indices: torch.Tensor  # (2E,) uint32/long
    offsets: torch.Tensor  # (N+1,) uint32/long

    def to(self, device, dtype=None) -> "AdjacencyCSR":
        idx = self.indices.to(device=device)
        off = self.offsets.to(device=device)
        if dtype is not None:
            idx = idx.to(dtype)
            off = off.to(dtype)
        return AdjacencyCSR(indices=idx, offsets=off)

    @property
    def num_sites(self) -> int:
        return int(self.offsets.shape[0] - 1)

    def num_neighbors(self, i: int) -> int:
        return int(self.offsets[i + 1] - self.offsets[i])


@dataclass
class RayBatch:
    """Rays packed as (..., 6) = origin (3) | direction (3)."""

    rays: torch.Tensor  # (..., 6)
    start_idx: Optional[torch.Tensor] = None  # (...,) uint32 site start

    @property
    def origins(self) -> torch.Tensor:
        return self.rays[..., :3]

    @property
    def directions(self) -> torch.Tensor:
        return self.rays[..., 3:6]

    def flat(self) -> "RayBatch":
        r = self.rays.reshape(-1, 6)
        s = None if self.start_idx is None else self.start_idx.reshape(-1)
        return RayBatch(rays=r, start_idx=s)


@dataclass
class TraceResult:
    """Outputs from raytrace (+ optional composed RGBA)."""

    rgba: Optional[torch.Tensor] = None  # (..., 4)
    depth: Optional[torch.Tensor] = None
    num_intersections: Optional[torch.Tensor] = None
    contribution: Optional[torch.Tensor] = None
    # Optional per-step dumps (python path may fill these)
    t_enter: Optional[torch.Tensor] = None
    t_exit: Optional[torch.Tensor] = None
    site_ids: Optional[torch.Tensor] = None
