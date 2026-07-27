#!/usr/bin/env python3
"""Example: Voronoi với custom per-site params (không dùng layout radfoam SH+density).

Raytrace CUDA hiện kỳ vọng layout radfoam (SH + density). Ví dụ này minh họa
ParamLayout tùy chỉnh để gắn attribute riêng (albedo / roughness / …) vào mỗi site.

  cd /mnt/data/research
  PYTHONPATH=.:./voronoi_utils/cuda/_ext \\
    python voronoi_utils/example/custom_parameter/main.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from voronoi_utils.common.attrs import ParamLayout
from voronoi_utils.cuda import Voronoi, build_adjacency


def material_layout() -> ParamLayout:
    """albedo(3) + roughness(1) + metallic(1) + emission(3) = 8 floats/site."""
    return ParamLayout(
        total=8,
        slices={
            "albedo": (0, 3),
            "roughness": (3, 4),
            "metallic": (4, 5),
            "emission": (5, 8),
        },
    )


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n = 64
    layout = material_layout()

    xyz = torch.rand(n, 3, device=device)
    voronoi = Voronoi(
        xyz=xyz,
        layout=layout,
        sh_degree=0,  # unused by custom layout; kept for API compatibility
        device=device,
        named={
            "albedo": torch.rand(n, 3, device=device),
            "roughness": torch.rand(n, 1, device=device),
            "metallic": torch.zeros(n, 1, device=device),
            "emission": torch.zeros(n, 3, device=device),
        },
    )

    print(f"layout total={layout.total}  slices={list(layout.slices)}")
    print(f"params shape={tuple(voronoi.params.shape)}")
    print(
        f"albedo mean={voronoi.slice_params('albedo').mean().item():.3f}  "
        f"roughness mean={voronoi.slice_params('roughness').mean().item():.3f}"
    )

    # Topology vẫn dùng được bình thường với custom attrs
    adj = build_adjacency(voronoi, source="delaunay")
    print(f"adjacency nnz={adj.indices.numel()}")

    # Ghi đè một field
    voronoi.write("metallic", torch.full((n, 1), 0.8, device=device))
    print(f"metallic after write={voronoi.slice_params('metallic')[0].item():.2f}")


if __name__ == "__main__":
    main()
