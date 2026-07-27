#!/usr/bin/env python3
"""Smoke tests for voronoi_utils CUDA path (no radfoam imports)."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))


def test_sh_render():
    from voronoi_utils.cuda.sh import eval_sh, sh_dimension
    from voronoi_utils.cuda.render import accumulate

    dirs = torch.nn.functional.normalize(torch.randn(32, 3), dim=-1)
    B = sh_dimension(3)
    coeffs = torch.randn(32, B * 3) * 0.05
    rgb = eval_sh(dirs, coeffs, degree=3)
    assert rgb.shape == (32, 3)
    rgb_s = rgb.unsqueeze(1).expand(-1, 4, -1)
    sigma = torch.ones(32, 4)
    dt = torch.ones(32, 4) * 0.1
    rgba, _ = accumulate(rgb_s, sigma, dt, white_bg=True)
    assert rgba.shape == (32, 4)
    print("[ok] sh + render")


def test_knn_and_gdel3d_delaunay():
    from voronoi_utils.cuda.Voronoi import Voronoi
    from voronoi_utils.cuda.delaunay_triangulation import delaunay_triangulation
    from voronoi_utils.cuda.build_adjacency import build_adjacency

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    xyz = torch.randn(64, 3, device=device)
    v = Voronoi(xyz, sh_degree=1, device=device)
    v.params = torch.randn(64, v.layout.total, device=device)
    d = delaunay_triangulation(v, backend="gdel3d")
    assert d.backend == "gdel3d"
    assert d.tets is not None and d.tets.ndim == 2 and d.tets.shape[1] == 4
    adj = build_adjacency(v, delaunay=d, source="delaunay")
    assert adj.num_sites == 64
    adj2 = build_adjacency(v, source="knn", knn_k=8)
    assert adj2.offsets.shape[0] == 65
    print("[ok] gdel3d delaunay + knn adj")


def test_cuda_backward():
    from voronoi_utils.cuda.Voronoi import Voronoi
    from voronoi_utils.cuda.build_adjacency import knn_adjacency
    from voronoi_utils.cuda.raytrace import raytrace

    if not torch.cuda.is_available():
        print("[skip] no CUDA for backward smoke")
        return
    device = torch.device("cuda")
    n = 128
    xyz = torch.randn(n, 3, device=device, requires_grad=True)
    params = torch.zeros(n, 4, device=device, requires_grad=True)
    params.data[:, -1] = 0.5
    v = Voronoi(xyz=xyz, params=params, sh_degree=0, device=device)
    v.adjacency = knn_adjacency(xyz.detach(), k=8)
    rays = torch.zeros(32, 6, device=device)
    rays[:, 3] = 1.0
    rays[:, :3] = xyz[:32].detach() + torch.tensor([-0.1, 0.0, 0.0], device=device)
    out = raytrace(v, rays, adjacency=v.adjacency, max_steps=64, white_bg=True)
    loss = out.rgba[..., :3].sum()
    loss.backward()
    assert params.grad is not None and params.grad.abs().sum().item() > 0
    pg = 0.0 if xyz.grad is None else xyz.grad.abs().sum().item()
    print(
        f"[ok] cuda backward attrs_grad={params.grad.abs().sum().item():.4f} "
        f"points_grad={pg:.4f}"
    )


def test_cuda_load_and_trace():
    from voronoi_utils.common.io_model_pt import load_radfoam_model_pt
    from voronoi_utils.cuda.Voronoi import Voronoi
    from voronoi_utils.cuda.raytrace import raytrace
    from voronoi_utils.cuda.delaunay_triangulation import delaunay_triangulation
    from voronoi_utils.cuda.build_adjacency import build_adjacency

    ckpt_path = REPO / "radfoam/output/bonsai_1k/model.pt"
    if not ckpt_path.exists():
        ckpt_path = REPO / "radfoam_data/checkpoints_v1/bonsai/model.pt"
    if not ckpt_path.exists():
        print("[skip] no checkpoint for cuda trace smoke")
        return
    if not torch.cuda.is_available():
        print("[skip] no CUDA for cuda trace smoke")
        return
    device = torch.device("cuda")
    ckpt = load_radfoam_model_pt(ckpt_path, device=device)
    v = Voronoi.from_radfoam_checkpoint(ckpt)
    rays = torch.zeros(16, 6, device=device)
    rays[:, 3] = 1.0
    rays[:, :3] = v.xyz[:16] + torch.tensor([-0.05, 0, 0], device=device)
    out = raytrace(v, rays, adjacency=v.adjacency, max_steps=64, chunk_rays=16)
    assert out.rgba is not None and out.rgba.shape == (16, 4)
    print(f"[ok] cuda raytrace rgba mean={out.rgba[..., :3].mean().item():.4f}")

    tiny = Voronoi(torch.randn(32, 3, device=device), sh_degree=0)
    tiny.params = torch.zeros(32, tiny.layout.total, device=device)
    d = delaunay_triangulation(tiny, backend="gdel3d")
    print(f"[ok] delaunay backend=gdel3d → {d.backend}")
    adj = build_adjacency(tiny, delaunay=d, source="delaunay")
    assert adj.num_sites == 32


def test_no_radfoam_import():
    root = REPO / "voronoi_utils"
    files = [
        root / "cuda" / "raytrace.py",
        root / "cuda" / "delaunay_triangulation.py",
        root / "example" / "radfoam" / "scene.py",
        root / "example" / "radfoam" / "train.py",
        root / "common" / "starts.py",
        root / "common" / "colmap_data.py",
    ]
    for path in files:
        src = path.read_text()
        assert "import radfoam" not in src, path
        assert "radfoam_model" not in src, path
        assert "from data_loader" not in src, path
        assert "from configs" not in src, path
    print("[ok] core modules have no radfoam imports")


def main():
    test_sh_render()
    test_knn_and_gdel3d_delaunay()
    test_no_radfoam_import()
    test_cuda_load_and_trace()
    test_cuda_backward()
    print("ALL SMOKE OK")


if __name__ == "__main__":
    main()
