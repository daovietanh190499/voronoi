#!/usr/bin/env python3
"""Self-benchmark voronoi_utils on a checkpoint (no radfoam imports).

Formerly compared against radfoam; now times / scores only voronoi_utils.
"""

from __future__ import annotations

import argparse
import os
import sys
from argparse import Namespace
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
sys.path.insert(0, str(REPO))


def psnr(a: torch.Tensor, b: torch.Tensor) -> float:
    mse = (a - b).pow(2).mean().clamp_min(1e-10)
    return float(10.0 * torch.log10(1.0 / mse))


def resolve_data_path(data_path: str, scene: str) -> str:
    for c in (REPO / data_path, REPO / "radfoam" / data_path):
        if (c / scene).exists():
            return str(c)
    return str(REPO / "radfoam" / data_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default="radfoam/output/bonsai_1k/model.pt")
    ap.add_argument("--config", type=str, default="radfoam/output/bonsai_1k/config.yaml")
    ap.add_argument("--n_reps", type=int, default=3)
    ap.add_argument("--max_psnr_views", type=int, default=2)
    ap.add_argument("--pytorch_rays", type=int, default=2048)
    args = ap.parse_args()

    device = torch.device("cuda")
    ckpt_path = Path(args.ckpt)
    if not ckpt_path.is_absolute():
        ckpt_path = (REPO / ckpt_path).resolve()
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = (REPO / config_path).resolve()

    from voronoi_utils.common.colmap_data import DataHandler
    from voronoi_utils.common.starts import starting_points_from_rays
    from voronoi_utils.common.io_model_pt import load_radfoam_model_pt
    from voronoi_utils.cuda.Voronoi import Voronoi as CudaVoronoi
    from voronoi_utils.cuda.raytrace import raytrace as cuda_raytrace
    from voronoi_utils.python.Voronoi import Voronoi as PyVoronoi
    from voronoi_utils.python.raytrace import raytrace as py_raytrace

    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    ds = cfg.get("downsample", [8])
    if isinstance(ds, int):
        ds = [ds]
    data_path = resolve_data_path(
        cfg.get("data_path", "data/mipnerf360"), cfg.get("scene", "bonsai")
    )
    handler = DataHandler(
        Namespace(
            dataset=cfg.get("dataset", "colmap"),
            data_path=data_path,
            scene=cfg.get("scene", "bonsai"),
            downsample=ds,
            downsample_iterations=cfg.get("downsample_iterations", [0]),
            patch_based=False,
        ),
        rays_per_batch=0,
        device=device,
    )
    handler.reload(split="test", downsample=min(ds))
    rays_all, rgbs_all = handler.rays, handler.rgbs

    ckpt = load_radfoam_model_pt(ckpt_path, device=device)
    voronoi = CudaVoronoi.from_radfoam_checkpoint(ckpt)

    for vi in range(min(args.max_psnr_views, rays_all.shape[0])):
        r = rays_all[vi].reshape(-1, 6)
        gt = rgbs_all[vi].reshape(-1, 3)
        start = starting_points_from_rays(voronoi.xyz, None, r).reshape(-1)
        out = cuda_raytrace(
            voronoi, r, adjacency=voronoi.adjacency, start_idx=start, max_steps=512
        )
        rgb = out.rgba[..., :3] + (1.0 - out.rgba[..., 3:4])
        print(f"[psnr view {vi}] vu_vs_gt={psnr(rgb, gt):.3f}")

    py_v = PyVoronoi.from_radfoam_checkpoint(ckpt)
    r_sub = rays_all[0].reshape(-1, 6)[: args.pytorch_rays].contiguous()
    start_sub = starting_points_from_rays(py_v.xyz, None, r_sub).reshape(-1)

    def time_engine(engine: str, reps: int = 5) -> float:
        py_raytrace(py_v, r_sub, engine=engine, start_idx=start_sub, max_steps=256)
        torch.cuda.synchronize()
        s = torch.cuda.Event(True)
        e = torch.cuda.Event(True)
        s.record()
        for _ in range(reps):
            py_raytrace(
                py_v, r_sub, engine=engine, start_idx=start_sub, max_steps=256
            )
        e.record()
        torch.cuda.synchronize()
        return reps / (s.elapsed_time(e) / 1000.0)

    fps = time_engine("pytorch", reps=args.n_reps)
    print(f"[python pytorch on {args.pytorch_rays} rays] {fps:.2f} iter/s")


if __name__ == "__main__":
    main()
