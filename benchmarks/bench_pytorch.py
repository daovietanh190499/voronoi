#!/usr/bin/env python3
"""PSNR + FPS for voronoi_utils pytorch path (no radfoam imports)."""

from __future__ import annotations

import argparse
import json
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))


def psnr(a: torch.Tensor, b: torch.Tensor) -> float:
    mse = (a - b).pow(2).mean().clamp_min(1e-10)
    return float(10.0 * torch.log10(1.0 / mse))


def time_ms(fn, warmup=1, reps=3) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(reps):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / max(reps, 1)


def resolve_data_path(data_path: str, scene: str) -> str:
    for c in (REPO / data_path, REPO / "radfoam" / data_path):
        if (c / scene).exists():
            return str(c)
    return str(REPO / "radfoam" / data_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="radfoam/output/bonsai_1k/model.pt")
    ap.add_argument("--config", default="radfoam/output/bonsai_1k/config.yaml")
    ap.add_argument("--views", default="0,1")
    ap.add_argument("--max-steps", type=int, default=512)
    ap.add_argument("--chunk", type=int, default=4096)
    ap.add_argument("--fps-rays", type=int, default=2048)
    ap.add_argument("--warmup", type=int, default=0)
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument(
        "--out",
        default=str(REPO / "documents/radfoam_main_output/bench_pytorch_vanilla"),
    )
    args = ap.parse_args()

    ckpt_path = Path(args.ckpt)
    if not ckpt_path.is_absolute():
        ckpt_path = (REPO / ckpt_path).resolve()
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = (REPO / config_path).resolve()
    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = (REPO / out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda")
    views = [int(x) for x in args.views.split(",") if x.strip()]

    from voronoi_utils.common.colmap_data import DataHandler
    from voronoi_utils.common.starts import starting_points_from_rays
    from voronoi_utils.common.io_model_pt import load_radfoam_model_pt
    from voronoi_utils.python.Voronoi import Voronoi
    from voronoi_utils.python.raytrace import raytrace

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
    H, W = int(handler.img_wh[1]), int(handler.img_wh[0])
    rays_all, rgbs_all = handler.rays, handler.rgbs

    ckpt = load_radfoam_model_pt(ckpt_path, device=device)
    v = Voronoi.from_radfoam_checkpoint(ckpt)
    n_pix = H * W

    print(f"GPU: {torch.cuda.get_device_name(0)}  N={v.num_sites}  {W}x{H}")
    rows = []
    for vi in views:
        r = rays_all[vi].reshape(-1, 6).contiguous()
        gt = rgbs_all[vi].reshape(-1, 3).contiguous()
        start = starting_points_from_rays(v.xyz, None, r).reshape(-1)

        def _pt():
            return raytrace(
                v,
                r,
                adjacency=v.adjacency,
                start_idx=start,
                engine="pytorch",
                max_steps=args.max_steps,
                white_bg=True,
                chunk_rays=args.chunk,
            )

        out = _pt()
        rgb = out.rgba[..., :3]
        ms = time_ms(_pt, warmup=args.warmup, reps=args.reps)
        row = {
            "view": vi,
            "psnr_vs_gt": psnr(rgb, gt),
            "ms_per_frame": ms,
            "fps": 1000.0 / ms,
            "mrays_per_s": (n_pix / (ms / 1000.0)) / 1e6,
        }
        rows.append(row)
        print(
            f"view {vi:03d} | PSNR={row['psnr_vs_gt']:.2f} | "
            f"{ms:.1f} ms ({row['fps']:.3f} FPS)"
        )

    r0 = rays_all[views[0]].reshape(-1, 6)[: args.fps_rays].contiguous()
    s0 = starting_points_from_rays(v.xyz, None, r0).reshape(-1)

    def _sub():
        return raytrace(
            v,
            r0,
            adjacency=v.adjacency,
            start_idx=s0,
            engine="pytorch",
            max_steps=args.max_steps,
            white_bg=True,
            chunk_rays=min(args.chunk, args.fps_rays),
        )

    ms_sub = time_ms(_sub, warmup=args.warmup, reps=max(args.reps, 3))
    thr = args.fps_rays / (ms_sub / 1000.0)
    avg_psnr = float(np.mean([r["psnr_vs_gt"] for r in rows]))
    avg_fps = float(np.mean([r["fps"] for r in rows]))

    meta = {
        "avg_psnr": avg_psnr,
        "avg_fps": avg_fps,
        "subset_rays_per_s": thr,
        "views": rows,
    }
    (out_dir / "metrics.json").write_text(json.dumps(meta, indent=2))
    print(f"Average PSNR={avg_psnr:.4f}  FPS={avg_fps:.4f}  subset={thr:.0f} rays/s")
    print(f"Wrote {out_dir}")


if __name__ == "__main__":
    main()
