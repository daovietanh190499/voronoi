#!/usr/bin/env python3
"""Eval-style PSNR/FPS for voronoi_utils only (no radfoam imports).

Protocol inspired by radfoam/run_eval.py but implemented entirely in-package.
"""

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


def time_cuda_ms(fn, warmup=1, reps=3) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(reps):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / max(reps, 1)


def resolve_data_path(data_path: str, scene: str) -> str:
    for c in (REPO / data_path, REPO / "radfoam" / data_path):
        if (c / scene).exists():
            return str(c)
    return str(REPO / "radfoam" / data_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--ckpt",
        default=str(REPO / "radfoam_data/checkpoints_v1/counter/model.pt"),
    )
    ap.add_argument(
        "--config",
        default=str(
            REPO / "radfoam_data/checkpoints_v1/counter/config_eval_ds8.yaml"
        ),
    )
    ap.add_argument("--max-views", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=0)
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=512)
    ap.add_argument("--chunk", type=int, default=4096)
    ap.add_argument(
        "--out",
        default=str(
            REPO
            / "documents/radfoam_main_output/bench_voronoi_utils_indep_counter"
        ),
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
    from voronoi_utils.common.colmap_data import DataHandler
    from voronoi_utils.common.starts import starting_points_from_rays
    from voronoi_utils.common.io_model_pt import load_radfoam_model_pt
    from voronoi_utils.cuda.Voronoi import Voronoi
    from voronoi_utils.cuda.raytrace import raytrace

    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    ds = cfg.get("downsample", [8])
    if isinstance(ds, int):
        ds = [ds]
    data_path = resolve_data_path(
        cfg.get("data_path", "data/mipnerf360"), cfg.get("scene", "counter")
    )
    handler = DataHandler(
        Namespace(
            dataset=cfg.get("dataset", "colmap"),
            data_path=data_path,
            scene=cfg.get("scene", "counter"),
            downsample=ds,
            downsample_iterations=cfg.get("downsample_iterations", [0]),
            patch_based=False,
        ),
        rays_per_batch=0,
        device=device,
    )
    handler.reload(split="test", downsample=min(ds))
    H, W = int(handler.img_wh[1]), int(handler.img_wh[0])
    n_views = min(args.max_views, handler.rays.shape[0])

    ckpt = load_radfoam_model_pt(ckpt_path, device=device)
    v = Voronoi.from_radfoam_checkpoint(ckpt)

    print(
        f"Checkpoint: {ckpt_path}\nTest views: {n_views}  res={W}x{H}  "
        f"N={v.num_sites}"
    )
    rows = []
    for vi in range(n_views):
        r = handler.rays[vi].reshape(-1, 6).contiguous()
        gt = handler.rgbs[vi].reshape(-1, 3).contiguous()
        start = starting_points_from_rays(v.xyz, None, r).reshape(-1)

        def _run():
            return raytrace(
                v,
                r,
                adjacency=v.adjacency,
                start_idx=start,
                max_steps=args.max_steps,
                white_bg=True,
                chunk_rays=args.chunk,
            )

        out = _run()
        rgb = out.rgba[..., :3]
        ms = time_cuda_ms(_run, warmup=args.warmup, reps=args.reps)
        row = {
            "view": vi,
            "psnr": psnr(rgb, gt),
            "ms": ms,
            "fps": 1000.0 / ms,
            "mrays_s": (H * W) / (ms / 1000.0) / 1e6,
        }
        rows.append(row)
        print(
            f"view {vi:03d} | PSNR={row['psnr']:.2f} | "
            f"{ms:.1f} ms ({row['fps']:.3f} FPS)"
        )

    summary = {
        "avg_psnr": float(np.mean([r["psnr"] for r in rows])),
        "avg_fps": float(np.mean([r["fps"] for r in rows])),
        "views": rows,
        "independent_of_radfoam": True,
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2))
    md = [
        f"# voronoi_utils independent eval — {ckpt_path.parent.name}",
        "",
        f"Avg PSNR: **{summary['avg_psnr']:.4f}**  Avg FPS: **{summary['avg_fps']:.4f}**",
        "",
        "| view | PSNR | ms | FPS |",
        "|-----:|-----:|---:|----:|",
    ]
    for r in rows:
        md.append(
            f"| {r['view']} | {r['psnr']:.2f} | {r['ms']:.1f} | {r['fps']:.3f} |"
        )
    (out_dir / "COMPARISON.md").write_text("\n".join(md) + "\n")
    print(f"Avg PSNR={summary['avg_psnr']:.4f}  Wrote {out_dir}")


if __name__ == "__main__":
    main()
