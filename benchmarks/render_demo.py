#!/usr/bin/env python3
"""Render demo views with voronoi_utils only (no radfoam imports)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from argparse import Namespace
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))


def psnr(a: torch.Tensor, b: torch.Tensor) -> float:
    mse = (a - b).pow(2).mean().clamp_min(1e-10)
    return float(10.0 * torch.log10(1.0 / mse))


def to_u8(rgb: torch.Tensor) -> np.ndarray:
    return rgb.detach().clamp(0, 1).mul(255).byte().cpu().numpy()


def make_strip(pred: np.ndarray, gt: np.ndarray) -> Image.Image:
    err = np.abs(pred.astype(np.float32) - gt.astype(np.float32))
    err = (err / max(err.max(), 1e-6) * 255).astype(np.uint8)
    h, w, _ = pred.shape
    canvas = np.zeros((h, w * 3, 3), dtype=np.uint8)
    canvas[:, :w] = pred
    canvas[:, w : 2 * w] = gt
    canvas[:, 2 * w :] = err
    return Image.fromarray(canvas)


def parse_views(s: str) -> list[int]:
    return [int(x) for x in s.split(",") if x.strip() != ""]


def resolve_data_path(data_path: str, scene: str) -> str:
    p = Path(data_path)
    if p.is_absolute() and (p / scene).exists():
        return str(p)
    for c in (REPO / data_path, REPO / "radfoam" / data_path):
        if (c / scene).exists():
            return str(c)
    return str(REPO / "radfoam" / data_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="radfoam/output/bonsai_1k/model.pt")
    ap.add_argument("--config", default="radfoam/output/bonsai_1k/config.yaml")
    ap.add_argument(
        "--out",
        default=str(REPO / "documents/radfoam_main_output/render_voronoi_utils_demo"),
    )
    ap.add_argument(
        "--engine", choices=["pytorch", "cuda", "both"], default="pytorch"
    )
    ap.add_argument("--views", default="0,8,16")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--max_steps", type=int, default=512)
    ap.add_argument("--chunk", type=int, default=8192)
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

    device = torch.device("cuda")
    views = parse_views(args.views)
    (out_dir / "renders").mkdir(parents=True, exist_ok=True)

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
    dataset_args = Namespace(
        dataset=cfg.get("dataset", "colmap"),
        data_path=data_path,
        scene=cfg.get("scene", "bonsai"),
        downsample=ds,
        downsample_iterations=cfg.get("downsample_iterations", [0]),
        patch_based=cfg.get("patch_based", False),
    )
    handler = DataHandler(dataset_args, rays_per_batch=0, device=device)
    handler.reload(split="test", downsample=min(ds))
    H, W = int(handler.img_wh[1]), int(handler.img_wh[0])
    rays = handler.rays
    rgbs = handler.rgbs

    ckpt = load_radfoam_model_pt(ckpt_path, device=device)
    voronoi = Voronoi.from_radfoam_checkpoint(ckpt)
    print(
        f"[demo] N={voronoi.num_sites} sh={voronoi.sh_degree} "
        f"res={W}x{H} engines={args.engine} stride={args.stride}"
    )

    engines = ["pytorch", "cuda"] if args.engine == "both" else [args.engine]
    meta = {"ckpt": str(ckpt_path), "config": str(config_path), "engines": {}}

    for engine in engines:
        eng_dir = out_dir / "renders" / engine
        eng_dir.mkdir(parents=True, exist_ok=True)
        view_stats = []
        for vi in views:
            if vi < 0 or vi >= rays.shape[0]:
                continue
            r = rays[vi].reshape(-1, 6).contiguous()
            gt = rgbs[vi].reshape(-1, 3).contiguous()
            if args.stride > 1:
                r = r[:: args.stride].contiguous()
                gt = gt[:: args.stride].contiguous()
            start = starting_points_from_rays(voronoi.xyz, None, r).reshape(-1)

            t0 = time.time()
            out = raytrace(
                voronoi,
                r,
                adjacency=voronoi.adjacency,
                start_idx=start,
                engine=engine,
                max_steps=args.max_steps,
                white_bg=True,
                chunk_rays=args.chunk,
            )
            pred = out.rgba[..., :3]
            torch.cuda.synchronize()
            dt = time.time() - t0
            score = psnr(pred, gt)

            n = pred.shape[0]
            if args.stride == 1:
                pred_img = to_u8(pred.reshape(H, W, 3))
                gt_img = to_u8(gt.reshape(H, W, 3))
            else:
                side = int(np.ceil(np.sqrt(n)))
                pad = side * side - n
                if pad > 0:
                    pred = torch.cat([pred, pred.new_zeros(pad, 3)], dim=0)
                    gt = torch.cat([gt, gt.new_zeros(pad, 3)], dim=0)
                pred_img = to_u8(pred.reshape(side, side, 3))
                gt_img = to_u8(gt.reshape(side, side, 3))

            name = f"view_{vi:03d}_psnr_{score:.2f}"
            make_strip(pred_img, gt_img).save(eng_dir / f"{name}.png")
            print(f"[{engine}] view {vi}: PSNR={score:.2f}  time={dt:.2f}s")
            view_stats.append({"view": vi, "psnr": score, "seconds": dt})

        meta["engines"][engine] = {
            "mean_psnr": float(np.mean([v["psnr"] for v in view_stats]))
            if view_stats
            else None,
            "views": view_stats,
        }

    (out_dir / "export_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[done] wrote {out_dir}")


if __name__ == "__main__":
    main()
