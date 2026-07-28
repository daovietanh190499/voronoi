#!/usr/bin/env python3
"""Demo + PSNR/FPS for voronoi_utils CUDA — params matched to radfoam.

Protocol mirrors:
  - radfoam/run_eval.py  (quality PSNR + per-view timing)
  - radfoam/benchmark.py (batch FPS on every 8th test cam)

Defaults identical to prior radfoam eval on RTX 2060 6GB:
  downsample=8, max_views=5, warmup=1, reps=3,
  quality weight_threshold=0.001, white_bg composite rgb+(1-α),
  official/fast weight_threshold=0.05, bench every 8th cam, 5 reps,
  max_steps/max_intersections=1024.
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
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

SCENES = {
    "bonsai": {
        "ckpt": REPO / "radfoam_data/checkpoints_v1/bonsai/model.pt",
        "config": REPO / "radfoam_data/checkpoints_v1/bonsai/config_eval_ds8.yaml",
    },
    "room": {
        "ckpt": REPO / "radfoam_data/checkpoints_v1/room/model.pt",
        "config": REPO / "radfoam_data/checkpoints_v1/room/config_eval_ds8.yaml",
    },
    "counter": {
        "ckpt": REPO / "radfoam_data/checkpoints_v1/counter/model.pt",
        "config": REPO
        / "radfoam_data/checkpoints_v1/counter/config_eval_ds8.yaml",
    },
    "kitchen": {
        "ckpt": REPO / "radfoam_data/checkpoints_v1/kitchen/model.pt",
        "config": REPO / "radfoam_data/checkpoints_v1/kitchen/config_eval_ds8.yaml",
    },
    "garden": {
        "ckpt": REPO / "radfoam_data/checkpoints_v1/garden/model.pt",
        "config": REPO / "radfoam_data/checkpoints_v1/garden/config_eval_ds8.yaml",
    },
    "bicycle": {
        "ckpt": REPO / "radfoam_data/checkpoints_v1/bicycle/model.pt",
        "config": REPO / "radfoam_data/checkpoints_v1/bicycle/config_eval_ds8.yaml",
    },
    "stump": {
        "ckpt": REPO / "radfoam_data/checkpoints_v1/stump/model.pt",
        "config": REPO / "radfoam_data/checkpoints_v1/stump/config_eval_ds8.yaml",
    },
    "bonsai_1k": {
        "ckpt": REPO / "radfoam/output/bonsai_1k/model.pt",
        "config": REPO / "radfoam/output/bonsai_1k/config.yaml",
    },
}


def psnr(a: torch.Tensor, b: torch.Tensor) -> float:
    mse = (a - b).pow(2).mean().clamp_min(1e-10)
    return float(10.0 * torch.log10(1.0 / mse))


def time_cuda_ms(fn, warmup: int = 1, reps: int = 3) -> float:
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


def white_composite(rgba: torch.Tensor) -> torch.Tensor:
    """Match radfoam run_eval: rgb + (1 - opacity)."""
    return (rgba[..., :3] + (1.0 - rgba[..., 3:4])).clamp(0, 1)


def to_u8(rgb: torch.Tensor) -> np.ndarray:
    return rgb.detach().clamp(0, 1).mul(255).byte().cpu().numpy()


def make_strip(pred: np.ndarray, gt: np.ndarray) -> Image.Image:
    err = np.abs(pred.astype(np.float32) - gt.astype(np.float32))
    err = (err / max(float(err.max()), 1e-6) * 255).astype(np.uint8)
    h, w, _ = pred.shape
    canvas = np.zeros((h, w * 3, 3), dtype=np.uint8)
    canvas[:, :w] = pred
    canvas[:, w : 2 * w] = gt
    canvas[:, 2 * w :] = err
    return Image.fromarray(canvas)


def build_cameras(c2ws: torch.Tensor, width: int, height: int, fy: float):
    cams = []
    positions = []
    for i in range(c2ws.shape[0]):
        if i % 8 != 0:
            continue
        c2w = c2ws[i]
        positions.append(c2w[:3, 3].contiguous())
        cams.append(
            {
                "position": c2w[:3, 3].contiguous(),
                "forward": c2w[:3, 2].contiguous(),
                "right": c2w[:3, 0].contiguous(),
                "up": (-c2w[:3, 1]).contiguous(),
                "fov": float(2 * np.arctan(height / (2 * fy))),
                "width": int(width),
                "height": int(height),
                "model": "pinhole",
            }
        )
    return cams, torch.stack(positions, dim=0)


@torch.no_grad()
def eval_scene(
    name: str,
    ckpt_path: Path,
    config_path: Path,
    out_dir: Path,
    max_views: int,
    warmup: int,
    reps: int,
    quality_wt: float,
    fast_wt: float,
    max_steps: int,
    bench_reps: int,
) -> dict:
    from voronoi_utils.common.colmap_data import DataHandler
    from voronoi_utils.common.io_model_pt import load_radfoam_model_pt
    from voronoi_utils.common.starts import starting_points_from_rays
    from voronoi_utils.cuda.Voronoi import Voronoi
    from voronoi_utils.cuda.raytrace import (
        build_adjacent_offsets,
        nearest_sites,
        raytrace,
        trace_benchmark,
    )

    device = torch.device("cuda")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    ds = cfg.get("downsample", [8])
    if isinstance(ds, int):
        ds = [ds]
    downsample = int(min(ds))
    scene = cfg.get("scene", name)
    data_path = resolve_data_path(cfg.get("data_path", "data/mipnerf360"), scene)
    white_bg_cfg = bool(cfg.get("white_background", True))

    handler = DataHandler(
        Namespace(
            dataset=cfg.get("dataset", "colmap"),
            data_path=data_path,
            scene=scene,
            downsample=ds,
            downsample_iterations=cfg.get("downsample_iterations", [0]),
            patch_based=False,
        ),
        rays_per_batch=0,
        device=device,
    )
    handler.reload(split="test", downsample=downsample)
    W, H = int(handler.img_wh[0]), int(handler.img_wh[1])
    n_views = min(max_views, int(handler.rays.shape[0]))

    ckpt = load_radfoam_model_pt(
        ckpt_path,
        device=device,
        activation_scale=float(cfg.get("activation_scale", 1.0)),
    )
    v = Voronoi.from_radfoam_checkpoint(ckpt)
    adj_off4 = build_adjacent_offsets(v.xyz, v.adjacency)
    vram_after_load = torch.cuda.max_memory_allocated(device) / (1024**2)

    scene_out = out_dir / name
    scene_out.mkdir(parents=True, exist_ok=True)

    print(
        f"\n=== {name} ===\n"
        f"ckpt={ckpt_path}\n"
        f"N={v.num_sites}  views={n_views}/{handler.rays.shape[0]}  "
        f"res={W}x{H}  ds={downsample}  white_bg={white_bg_cfg}  "
        f"adj_half4={tuple(adj_off4.shape)}"
    )

    rows = []
    for vi in range(n_views):
        rays = handler.rays[vi].reshape(-1, 6).contiguous()
        gt = handler.rgbs[vi].reshape(H, W, 3).contiguous()
        start = starting_points_from_rays(v.xyz, None, rays).reshape(-1)

        def _quality():
            return raytrace(
                v,
                rays,
                adjacency=v.adjacency,
                start_idx=start,
                adjacent_offsets=adj_off4,
                weight_threshold=quality_wt,
                max_steps=max_steps,
                white_bg=False,
            )

        out = _quality()
        rgb = white_composite(out.rgba).reshape(H, W, 3) if white_bg_cfg else out.rgba[
            ..., :3
        ].reshape(H, W, 3).clamp(0, 1)
        ms = time_cuda_ms(_quality, warmup=warmup, reps=reps)
        score = psnr(rgb, gt)
        row = {
            "view": vi,
            "psnr_db": score,
            "quality_ms": ms,
            "quality_fps": 1000.0 / ms,
            "rays": H * W,
            "rays_per_sec": (H * W) / (ms / 1000.0),
        }
        rows.append(row)
        print(
            f"view {vi:03d} | PSNR {score:6.2f} dB | "
            f"quality {ms:6.1f} ms ({row['quality_fps']:6.2f} FPS)"
        )

        strip = make_strip(to_u8(rgb), to_u8(gt))
        strip.save(scene_out / f"view_{vi:03d}_psnr_{score:.2f}.png")

        # Official-style single-view timing (weight_threshold=0.05 + half4 offsets)
        def _fast():
            return raytrace(
                v,
                rays,
                adjacency=v.adjacency,
                start_idx=start,
                adjacent_offsets=adj_off4,
                weight_threshold=fast_wt,
                max_steps=max_steps,
                white_bg=False,
            )

        ms_fast = time_cuda_ms(_fast, warmup=warmup, reps=reps)
        row["official_ms"] = ms_fast
        row["official_fps"] = 1000.0 / ms_fast
        print(
            f"         | official {ms_fast:6.1f} ms ({row['official_fps']:6.2f} FPS) "
            f"[wt={fast_wt}, half4 offsets]"
        )

    # benchmark.py path: every 8th test camera, native camera kernel
    cams, positions = build_cameras(handler.c2ws, W, H, float(handler.fy))
    start_pts = nearest_sites(v.xyz, positions.to(device)).long()
    bench_fps = float(
        trace_benchmark(
            v,
            cams,
            start_pts,
            adjacency=v.adjacency,
            adjacent_offsets=adj_off4,
            weight_threshold=fast_wt,
            max_steps=max_steps,
            n_reps=bench_reps,
            warmup=True,
        )
    )
    print(
        f"benchmark.py-style FPS: {bench_fps:.4f}  "
        f"(frames={len(cams)}, reps={bench_reps}, wt={fast_wt})"
    )

    peak = torch.cuda.max_memory_allocated(device) / (1024**2)
    summary = {
        "scene": name,
        "ckpt": str(ckpt_path),
        "config": str(config_path),
        "n_sites": int(v.num_sites),
        "n_views": n_views,
        "downsample": downsample,
        "resolution": [W, H],
        "protocol": {
            "match": ["radfoam/run_eval.py", "radfoam/benchmark.py"],
            "max_views": max_views,
            "warmup": warmup,
            "reps": reps,
            "quality_weight_threshold": quality_wt,
            "fast_weight_threshold": fast_wt,
            "max_steps": max_steps,
            "white_background_composite": white_bg_cfg,
            "bench_every_nth_cam": 8,
            "bench_reps": bench_reps,
            "n_bench_frames": len(cams),
            "gpu": torch.cuda.get_device_name(0),
        },
        "vram_after_load_mib": float(vram_after_load),
        "vram_peak_mib": float(peak),
        "avg_psnr_db": float(np.mean([r["psnr_db"] for r in rows])),
        "avg_quality_ms": float(np.mean([r["quality_ms"] for r in rows])),
        "avg_quality_fps": float(np.mean([r["quality_fps"] for r in rows])),
        "avg_official_ms": float(np.mean([r["official_ms"] for r in rows])),
        "avg_official_fps": float(np.mean([r["official_fps"] for r in rows])),
        "benchmark_py_fps": bench_fps,
        "per_view": rows,
    }
    (scene_out / "metrics.json").write_text(json.dumps(summary, indent=2))
    print(
        f"Avg PSNR={summary['avg_psnr_db']:.4f}  "
        f"quality FPS={summary['avg_quality_fps']:.2f}  "
        f"official FPS={summary['avg_official_fps']:.2f}  "
        f"bench FPS={bench_fps:.2f}  peak VRAM={peak:.0f} MiB"
    )
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--scenes",
        default="bonsai,room,counter,bonsai_1k",
        help="Comma-separated scene keys",
    )
    ap.add_argument("--max-views", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--quality-wt", type=float, default=0.001)
    ap.add_argument("--fast-wt", type=float, default=0.05)
    ap.add_argument("--max-steps", type=int, default=1024)
    ap.add_argument("--bench-reps", type=int, default=5)
    ap.add_argument(
        "--out",
        default=str(
            REPO / "documents/radfoam_main_output/bench_voronoi_utils_cuda_native"
        ),
    )
    args = ap.parse_args()

    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = (REPO / out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    keys = [s.strip() for s in args.scenes.split(",") if s.strip()]
    all_rows = []
    for key in keys:
        if key not in SCENES:
            raise SystemExit(f"Unknown scene {key}; choose from {list(SCENES)}")
        meta = SCENES[key]
        if not meta["ckpt"].exists():
            print(f"[skip] missing ckpt {meta['ckpt']}")
            continue
        summary = eval_scene(
            key,
            meta["ckpt"],
            meta["config"],
            out_dir,
            max_views=args.max_views,
            warmup=args.warmup,
            reps=args.reps,
            quality_wt=args.quality_wt,
            fast_wt=args.fast_wt,
            max_steps=args.max_steps,
            bench_reps=args.bench_reps,
        )
        all_rows.append(summary)

    # Aggregate table (include prior radfoam numbers for the 3 official scenes)
    radfoam_ref = {
        "bonsai": {"psnr": 30.0563, "bench_fps": 142.28, "quality_fps": 36.04},
        "room": {"psnr": 31.9880, "bench_fps": 120.43, "quality_fps": 34.12},
        "counter": {"psnr": 27.7344, "bench_fps": 101.40, "quality_fps": 28.50},
        "bonsai_1k": {"psnr": 25.83, "bench_fps": 425.92, "quality_fps": None},
    }

    md = [
        "# voronoi_utils CUDA native — demo PSNR/FPS",
        "",
        f"**GPU:** `{torch.cuda.get_device_name(0)}`",
        "",
        "Protocol identical to radfoam `run_eval.py` + `benchmark.py`:",
        f"- downsample=8, max_views={args.max_views}, warmup={args.warmup}, reps={args.reps}",
        f"- quality `weight_threshold={args.quality_wt}`, white_bg composite `rgb+(1-α)`",
        f"- official/fast `weight_threshold={args.fast_wt}`, max_steps={args.max_steps}",
        f"- `benchmark.py`: every 8th test cam, reps={args.bench_reps}",
        "",
        "| Scene | N | PSNR vu | PSNR rf (ref) | Quality FPS | Official FPS | Bench FPS | Bench rf (ref) | Peak MiB |",
        "|------:|--:|--------:|--------------:|------------:|-------------:|----------:|---------------:|---------:|",
    ]
    for s in all_rows:
        ref = radfoam_ref.get(s["scene"], {})
        md.append(
            f"| {s['scene']} | {s['n_sites']} | {s['avg_psnr_db']:.4f} | "
            f"{ref.get('psnr', float('nan')):.4f} | {s['avg_quality_fps']:.2f} | "
            f"{s['avg_official_fps']:.2f} | {s['benchmark_py_fps']:.2f} | "
            f"{ref.get('bench_fps', float('nan')):.2f} | {s['vram_peak_mib']:.0f} |"
        )
    md.append("")
    (out_dir / "SUMMARY.md").write_text("\n".join(md) + "\n")
    (out_dir / "all_metrics.json").write_text(json.dumps(all_rows, indent=2))
    print("\n" + "\n".join(md))
    print(f"\nWrote {out_dir}")


if __name__ == "__main__":
    main()
