#!/usr/bin/env python3
"""Train Voronoi foam with voronoi_utils only (no radfoam imports).

Example
-------
  cd /mnt/data/research
  PYTHONPATH=/mnt/data/research:./voronoi_utils/cuda/_ext \\
    python voronoi_utils/example/radfoam/train.py \\
      --config voronoi_utils/example/radfoam/config_bonsai_1k.yaml
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import uuid
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch
import tqdm
import yaml
from PIL import Image
from torch import nn

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from voronoi_utils.common.colmap_data import DataHandler
from voronoi_utils.example.radfoam.scene import VoronoiTrainScene
from voronoi_utils.example.radfoam.utils import psnr

seed = 42
torch.manual_seed(seed)
np.random.seed(seed)


def _ns(d: dict) -> Namespace:
    return Namespace(**d)


def load_config(path: Path) -> Namespace:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    return _ns(cfg)


def train(cfg: Namespace) -> None:
    device = torch.device(cfg.device)
    experiment_name = getattr(cfg, "experiment_name", "") or (
        f"{cfg.scene}@{str(uuid.uuid4())[:8]}"
    )
    out_dir = Path(getattr(cfg, "out_dir", ""))
    if not out_dir.parts:
        out_dir = (
            REPO / "voronoi_utils" / "example" / "radfoam" / "output" / experiment_name
        )
    else:
        out_dir = out_dir if out_dir.is_absolute() else (REPO / out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "test").mkdir(exist_ok=True)

    with open(out_dir / "config.yaml", "w") as f:
        yaml.safe_dump(vars(cfg), f, default_flow_style=False)

    # Resolve data_path relative to repo or radfoam (data often lives under radfoam/)
    data_path = Path(cfg.data_path)
    if not data_path.is_absolute():
        candidates = [
            REPO / data_path,
            REPO / "radfoam" / data_path,
        ]
        for c in candidates:
            if (c / cfg.scene).exists():
                data_path = c
                break
        else:
            data_path = REPO / "radfoam" / data_path
    cfg.data_path = str(data_path)

    iter2downsample = dict(zip(cfg.downsample_iterations, cfg.downsample))
    dataset_args = _ns(
        {
            "dataset": cfg.dataset,
            "data_path": cfg.data_path,
            "scene": cfg.scene,
            "patch_based": cfg.patch_based,
            "downsample": cfg.downsample,
            "downsample_iterations": cfg.downsample_iterations,
        }
    )
    rays_per_batch = int(getattr(cfg, "rays_per_batch", 8192))
    train_handler = DataHandler(
        dataset_args, rays_per_batch=rays_per_batch, device=device
    )
    downsample = iter2downsample[0]
    train_handler.reload(split="train", downsample=downsample)

    test_handler = DataHandler(dataset_args, rays_per_batch=0, device=device)
    test_handler.reload(split="test", downsample=min(cfg.downsample))

    rgb_loss_fn = nn.SmoothL1Loss(reduction="none")
    max_steps = int(getattr(cfg, "trace_max_steps", 512))
    chunk_rays = int(getattr(cfg, "chunk_rays", 4096))
    topology = str(getattr(cfg, "topology", "knn"))

    model = VoronoiTrainScene(
        sh_degree=cfg.sh_degree,
        init_points=cfg.init_points,
        final_points=cfg.final_points,
        activation_scale=cfg.activation_scale,
        device=device,
        points=train_handler.points3D,
        points_colors=train_handler.points3D_colors,
        topology=topology,
        knn_k=int(getattr(cfg, "knn_k", 16)),
        shuffle_init_density=bool(getattr(cfg, "shuffle_init_density", True)),
    )
    opt_args = _ns(
        {
            "points_lr_init": cfg.points_lr_init,
            "points_lr_final": cfg.points_lr_final,
            "density_lr_init": cfg.density_lr_init,
            "density_lr_final": cfg.density_lr_final,
            "attributes_lr_init": cfg.attributes_lr_init,
            "attributes_lr_final": cfg.attributes_lr_final,
            "sh_factor": cfg.sh_factor,
            "freeze_points": cfg.freeze_points,
        }
    )
    model.declare_optimizer(
        opt_args, warmup=cfg.densify_from, max_iterations=cfg.iterations
    )

    history = {
        "iter": [],
        "color_loss": [],
        "opacity_loss": [],
        "quant_loss": [],
        "total_loss": [],
        "test_psnr": [],
        "num_points": [],
    }

    def test_render(save_images: bool = False, max_views: int = 0) -> float:
        rays = test_handler.rays
        points, _, _, _ = model.get_trace_data()
        start_points = model.get_starting_point(
            rays[:, 0, 0], points, model.aabb_tree
        )
        n_views = rays.shape[0] if max_views <= 0 else min(max_views, rays.shape[0])
        psnr_list = []
        with torch.no_grad():
            for i in range(n_views):
                ray_batch = rays[i]
                rgb_batch = test_handler.rgbs[i]
                # subsample test rays for speed if configured
                stride = int(getattr(cfg, "test_stride", 1))
                r_flat = ray_batch.reshape(-1, 6)
                g_flat = rgb_batch.reshape(-1, 3)
                if stride > 1:
                    r_flat = r_flat[::stride]
                    g_flat = g_flat[::stride]
                start_i = start_points[i]
                if start_i.ndim == 0:
                    start_i = start_i.expand(r_flat.shape[0])
                else:
                    start_i = start_i.reshape(-1)
                    if stride > 1:
                        start_i = start_i[::stride]
                output, _, _, _, _ = model(
                    r_flat,
                    start_i,
                    max_steps=max_steps,
                    chunk_rays=chunk_rays,
                )
                opacity = output[..., -1:]
                rgb_output = (output[..., :3] + (1 - opacity)).clamp(0, 1)
                img_psnr = float(psnr(rgb_output, g_flat).mean().item())
                psnr_list.append(img_psnr)
                torch.cuda.synchronize()
                if save_images and stride == 1:
                    H, W = ray_batch.shape[0], ray_batch.shape[1]
                    pred = rgb_output.reshape(H, W, 3)
                    err = np.uint8((pred - rgb_batch).cpu().abs().numpy() * 255)
                    pred_u8 = np.uint8(pred.cpu().numpy() * 255)
                    gt_u8 = np.uint8(rgb_batch.cpu().numpy() * 255)
                    im = Image.fromarray(
                        np.concatenate([pred_u8, gt_u8, err], axis=1)
                    )
                    im.save(
                        out_dir / "test" / f"rgb_{i:03d}_psnr_{img_psnr:.3f}.png"
                    )
        return float(sum(psnr_list) / max(len(psnr_list), 1))

    print(
        f"[train] out={out_dir}  N0={model.primal_points.shape[0]}  "
        f"iters={cfg.iterations}  rays/batch={rays_per_batch}  "
        f"topology={topology}  cuda_half4="
        f"{None if model.adjacent_offsets is None else tuple(model.adjacent_offsets.shape)}"
    )
    data_iterator = train_handler.get_iter()
    ray_batch, rgb_batch, alpha_batch = next(data_iterator)

    # Match radfoam: start period=1 and grow by +2 up to configured cap
    triangulation_update_period = 1
    triangulation_period_cap = int(
        getattr(cfg, "triangulation_update_period", 100)
    )
    iters_since_update = 1
    log_every = int(getattr(cfg, "log_every", 100))
    test_views = int(getattr(cfg, "test_views", 37))

    with tqdm.trange(cfg.iterations) as bar:
        for i in bar:
            if i in iter2downsample and i:
                downsample = iter2downsample[i]
                train_handler.reload(split="train", downsample=downsample)
                data_iterator = train_handler.get_iter()
                ray_batch, rgb_batch, alpha_batch = next(data_iterator)

            rgba_output, depth, _, _, _ = model(
                ray_batch,
                max_steps=max_steps,
                chunk_rays=chunk_rays,
            )
            opacity = rgba_output[..., -1:]
            if cfg.white_background:
                rgb_output = rgba_output[..., :3] + (1 - opacity)
            else:
                rgb_output = rgba_output[..., :3]

            color_loss = rgb_loss_fn(rgb_batch, rgb_output)
            opacity_loss = ((alpha_batch - opacity) ** 2).mean()
            quant_loss = torch.zeros((), device=device)
            if depth is not None and (depth > 0).any():
                valid = (depth > 0).all(dim=-1)
                quant_loss = ((depth[..., 0] - depth[..., 1]).abs() * valid).mean()
            w_depth = cfg.quantile_weight * min(2 * i / max(cfg.iterations, 1), 1)
            loss = color_loss.mean() + opacity_loss + w_depth * quant_loss

            model.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            model.optimizer.step()
            model.update_learning_rate(i)

            ray_batch, rgb_batch, alpha_batch = next(data_iterator)

            c_item = float(color_loss.mean().item())
            o_item = float(opacity_loss.item())
            q_item = float(quant_loss.item())
            t_item = float(loss.item())
            bar.set_postfix(color_loss=f"{c_item:.5f}")

            history["iter"].append(i)
            history["color_loss"].append(c_item)
            history["opacity_loss"].append(o_item)
            history["quant_loss"].append(q_item)
            history["total_loss"].append(t_item)
            history["num_points"].append(int(model.primal_points.shape[0]))

            if (i % log_every == log_every - 1) or (i == cfg.iterations - 1):
                test_psnr = test_render(
                    save_images=False, max_views=test_views
                )
                history["test_psnr"].append({"iter": i, "psnr": test_psnr})
                print(
                    f"[iter {i:4d}] loss={t_item:.5f}  color={c_item:.5f}  "
                    f"opac={o_item:.5f}  test_psnr={test_psnr:.3f}  "
                    f"N={model.primal_points.shape[0]}"
                )
                with open(out_dir / "history.json", "w") as f:
                    json.dump(history, f, indent=2)

            if iters_since_update >= triangulation_update_period:
                model.update_triangulation(rebuild=True)
                iters_since_update = 0
                if triangulation_update_period < triangulation_period_cap:
                    triangulation_update_period = min(
                        triangulation_update_period + 2,
                        triangulation_period_cap,
                    )
            iters_since_update += 1

    model.save_pt(out_dir / "model.pt")
    final_psnr = test_render(save_images=True, max_views=test_views)
    history["final_test_psnr"] = final_psnr
    history["final_num_points"] = int(model.primal_points.shape[0])

    color = np.array(history["color_loss"])
    total = np.array(history["total_loss"])
    summary = {
        "final_test_psnr": final_psnr,
        "final_num_points": history["final_num_points"],
        "color_loss_first": float(color[0]) if len(color) else None,
        "color_loss_last": float(color[-1]) if len(color) else None,
        "color_loss_mean": float(color.mean()) if len(color) else None,
        "total_loss_first": float(total[0]) if len(total) else None,
        "total_loss_last": float(total[-1]) if len(total) else None,
        "total_loss_mean": float(total.mean()) if len(total) else None,
        "psnr_checkpoints": history["test_psnr"],
        "out_dir": str(out_dir),
        "independent_of_radfoam": True,
    }
    with open(out_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    with open(out_dir / "metrics.txt", "w") as f:
        f.write(f"Average PSNR: {final_psnr}\n")
        f.write(f"color_loss_last: {summary['color_loss_last']}\n")

    print("=" * 72)
    print(f"Done. final test PSNR = {final_psnr:.4f}")
    print(
        f"color_loss  first→last: {summary['color_loss_first']:.5f} → "
        f"{summary['color_loss_last']:.5f}"
    )
    print(f"Wrote {out_dir}")
    print("=" * 72)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--config",
        type=str,
        default=str(Path(__file__).parent / "config_bonsai_1k.yaml"),
    )
    args = ap.parse_args()
    cfg = load_config(Path(args.config).resolve())
    train(cfg)


if __name__ == "__main__":
    main()
