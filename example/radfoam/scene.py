"""Trainable Voronoi scene — Radiant Foam–style (CUDA path, no radfoam imports)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from voronoi_utils.common.starts import starting_points_from_rays
from voronoi_utils.common.types import AdjacencyCSR
from voronoi_utils.cuda.Voronoi import Voronoi
from voronoi_utils.cuda.build_adjacency import build_adjacency, knn_adjacency
from voronoi_utils.cuda.delaunay_triangulation import delaunay_triangulation
from voronoi_utils.cuda.raytrace import build_adjacent_offsets, raytrace as cuda_raytrace

from .utils import get_cosine_lr_func


class VoronoiTrainScene(nn.Module):
    def __init__(
        self,
        sh_degree: int = 3,
        init_points: int = 65_536,
        final_points: int = 262_144,
        activation_scale: float = 1.0,
        device: torch.device = torch.device("cuda"),
        attr_dtype: torch.dtype = torch.float32,
        points: Optional[torch.Tensor] = None,
        points_colors: Optional[torch.Tensor] = None,
        topology: str = "gdel3d",
        knn_k: int = 16,
        shuffle_init_density: bool = True,
    ):
        super().__init__()
        self.shuffle_init_density = bool(shuffle_init_density)
        self.device = device
        self.attr_dtype = attr_dtype
        self.sh_degree = int(sh_degree)
        self.num_init_points = int(init_points)
        self.num_final_points = int(final_points)
        self.activation_scale = float(activation_scale)
        self.topology = topology
        self.knn_k = int(knn_k)
        self.adjacency: Optional[AdjacencyCSR] = None
        self.adjacent_offsets: Optional[torch.Tensor] = None
        self.aabb_tree = None
        self.optimizer = None

        if points is not None:
            self._initialize_from_pcd(points, points_colors)
        else:
            self._random_initialize()

        n = self.primal_points.shape[0]
        self.att_dc = nn.Parameter(
            torch.zeros(n, 3, device=self.device, dtype=self.attr_dtype)
        )
        self.att_sh = nn.Parameter(
            torch.zeros(
                n,
                3 * ((1 + self.sh_degree) * (1 + self.sh_degree) - 1),
                device=self.device,
                dtype=self.attr_dtype,
            )
        )
        self.num_init_points = n
        self.update_triangulation(rebuild=True)

    def _random_initialize(self) -> None:
        primal_points = (
            torch.randn(self.num_init_points, 3, device=self.device) * 25
        )
        self.primal_points = nn.Parameter(primal_points)
        self.density = nn.Parameter(
            torch.zeros(
                self.num_init_points, 1, device=self.device, dtype=self.attr_dtype
            )
        )

    def _initialize_from_pcd(
        self, points: torch.Tensor, points_colors: Optional[torch.Tensor]
    ) -> None:
        points = points.to(self.device)
        if points_colors is None:
            points_colors = torch.ones_like(points) * 0.5
        points_colors = points_colors.to(self.device)

        num_random = 5_000
        random = torch.randn([num_random, 3], device=self.device) * 10
        num_samples = int(0.9 * points.shape[0])
        print(
            f"Starting with {num_samples} points from {points.shape[0]} COLMAP points"
        )
        points_idx = torch.randint(0, points.shape[0], (num_samples,))
        samp_points = points[points_idx] + torch.randn_like(points[points_idx]) * 1e-2
        samp_colors = points_colors[points_idx]

        primal_points = torch.cat([samp_points, random], dim=0)
        primal_density = torch.cat(
            [
                torch.rand(samp_colors.shape[0], 1, dtype=self.attr_dtype),
                -0.5 * torch.ones(num_random, 1, dtype=self.attr_dtype),
            ],
            dim=0,
        ).to(self.device)

        # radfoam permutes the points into Delaunay (spatial) order but leaves
        # this density vector in its original order, so the initial densities are
        # effectively *shuffled* w.r.t. the points: ~4% of scene points start
        # (almost) transparent and the far random points start opaque (acts as a
        # background fill). Reproduce that behaviour.
        if self.shuffle_init_density:
            primal_density = primal_density[
                torch.randperm(primal_density.shape[0], device=self.device)
            ]

        torch.cuda.empty_cache()
        self.primal_points = nn.Parameter(primal_points)
        self.density = nn.Parameter(primal_density)

    def as_voronoi(self) -> Voronoi:
        dens = self.get_primal_density().detach()
        attrs = torch.cat(
            [self.att_dc.detach(), self.att_sh.detach(), dens], dim=-1
        ).float()
        v = Voronoi(
            xyz=self.primal_points.detach(),
            params=attrs,
            sh_degree=self.sh_degree,
            device=self.device,
        )
        v.adjacency = self.adjacency
        return v

    def _sync_voronoi_view(self) -> Voronoi:
        """Live view: params share storage with nn.Parameters for autograd."""
        dens = self.get_primal_density()
        attrs = torch.cat([self.att_dc, self.att_sh, dens], dim=-1)
        v = Voronoi(
            xyz=self.primal_points,
            params=attrs,
            sh_degree=self.sh_degree,
            device=self.device,
        )
        v.adjacency = self.adjacency
        # Invalidate topology cache when points change
        if hasattr(v, "_vu_pytorch_topo"):
            delattr(v, "_vu_pytorch_topo")
        return v

    def permute_points(self, permutation: torch.Tensor) -> None:
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            stored_state = self.optimizer.state.get(group["params"][0], None)
            if stored_state is not None:
                stored_state["exp_avg"] = stored_state["exp_avg"][permutation]
                stored_state["exp_avg_sq"] = stored_state["exp_avg_sq"][
                    permutation
                ]
                del self.optimizer.state[group["params"][0]]
                group["params"][0] = nn.Parameter(
                    group["params"][0][permutation].requires_grad_(True)
                )
                self.optimizer.state[group["params"][0]] = stored_state
                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(
                    group["params"][0][permutation].requires_grad_(True)
                )
                optimizable_tensors[group["name"]] = group["params"][0]
        self.primal_points = optimizable_tensors["primal_points"]
        self.density = optimizable_tensors["density"]
        self.att_dc = optimizable_tensors["att_dc"]
        self.att_sh = optimizable_tensors["att_sh"]

    def update_triangulation(
        self, rebuild: bool = True, incremental: bool = False
    ) -> None:
        del incremental
        if not rebuild:
            if self.adjacency is not None:
                return
        if not self.primal_points.isfinite().all():
            raise RuntimeError("NaN in points")

        # Clear cached padded topology on any rebuild
        tmp = Voronoi(
            xyz=self.primal_points.detach(),
            sh_degree=self.sh_degree,
            device=self.device,
        )
        if self.topology == "knn":
            self.adjacency = knn_adjacency(self.primal_points.detach(), k=self.knn_k)
        else:
            # gDel3D-only Delaunay dual
            try:
                d = delaunay_triangulation(tmp, backend="gdel3d")
                self.adjacency = build_adjacency(
                    tmp, delaunay=d, source="delaunay", backend="gdel3d"
                )
            except Exception as ex:
                print(f"[warn] gdel3d delaunay failed ({ex}); falling back to knn")
                self.adjacency = knn_adjacency(
                    self.primal_points.detach(), k=self.knn_k
                )
        # Packed half4 neighbor offsets for fast CUDA face-walk
        self.adjacent_offsets = build_adjacent_offsets(
            self.primal_points.detach(), self.adjacency
        )
        self.aabb_tree = None

    def get_primal_density(self) -> torch.Tensor:
        return self.activation_scale * F.softplus(self.density, beta=10)

    def get_trace_data(self):
        attributes = torch.cat(
            [self.att_dc, self.att_sh, self.get_primal_density()],
            dim=-1,
        ).to(self.attr_dtype)
        return (
            self.primal_points,
            attributes,
            self.adjacency.indices,
            self.adjacency.offsets,
        )

    def get_starting_point(
        self, rays: torch.Tensor, points: torch.Tensor, aabb_tree=None
    ) -> torch.Tensor:
        return starting_points_from_rays(points, aabb_tree, rays)

    def forward(
        self,
        rays: torch.Tensor,
        start_point: Optional[torch.Tensor] = None,
        depth_quantiles: Optional[torch.Tensor] = None,
        return_contribution: bool = False,
        max_steps: int = 1024,
        chunk_rays: int = 8192,
    ) -> Tuple:
        del return_contribution, chunk_rays

        # Live attrs (softplus density) so CUDA autograd reaches nn.Parameters
        dens = self.get_primal_density()
        attrs = torch.cat([self.att_dc, self.att_sh, dens], dim=-1)
        v = Voronoi(
            xyz=self.primal_points,
            params=attrs,
            sh_degree=self.sh_degree,
            device=self.device,
        )
        v.adjacency = self.adjacency
        if self.adjacent_offsets is None and self.adjacency is not None:
            self.adjacent_offsets = build_adjacent_offsets(
                self.primal_points.detach(), self.adjacency
            )
        out = cuda_raytrace(
            v,
            rays,
            adjacency=self.adjacency,
            start_idx=start_point,
            adjacent_offsets=self.adjacent_offsets,
            white_bg=False,
            max_steps=max_steps,
        )
        depth = None
        if depth_quantiles is not None:
            depth = torch.zeros(
                *rays.shape[:-1],
                depth_quantiles.shape[-1],
                device=rays.device,
                dtype=torch.float32,
            )
        return out.rgba, depth, None, out.num_intersections, None

    def declare_optimizer(self, args, warmup: int, max_iterations: int) -> None:
        params = [
            {
                "params": self.primal_points,
                "lr": args.points_lr_init,
                "name": "primal_points",
            },
            {
                "params": self.density,
                "lr": args.density_lr_init,
                "name": "density",
            },
            {
                "params": self.att_dc,
                "lr": args.attributes_lr_init,
                "name": "att_dc",
            },
            {
                "params": self.att_sh,
                "lr": args.attributes_lr_init,
                "name": "att_sh",
            },
        ]
        self.optimizer = torch.optim.Adam(params, eps=1e-15)
        self.xyz_scheduler_args = get_cosine_lr_func(
            lr_init=args.points_lr_init,
            lr_final=args.points_lr_final,
            max_steps=args.freeze_points,
        )
        self.den_scheduler_args = get_cosine_lr_func(
            lr_init=args.density_lr_init,
            lr_final=args.density_lr_final,
            warmup_steps=warmup,
            max_steps=max_iterations,
        )
        self.attr_dc_scheduler_args = get_cosine_lr_func(
            lr_init=args.attributes_lr_init,
            lr_final=args.attributes_lr_final,
            max_steps=max_iterations,
        )
        self.attr_rest_scheduler_args = get_cosine_lr_func(
            lr_init=args.sh_factor * args.attributes_lr_init,
            lr_final=args.sh_factor * args.attributes_lr_final,
            warmup_steps=max_iterations // 5,
            max_steps=max_iterations,
        )

    def update_learning_rate(self, iteration: int) -> None:
        for param_group in self.optimizer.param_groups:
            name = param_group["name"]
            if name == "primal_points":
                param_group["lr"] = self.xyz_scheduler_args(iteration)
            elif name == "density":
                param_group["lr"] = self.den_scheduler_args(iteration)
            elif name == "att_dc":
                param_group["lr"] = self.attr_dc_scheduler_args(iteration)
            elif name == "att_sh":
                param_group["lr"] = self.attr_rest_scheduler_args(iteration)

    def save_pt(self, pt_path: str | Path) -> None:
        scene_data = {
            "xyz": self.primal_points.detach().float().cpu(),
            "density": self.density.detach().float().cpu(),
            "color_dc": self.att_dc.detach().float().cpu(),
            "color_sh": self.att_sh.detach().float().cpu(),
            "adjacency": self.adjacency.indices.cpu().long(),
            "adjacency_offsets": self.adjacency.offsets.cpu().long(),
        }
        Path(pt_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(scene_data, pt_path)
