"""CUDA raytrace with autograd (native extension, no radfoam)."""

from __future__ import annotations

from typing import Dict, List, Optional, Union

import torch

from voronoi_utils.common.starts import starting_points_from_rays
from voronoi_utils.common.types import AdjacencyCSR, RayBatch, TraceResult

from .Voronoi import Voronoi
from .build_adjacency import build_adjacency
from ._ext import get_ext


def build_adjacent_offsets(
    points: torch.Tensor,
    adjacency: AdjacencyCSR,
    chunk: int = 1_000_000,
    pad: int = 32,
) -> torch.Tensor:
    """Packed half4 neighbor offsets (dx,dy,dz,0), same layout as radfoam.

    Rows are ``points[neighbor] - points[site]`` for every CSR edge, plus ``pad``
    zero rows so face-chunk OOB loads are safe (+32 like radfoam).

    NOTE: these offsets depend on the *current* point positions. If points move
    (training) they must be recomputed before every trace -- radfoam does this
    inside every forward/backward (``prefetch_adjacent_diff``). ``raytrace`` does
    it automatically when ``refresh_offsets=True`` (default).
    """
    del chunk
    assert pad == 32, "pad is fixed by the CUDA kernel"
    return get_ext().build_adjacent_diff(
        points.detach().float().contiguous(),
        adjacency.indices.to(torch.int32).contiguous(),
        adjacency.offsets.to(torch.int32).contiguous(),
    )


def nearest_sites(points: torch.Tensor, queries: torch.Tensor) -> torch.Tensor:
    ext = get_ext()
    return ext.nearest_sites(points, queries)


class _TraceVoronoiFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        points,
        attrs,
        adj_idx,
        adj_off,
        rays,
        start,
        adj_diff,
        sh_degree,
        weight_threshold,
        max_steps,
        white_bg,
        flush_last_cell=False,
    ):
        ext = get_ext()
        rgba, n_isect = ext.raytrace_forward(
            points.contiguous(),
            attrs.contiguous(),
            adj_idx.contiguous(),
            adj_off.contiguous(),
            rays.contiguous(),
            start.contiguous(),
            adj_diff,
            int(sh_degree),
            float(weight_threshold),
            int(max_steps),
            bool(white_bg),
        )
        # Keep adj_diff for a matching face-walk in backward
        if adj_diff is not None:
            ctx.save_for_backward(
                points, attrs, adj_idx, adj_off, rays, start, rgba, adj_diff
            )
            ctx.has_adj_diff = True
        else:
            ctx.save_for_backward(
                points, attrs, adj_idx, adj_off, rays, start, rgba
            )
            ctx.has_adj_diff = False
        ctx.sh_degree = int(sh_degree)
        ctx.weight_threshold = float(weight_threshold)
        ctx.max_steps = int(max_steps)
        ctx.white_bg = bool(white_bg)
        ctx.flush_last_cell = bool(flush_last_cell)
        return rgba, n_isect

    @staticmethod
    def backward(ctx, grad_rgba, grad_n_isect):
        del grad_n_isect
        saved = ctx.saved_tensors
        points, attrs, adj_idx, adj_off, rays, start, rgba = saved[:7]
        adj_diff = saved[7] if ctx.has_adj_diff else None
        if grad_rgba is None:
            return (None,) * 12
        ext = get_ext()
        points_grad, attrs_grad = ext.raytrace_backward(
            points,
            attrs,
            adj_idx,
            adj_off,
            rays,
            start,
            rgba,
            grad_rgba.contiguous(),
            adj_diff,
            ctx.sh_degree,
            ctx.weight_threshold,
            ctx.max_steps,
            ctx.white_bg,
            ctx.flush_last_cell,
        )
        # radfoam parity: non-finite grads (degenerate faces) are dropped
        points_grad = torch.nan_to_num(points_grad, nan=0.0, posinf=0.0, neginf=0.0)
        attrs_grad = torch.nan_to_num(attrs_grad, nan=0.0, posinf=0.0, neginf=0.0)
        return (
            points_grad,
            attrs_grad,
            None,
            None,
            None,
            None,
            None,  # adj_diff
            None,
            None,
            None,
            None,
            None,
        )


def raytrace(
    voronoi: Voronoi,
    rays: Union[torch.Tensor, RayBatch],
    adjacency: Optional[AdjacencyCSR] = None,
    start_idx: Optional[torch.Tensor] = None,
    adjacent_offsets: Optional[torch.Tensor] = None,
    sh_degree: Optional[int] = None,
    attr_dtype: torch.dtype = torch.float16,
    return_contribution: bool = False,
    depth_quantiles: Optional[torch.Tensor] = None,
    compose: bool = True,
    weight_threshold: float = 1e-3,
    max_steps: int = 1024,
    white_bg: bool = False,
    chunk_rays: int = 16384,
    flush_last_cell: bool = False,
    refresh_offsets: bool = True,
) -> TraceResult:
    """Trace with native CUDA kernels (+ autograd on points/attrs).

    Pass ``adjacent_offsets`` (half4 from ``build_adjacent_offsets``) to use the
    packed-offset face walk (same idea as radfoam ``trace_benchmark``).
    """
    del return_contribution, depth_quantiles, compose, chunk_rays, attr_dtype
    if isinstance(rays, RayBatch):
        ray_t = rays.rays
        if start_idx is None:
            start_idx = rays.start_idx
    else:
        ray_t = rays

    if adjacency is None:
        adjacency = build_adjacency(voronoi, source="auto")

    points = voronoi.xyz.float().contiguous()
    attrs = voronoi.attributes(attr_dtype=torch.float32).contiguous()
    sh_degree = int(sh_degree if sh_degree is not None else voronoi.sh_degree)

    shape = ray_t.shape[:-1]
    flat = ray_t.reshape(-1, 6).contiguous().float()
    if start_idx is None:
        with torch.no_grad():
            start = starting_points_from_rays(
                points.detach(),
                None,
                flat,
                nn_fn=lambda pts, q: nearest_sites(pts, q).long(),
            ).reshape(-1)
    else:
        start = start_idx.reshape(-1)

    adj_diff = None
    if adjacent_offsets is not None:
        if refresh_offsets:
            # Offsets cached at triangulation time go stale as points move
            # (this was the main quality bug vs radfoam): rebuild from current xyz.
            adj_diff = build_adjacent_offsets(points.detach(), adjacency)
        else:
            adj_diff = adjacent_offsets.contiguous().to(torch.half)

    rgba, n_isect = _TraceVoronoiFn.apply(
        points,
        attrs,
        adjacency.indices.to(torch.int32).contiguous(),
        adjacency.offsets.to(torch.int32).contiguous(),
        flat,
        start.to(torch.int32).contiguous(),
        adj_diff,
        sh_degree,
        float(weight_threshold),
        int(max_steps),
        bool(white_bg),
        bool(flush_last_cell),
    )
    return TraceResult(
        rgba=rgba.reshape(*shape, 4),
        num_intersections=n_isect.reshape(*shape),
    )


def trace_benchmark(
    voronoi: Voronoi,
    cameras: List[Dict],
    start_points: torch.Tensor,
    adjacency: Optional[AdjacencyCSR] = None,
    adjacent_offsets: Optional[torch.Tensor] = None,
    attr_dtype: torch.dtype = torch.float16,
    weight_threshold: float = 0.05,
    max_steps: int = 1024,
    n_reps: int = 5,
    warmup: bool = True,
) -> float:
    """FPS via native camera kernel (half attrs + half4 adjacent offsets)."""
    if adjacency is None:
        adjacency = build_adjacency(voronoi, source="auto")
    device = voronoi.xyz.device
    points = voronoi.xyz.float().contiguous()
    attrs = voronoi.attributes(attr_dtype=attr_dtype).contiguous()
    if adjacent_offsets is None:
        adjacent_offsets = build_adjacent_offsets(points, adjacency)
    else:
        adjacent_offsets = adjacent_offsets.contiguous().to(torch.half)
        # Ensure +32 pad for OOB face-chunk loads.
        n_edges = int(adjacency.indices.shape[0])
        if adjacent_offsets.shape[0] < n_edges + 32:
            pad_n = n_edges + 32 - adjacent_offsets.shape[0]
            adjacent_offsets = torch.cat(
                [
                    adjacent_offsets,
                    torch.zeros(
                        (pad_n, 4),
                        device=adjacent_offsets.device,
                        dtype=torch.half,
                    ),
                ],
                dim=0,
            )

    adj_idx = adjacency.indices.to(torch.int32).contiguous()
    adj_off = adjacency.offsets.to(torch.int32).contiguous()
    sh_degree = int(voronoi.sh_degree)
    ext = get_ext()

    # Host cameras + reusable outputs prepared outside the timed region.
    cam_host = []
    outs = []
    starts = []
    for i, cam in enumerate(cameras):
        w = int(cam["width"])
        h = int(cam["height"])
        cam_host.append(
            {
                "position": cam["position"]
                .detach()
                .to(device="cpu", dtype=torch.float32)
                .reshape(3)
                .contiguous(),
                "forward": cam["forward"]
                .detach()
                .to(device="cpu", dtype=torch.float32)
                .reshape(3)
                .contiguous(),
                "right": cam["right"]
                .detach()
                .to(device="cpu", dtype=torch.float32)
                .reshape(3)
                .contiguous(),
                "up": cam["up"]
                .detach()
                .to(device="cpu", dtype=torch.float32)
                .reshape(3)
                .contiguous(),
                "fov": float(cam["fov"]),
                "width": w,
                "height": h,
            }
        )
        outs.append(
            torch.empty((h, w), dtype=torch.uint32, device=device)
        )
        sp = start_points[i].to(device=device, dtype=torch.int32).reshape(-1)
        if sp.numel() != 1:
            sp = sp[:1]
        starts.append(sp.contiguous())

    def _run_once():
        for i, cam in enumerate(cam_host):
            ext.trace_benchmark(
                points,
                attrs,
                adj_idx,
                adj_off,
                adjacent_offsets,
                cam["position"],
                cam["forward"],
                cam["right"],
                cam["up"],
                cam["fov"],
                cam["width"],
                cam["height"],
                starts[i],
                sh_degree,
                float(weight_threshold),
                int(max_steps),
                outs[i],
            )

    torch.cuda.synchronize()
    if warmup:
        _run_once()
        torch.cuda.synchronize()
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    start_event.record()
    for _ in range(n_reps):
        _run_once()
    end_event.record()
    torch.cuda.synchronize()
    total_ms = start_event.elapsed_time(end_event)
    return n_reps * len(cameras) / (total_ms / 1000.0)
