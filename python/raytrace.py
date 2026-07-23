"""Python-API raytrace: vanilla PyTorch on CUDA (no radfoam / no custom CUDA ext).

engine:
  - "pytorch" / "torch" / "vanilla" / "cuda" (default): face-walk in pure PyTorch
"""

from __future__ import annotations

from typing import Optional, Tuple, Union

import torch

from voronoi_utils.common.types import AdjacencyCSR, RayBatch, TraceResult

from .Voronoi import Voronoi
from .build_adjacency import build_adjacency
from .sh import sh_coefficients, sh_dimension


def raytrace(
    voronoi: Voronoi,
    rays: Union[torch.Tensor, RayBatch],
    adjacency: Optional[AdjacencyCSR] = None,
    start_idx: Optional[torch.Tensor] = None,
    engine: str = "pytorch",
    sh_degree: Optional[int] = None,
    attr_dtype: torch.dtype = torch.float16,
    weight_threshold: float = 1e-3,
    max_steps: int = 1024,
    white_bg: bool = False,
    chunk_rays: int = 16384,
) -> TraceResult:
    del attr_dtype
    engine = engine.lower()
    if adjacency is None:
        adjacency = build_adjacency(voronoi, source="auto")

    if engine in ("cuda", "native", "ext"):
        from voronoi_utils.cuda.raytrace import raytrace as cuda_raytrace

        return cuda_raytrace(
            voronoi,
            rays,
            adjacency=adjacency,
            start_idx=start_idx,
            sh_degree=sh_degree,
            weight_threshold=weight_threshold,
            max_steps=max_steps,
            white_bg=white_bg,
        )

    if engine in ("pytorch", "torch", "vanilla", "radfoam", "triton", "pytorch_cuda"):
        return _raytrace_pytorch(
            voronoi,
            rays,
            adjacency=adjacency,
            start_idx=start_idx,
            sh_degree=sh_degree if sh_degree is not None else voronoi.sh_degree,
            weight_threshold=weight_threshold,
            max_steps=max_steps,
            white_bg=white_bg,
            chunk_rays=chunk_rays,
        )

    raise ValueError(f"Unknown engine: {engine}. Use 'cuda' or 'pytorch'.")


def _nn_start_bruteforce(points: torch.Tensor, origins: torch.Tensor) -> torch.Tensor:
    n = origins.shape[0]
    out = torch.empty(n, device=origins.device, dtype=torch.long)
    chunk = 4096
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        d = torch.cdist(origins[s:e], points)
        out[s:e] = d.argmin(dim=-1)
    return out


def _nn_start_unique_cameras(
    points: torch.Tensor, origins: torch.Tensor
) -> torch.Tensor:
    unique_cameras, inverse = torch.unique(origins, dim=0, return_inverse=True)
    nn_inds = _nn_start_bruteforce(points, unique_cameras)
    return nn_inds[inverse]


def _pad_adjacency(
    adjacency: AdjacencyCSR, device: torch.device
) -> Tuple[torch.Tensor, int]:
    off = adjacency.offsets.to(device=device, dtype=torch.long)
    idx = adjacency.indices.to(device=device, dtype=torch.long)
    n = int(off.numel() - 1)
    deg = off[1:] - off[:-1]
    d_max = int(deg.max().item()) if n > 0 else 1
    d_max = max(d_max, 1)
    arange = torch.arange(d_max, device=device, dtype=torch.long).unsqueeze(0)
    mask = arange < deg.unsqueeze(1)
    flat = (off[:-1].unsqueeze(1) + arange).clamp(0, max(idx.numel() - 1, 0))
    gathered = idx[flat] if idx.numel() > 0 else torch.zeros_like(flat)
    neighbors = torch.where(mask, gathered, torch.full_like(gathered, -1))
    return neighbors, d_max


def _cached_topology(
    voronoi: Voronoi, adjacency: AdjacencyCSR, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    cache = getattr(voronoi, "_vu_pytorch_topo", None)
    points = voronoi.xyz.contiguous().float()
    sig = (
        adjacency.indices.data_ptr(),
        adjacency.offsets.data_ptr(),
        points.data_ptr(),
        int(points.shape[0]),
        str(device),
    )
    if cache is not None and cache.get("sig") == sig:
        return cache["neighbors"], cache["points"], cache["offsets"]

    neighbors, _ = _pad_adjacency(adjacency, device)
    points_d = points.to(device=device, dtype=torch.float32)
    nb_safe = neighbors.clamp_min(0)
    offsets = points_d[nb_safe] - points_d.unsqueeze(1)
    offsets = torch.where(
        neighbors.unsqueeze(-1) >= 0, offsets, torch.zeros_like(offsets)
    )
    voronoi._vu_pytorch_topo = {
        "sig": sig,
        "neighbors": neighbors,
        "points": points_d,
        "offsets": offsets,
    }
    return neighbors, points_d, offsets


def _resolve_starts(
    voronoi: Voronoi,
    flat: torch.Tensor,
    start_idx: Optional[torch.Tensor],
) -> torch.Tensor:
    if start_idx is not None:
        return start_idx.reshape(-1).to(device=flat.device, dtype=torch.long)
    from voronoi_utils.common.starts import starting_points_from_rays

    return (
        starting_points_from_rays(voronoi.xyz, None, flat)
        .reshape(-1)
        .long()
    )


def _raytrace_pytorch(
    voronoi: Voronoi,
    rays: Union[torch.Tensor, RayBatch],
    adjacency: AdjacencyCSR,
    start_idx: Optional[torch.Tensor],
    sh_degree: int,
    weight_threshold: float,
    max_steps: int,
    white_bg: bool,
    chunk_rays: int,
) -> TraceResult:
    if isinstance(rays, RayBatch):
        ray_t = rays.rays
        if start_idx is None:
            start_idx = rays.start_idx
    else:
        ray_t = rays

    if not ray_t.is_cuda:
        raise RuntimeError(
            "raytrace expects rays on a CUDA device (vanilla PyTorch CUDA)."
        )

    shape = ray_t.shape[:-1]
    flat_all = ray_t.reshape(-1, 6).contiguous().float()
    n_rays = flat_all.shape[0]
    device = flat_all.device

    attrs = voronoi.attributes(attr_dtype=torch.float32)
    if not attrs.requires_grad:
        attrs = attrs.contiguous()
    # Neighbor index table can be cached; offsets must track points when training
    neighbors, points_f, offsets_f = _cached_topology(voronoi, adjacency, device)
    if voronoi.xyz.requires_grad:
        points_f = voronoi.xyz.float()
        nb_safe = neighbors.clamp_min(0)
        offsets_f = points_f[nb_safe] - points_f.unsqueeze(1)
        offsets_f = torch.where(
            neighbors.unsqueeze(-1) >= 0, offsets_f, torch.zeros_like(offsets_f)
        )
    bands = sh_dimension(sh_degree)
    start_all = _resolve_starts(voronoi, flat_all, start_idx)

    rgba = torch.zeros(n_rays, 4, device=device, dtype=torch.float32)
    n_isect = torch.zeros(n_rays, device=device, dtype=torch.int32)
    big = torch.tensor(1e30, device=device, dtype=torch.float32)

    for s0 in range(0, n_rays, chunk_rays):
        s1 = min(s0 + chunk_rays, n_rays)
        flat = flat_all[s0:s1]
        start = start_all[s0:s1]
        r = s1 - s0

        origins = flat[:, :3]
        dirs = flat[:, 3:6]
        dirs = dirs / dirs.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        sh_basis = sh_coefficients(dirs, sh_degree)

        cur = start.clone()
        t0 = torch.zeros(r, device=device, dtype=torch.float32)
        T = torch.ones(r, device=device, dtype=torch.float32)
        acc = torch.zeros(r, 3, device=device, dtype=torch.float32)
        steps = torch.zeros(r, device=device, dtype=torch.int32)
        alive = torch.arange(r, device=device, dtype=torch.long)

        for _ in range(max_steps):
            if alive.numel() == 0:
                break
            alive = alive[T[alive] > weight_threshold]
            if alive.numel() == 0:
                break

            a = alive
            n_alive = a.numel()
            cur_a = cur[a]
            o_a = origins[a]
            d_a = dirs[a]
            t0_a = t0[a]
            T_a = T[a]
            sh_a = sh_basis[a]

            nb = neighbors[cur_a]
            valid = nb >= 0
            nx = offsets_f[cur_a]
            px = points_f[cur_a]
            fx = px.unsqueeze(1) + 0.5 * nx

            dp = (nx * d_a.unsqueeze(1)).sum(dim=-1)
            numer = ((fx - o_a.unsqueeze(1)) * nx).sum(dim=-1)
            t_face = numer / (dp + 1e-20)
            cand = valid & (dp > 0.0)
            t_masked = t_face.masked_fill(~cand, big)
            t1, fi = t_masked.min(dim=-1)
            next_idx = nb.gather(1, fi.unsqueeze(1)).squeeze(1)
            found = cand.any(dim=-1)

            dens = attrs[cur_a, -1]
            sh_c = attrs[cur_a, : bands * 3].view(n_alive, bands, 3)
            rgb = 0.5 + (sh_a.unsqueeze(-1) * sh_c).sum(dim=1)
            rgb = torch.where(
                dens.unsqueeze(-1) > 1e-6, rgb.clamp_min(0.0), 0.5
            )

            dt = (t1 - t0_a).clamp_min(0.0)
            alpha = 1.0 - torch.exp(-dens * dt)
            w = T_a * alpha
            contrib = w.unsqueeze(-1) * rgb
            acc[a] = acc[a] + torch.where(found.unsqueeze(-1), contrib, 0.0)
            T_new = torch.where(found, T_a * (1.0 - alpha), T_a)
            T[a] = T_new
            t0[a] = torch.where(found, torch.maximum(t0_a, t1), t0_a)
            cur[a] = torch.where(found, next_idx.clamp_min(0), cur_a)
            steps[a] = steps[a] + found.to(torch.int32)
            alive = a[found & (T_new > weight_threshold)]

        opacity = 1.0 - T
        rgb_out = acc
        if white_bg:
            rgb_out = rgb_out + T.unsqueeze(-1)
        rgba[s0:s1, :3] = rgb_out
        rgba[s0:s1, 3] = opacity
        n_isect[s0:s1] = steps

    return TraceResult(
        rgba=rgba.reshape(*shape, 4),
        num_intersections=n_isect.reshape(*shape),
    )
