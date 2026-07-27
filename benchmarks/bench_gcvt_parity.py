#!/usr/bin/env python3
"""gCVT-3D parity and performance benchmark.

Runs the upstream gcvt3d reference binary and the voronoi_utils port on
matched configurations, then compares outputs under a tolerance-based parity
rule and reports timing breakdowns.

Usage
-----
    python benchmarks/bench_gcvt_parity.py [--size S] [--points N]
                                            [--depth D] [--max-iter I]
                                            [--gcvt3d-bin PATH]
                                            [--repeats R]
                                            [--no-ref]   # skip reference binary

Default parity case: size=128, points=1000, depth=1, max-iter=200.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch

# ── Locate voronoi_utils ──────────────────────────────────────────────────────
_REPO_ROOT = Path(__file__).resolve().parents[1].parent  # /mnt/data/research
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from voronoi_utils.cuda._ext import get_ext
from voronoi_utils.cuda.Voronoi import Voronoi
from voronoi_utils.cuda.gcvt import optimize_gcvt3d

# Default path to upstream reference binary
_GCVT3D_DEFAULT = str(
    Path(__file__).resolve().parents[2]
    / "gCentroidal-Voronoi-Tessellation"
    / "gCVT-3D"
    / "gcvt3d"
)

# ── Helpers ───────────────────────────────────────────────────────────────────

MARKER_NP = np.int32(-2147483648)


def decode_sites_np(labels: np.ndarray, S: int) -> tuple[np.ndarray, np.ndarray]:
    """Decode label volume → site grid coords (K,3) int32 and cell volumes (K,) int32."""
    flat = labels.flatten().astype(np.int32)
    idx  = np.arange(len(flat), dtype=np.int64)
    mask = flat != MARKER_NP
    flat = flat[mask]
    idx  = idx[mask]

    notsite = (flat >> 31) & 1
    flat = flat[notsite == 0]
    idx  = idx[notsite == 0]

    sx = (flat >> 20) & 0x3ff
    sy = (flat >> 10) & 0x3ff
    sz = flat & 0x3ff

    tx = idx % S
    ty = (idx // S) % S
    tz = idx // (S * S)

    is_site_voxel = (tx == sx) & (ty == sy) & (tz == sz)
    sx = sx[is_site_voxel]; sy = sy[is_site_voxel]; sz = sz[is_site_voxel]
    site_xyz = np.stack([sx, sy, sz], axis=1)  # (K, 3)

    # Cell volumes: count voxels per site using their encoded label
    all_x = (flat >> 20) & 0x3ff
    all_y = (flat >> 10) & 0x3ff
    all_z =  flat        & 0x3ff
    site_code_all = all_x * S * S + all_y * S + all_z
    site_code_self = sx * S * S + sy * S + sz

    from collections import Counter
    vol_map = Counter(site_code_all.tolist())
    vols = np.array([vol_map.get(int(c), 0) for c in site_code_self], dtype=np.int32)

    # Sort for deterministic comparison
    order = np.lexsort((site_xyz[:, 2], site_xyz[:, 1], site_xyz[:, 0]))
    return site_xyz[order], vols[order]


def run_reference(gcvt3d_bin: str, S: int, N: int, depth: int, max_iter: int,
                  export_dir: str) -> dict:
    """Run upstream gcvt3d binary and return parsed results."""
    cmd = [
        gcvt3d_bin,
        "--size", str(S),
        "--points", str(N),
        "--depth", str(depth),
        "--max-iter", str(max_iter),
        "--export", export_dir,
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    wall_ms = (time.perf_counter() - t0) * 1e3
    if proc.returncode != 0:
        raise RuntimeError(f"gcvt3d failed (exit {proc.returncode}):\n{proc.stderr}")

    # Parse gcvt_finished line
    elapsed_ms = None
    for line in proc.stdout.splitlines() + proc.stderr.splitlines():
        if "gCVT finished in" in line:
            try:
                # e.g. "gCVT finished in 90.5 ms"
                after = line.split("gCVT finished in", 1)[1]
                elapsed_ms = float(after.split("ms")[0].strip())
            except Exception:
                pass

    meta_path = Path(export_dir) / "meta.json"
    with open(meta_path) as f:
        meta = json.load(f)

    labels_path = Path(export_dir) / "labels_i32.bin"
    labels = np.fromfile(str(labels_path), dtype=np.int32).reshape(S, S, S)
    sites_path = Path(export_dir) / "sites.csv"

    # Parse sites.csv
    ref_sites = []
    with open(sites_path) as f:
        next(f)  # header
        for line in f:
            code, x, y, z, vol = line.strip().split(",")
            ref_sites.append((int(x), int(y), int(z), int(vol)))

    ref_xyz   = np.array([(r[0], r[1], r[2]) for r in ref_sites], dtype=np.int32)
    ref_vols  = np.array([r[3] for r in ref_sites], dtype=np.int32)
    order     = np.lexsort((ref_xyz[:, 2], ref_xyz[:, 1], ref_xyz[:, 0]))
    ref_xyz   = ref_xyz[order]; ref_vols = ref_vols[order]

    return {
        "labels":     labels,
        "sites_xyz":  ref_xyz,
        "cell_vols":  ref_vols,
        "elapsed_ms": elapsed_ms,
        "wall_ms":    wall_ms,
        "meta":       meta,
        "stdout":     proc.stdout,
    }


def run_vu(S: int, N: int, depth: int, max_iter: int,
           repeats: int = 3) -> dict:
    """Run voronoi_utils gCVT port and return results."""
    density = torch.ones(S, S, S, device="cuda", dtype=torch.float32)
    v = Voronoi(xyz=torch.zeros(N, 3))

    # Warmup
    _ = optimize_gcvt3d(density, v, depth=depth, max_iter=max_iter,
                        return_labels=True)
    torch.cuda.synchronize()

    times_ms = []
    result = None
    for _ in range(repeats):
        result = optimize_gcvt3d(density, v, depth=depth, max_iter=max_iter,
                                 return_labels=True,
                                 grid_spacing=1.0,
                                 grid_origin=torch.zeros(3))
        times_ms.append(result.elapsed_ms)

    labels_np = result.labels.cpu().numpy().astype(np.int32).reshape(S, S, S)
    sites_xyz, cell_vols = decode_sites_np(labels_np, S)

    return {
        "labels":       labels_np,
        "sites_xyz":    sites_xyz,
        "cell_vols":    cell_vols,
        "elapsed_ms":   times_ms[-1],
        "elapsed_min":  min(times_ms),
        "num_iterations": result.num_iterations,
        "energy":         result.energy,
        "times_ms":     times_ms,
        "result":       result,
    }


def compare(ref: dict, vu: dict, S: int, N: int) -> dict:
    """Compare reference and voronoi_utils outputs. Returns a summary dict."""
    sep = "─" * 60

    print(f"\n{sep}")
    print("PARITY REPORT")
    print(sep)

    # ── Site count ──
    n_ref = len(ref["sites_xyz"])
    n_vu  = len(vu["sites_xyz"])
    print(f"  sites found:  ref={n_ref}  vu={n_vu}  "
          f"(requested={N}, diff={n_vu - n_ref:+d})")

    # ── Label volume: exact comparison ──
    if ref["labels"].shape == vu["labels"].shape:
        exact_labels = np.array_equal(ref["labels"], vu["labels"])
        diff_count   = int(np.sum(ref["labels"] != vu["labels"]))
        pct          = 100.0 * diff_count / ref["labels"].size
        print(f"  labels exact: {exact_labels}  "
              f"(differing voxels: {diff_count} / {ref['labels'].size} = {pct:.3f}%)")
    else:
        exact_labels = False
        print("  labels exact: False (shape mismatch)")

    # ── Site coordinates: tolerance-based ──
    n_common = min(n_ref, n_vu)
    if n_common > 0:
        xyz_ref = ref["sites_xyz"][:n_common].astype(float)
        xyz_vu  = vu["sites_xyz"][:n_common].astype(float)
        err     = np.linalg.norm(xyz_ref - xyz_vu, axis=1)
        print(f"  site coord L2 err: mean={err.mean():.3f}  "
              f"max={err.max():.3f}  (grid units)")
        exact_sites = bool(np.all(err == 0))
        print(f"  sites exact: {exact_sites}")

        vol_ref = ref["cell_vols"][:n_common].astype(float)
        vol_vu  = vu["cell_vols"][:n_common].astype(float)
        vol_err = np.abs(vol_ref - vol_vu)
        print(f"  cell_vol err: mean={vol_err.mean():.2f}  max={vol_err.max():.0f}")
    else:
        exact_sites = False
        print("  (no common sites to compare)")

    # ── Iteration count ──
    ref_iter_str = ref["meta"].get("max_iter", "?")
    vu_iters = vu["num_iterations"]
    print(f"  iterations:   ref={ref_iter_str}  vu={vu_iters}")

    # ── Energy ──
    print(f"  energy:       ref=N/A  vu={vu['energy']:.4f}")

    # ── Timing ──
    ref_ms = ref.get("elapsed_ms")
    ref_ms_str = f"{ref_ms:.1f}" if ref_ms is not None else "N/A"
    print(f"\n  TIMING:")
    print(f"    ref  gcvt_finished : {ref_ms_str} ms  (wall: {ref['wall_ms']:.0f} ms)")
    print(f"    vu   elapsed       : {vu['elapsed_ms']:.1f} ms  "
          f"(best of {len(vu['times_ms'])}: {vu['elapsed_min']:.1f} ms)")
    if ref_ms:
        ratio = vu["elapsed_ms"] / ref_ms
        print(f"    speedup (ref/vu)  : {1/ratio:.2f}x  "
              f"(vu is {'faster' if ratio < 1 else 'slower'} by {abs(1-ratio)*100:.1f}%)")

    print(sep)
    verdict = "PASS" if exact_labels else ("CLOSE" if exact_sites else "DRIFT")
    print(f"  Verdict: {verdict}")
    print(sep)

    return {
        "exact_labels":  exact_labels,
        "exact_sites":   exact_sites if n_common > 0 else None,
        "diff_voxels":   diff_count if ref["labels"].shape == vu["labels"].shape else -1,
        "n_ref_sites":   n_ref,
        "n_vu_sites":    n_vu,
        "vu_elapsed_ms": vu["elapsed_ms"],
        "ref_elapsed_ms": ref["elapsed_ms"],
        "vu_iters":      vu_iters,
        "verdict":       verdict,
    }


def main():
    ap = argparse.ArgumentParser(description="gCVT-3D parity benchmark")
    ap.add_argument("--size",      type=int, default=128)
    ap.add_argument("--points",    type=int, default=1000)
    ap.add_argument("--depth",     type=int, default=1)
    ap.add_argument("--max-iter",  type=int, default=200)
    ap.add_argument("--gcvt3d-bin", default=_GCVT3D_DEFAULT)
    ap.add_argument("--repeats",   type=int, default=3)
    ap.add_argument("--no-ref",    action="store_true",
                    help="Skip reference binary; only benchmark voronoi_utils")
    ap.add_argument("--cases",     nargs="*",
                    help="Extra cases as 'S:N:D:I', e.g. '256:5000:1:200'")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        print("CUDA not available; aborting.")
        sys.exit(1)

    cases = [(args.size, args.points, args.depth, args.max_iter)]
    if args.cases:
        for c in args.cases:
            parts = c.split(":")
            cases.append((int(parts[0]), int(parts[1]),
                          int(parts[2]) if len(parts) > 2 else 1,
                          int(parts[3]) if len(parts) > 3 else 200))

    for S, N, depth, max_iter in cases:
        print(f"\n{'═'*60}")
        print(f"CASE: size={S}^3  points={N}  depth={depth}  max_iter={max_iter}")
        print('═'*60)

        # ── voronoi_utils run ──
        print("\n[voronoi_utils] running...")
        vu = run_vu(S, N, depth, max_iter, repeats=args.repeats)
        print(f"  elapsed={vu['elapsed_ms']:.1f} ms  "
              f"iters={vu['num_iterations']}  "
              f"energy={vu['energy']:.4f}  "
              f"sites={len(vu['sites_xyz'])}")

        if args.no_ref or not Path(args.gcvt3d_bin).exists():
            if not args.no_ref:
                print(f"\n[reference] binary not found: {args.gcvt3d_bin}")
                print("  Skipping parity check.  Use --no-ref to suppress this warning.")
            print("\n[standalone benchmark]")
            print(f"  vu best of {args.repeats}: {vu['elapsed_min']:.1f} ms  "
                  f"all: {[f'{t:.1f}' for t in vu['times_ms']]}")
            continue

        # ── reference run ──
        print("\n[reference] running gcvt3d binary...")
        with tempfile.TemporaryDirectory() as tmp:
            try:
                ref = run_reference(args.gcvt3d_bin, S, N, depth, max_iter, tmp)
            except Exception as e:
                print(f"  Reference failed: {e}")
                continue
        ref_ms_str = f"{ref['elapsed_ms']:.1f}" if ref['elapsed_ms'] else "N/A"
        print(f"  elapsed={ref_ms_str} ms  "
              f"sites={len(ref['sites_xyz'])}")

        # ── compare ──
        compare(ref, vu, S, N)


if __name__ == "__main__":
    main()
