#pragma once
// gCVT-3D: 3D Centroidal Voronoi Tessellation via Parallel Banding Algorithm
// Ported from https://github.com/orzzzjq/gCentroidal-Voronoi-Tessellation
// Original: MIT License, Copyright (c) 2020 Zheng Jiaqi @NUSComputing

#include <cuda_runtime.h>
#include <cstdint>

namespace vu_gcvt {

struct GCVTConfig {
    int grid_size;   // S; must be >= 64 and S % 32 == 0, max 1023 (10-bit)
    int n_points;    // number of sites
    int depth;       // multiscale depth; 0 = single scale
    int max_iter;    // max Lloyd iterations per scale
};

struct GCVTBuffers {
    int   *textures[2];  // ping-pong Voronoi label volumes [S^3]
    float *density[10];  // mip-pyramid float32
    float *totalX, *totalY, *totalZ, *totalW; // centroid accumulators [S^3]
    float *energyTex;    // temp energy volume [S^3]
    float *energyScalar; // device scalar for reduction output
    int    texSize;      // current "base" size (halved during multiscale)
    int    buffer;       // ping-pong index (0 or 1)
    // Named pointers matching upstream cvtVoronoi / cvtTemp convention
    // These are set by gcvt_alloc and swapped by CVT routines instead of
    // using only the buffer index, ensuring PBA / centroid read the right buffer.
    int   *voronoi;      // always points to current Voronoi volume
    int   *temp;         // always points to scratch / temp buffer
};

// Per-call site-seeding options: either supply host-side int32 label volume
// (encoded) or raw PRNG seed (uses same algorithm as upstream).
struct GCVTSeedMode {
    // If seed_volume != nullptr, use it directly (N^3 int32, host pointer).
    // Otherwise run upstream CPU PRNG with 'rng_seed' (default 0).
    const int32_t *seed_volume; // may be nullptr
    unsigned long  rng_seed;    // used only when seed_volume == nullptr
};

// Allocate all GPU buffers for the given grid_size.
GCVTBuffers *gcvt_alloc(int grid_size);
void         gcvt_free(GCVTBuffers *buf);

// Run the full multiscale gCVT iteration.
// density_d: device float32[S^3] (monotone non-negative)
// seed:      how to initialise sites (CPU PRNG or pre-built volume)
// output_d:  device int32[S^3] output label volume (written in-place)
// Returns final energy and iteration count.
void gcvt_run(GCVTBuffers       *buf,
              const float       *density_d,
              const GCVTSeedMode &seed,
              int32_t           *output_d,    // device
              int32_t           *host_tmp,    // host scratch [S^3]
              GCVTConfig         cfg,
              float             *energy_out,
              int               *iter_out);

// Decode an encoded label volume on the host and produce unique site
// integer coordinates.  Returns number of unique sites found.
// labels: host int32[S^3]; sites_xyz_out: host int32[N*3] pre-allocated.
int gcvt_decode_sites(const int32_t *labels, int S, int max_sites,
                      int32_t *sites_xyz_out);

}  // namespace vu_gcvt

// Pybind-visible entry points (declared in bindings.cpp).
namespace vu_cuda {

// Run gCVT and return: (labels [S,S,S] int32, sites_xyz [K,3] int32,
//                       energy float, n_iter int)
// density:   (S,S,S) float32 CUDA tensor
// n_points:  number of sites
// depth, max_iter: multiscale params
// seed_xyz:  optional (N,3) int32 CUDA or CPU tensor with initial grid coords;
//            if empty / not provided, use upstream CPU PRNG
std::tuple<at::Tensor, at::Tensor, float, int>
launch_gcvt_run(at::Tensor density, int n_points,
                int depth, int max_iter,
                at::Tensor seed_xyz);  // may be empty

}  // namespace vu_cuda
