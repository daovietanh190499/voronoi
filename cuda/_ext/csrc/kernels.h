#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace vu_cuda {

// Face-walk OOB pad for half4 adjacent offsets (must match radfoam +32).
constexpr int kAdjacentOffsetPad = 32;

struct TraceConfig {
  float weight_threshold;
  int max_steps;
  int sh_degree;
  int attr_dim;
  int white_bg;
  int flush_last_cell;  // backward: also flush grad of the last visited cell
};

struct CameraConfig {
  float position[3];
  float forward[3];
  float right[3];
  float up[3];
  float fov;
  int width;
  int height;
};

// Quality / train path. adj_diff may be nullptr (then loads neighbor points).
// When non-null, adj_diff is [E,4] float16 packed offsets (dx,dy,dz,0).
void launch_raytrace_forward(
    const float *rays, const float *points, const float *attrs,
    const int32_t *adj_idx, const int32_t *adj_off, const int32_t *start,
    const __half *adj_diff, float *rgba_out, int32_t *n_isect_out, int n_rays,
    int n_points, TraceConfig cfg, cudaStream_t stream);

void launch_raytrace_backward(
    const float *rays, const float *points, const float *attrs,
    const int32_t *adj_idx, const int32_t *adj_off, const int32_t *start,
    const __half *adj_diff, const float *rgba, const float *grad_rgba,
    float *points_grad, float *attrs_grad, int n_rays, int n_points,
    TraceConfig cfg, cudaStream_t stream);

// Official-style FPS path: on-device pinhole rays + half attrs + half4 offsets.
void launch_trace_benchmark(
    const float *points, const __half *attrs_half, const int32_t *adj_idx,
    const int32_t *adj_off, const __half *adj_diff, const int32_t *start_point,
    uint32_t *rgba8_out, CameraConfig cam, TraceConfig cfg,
    cudaStream_t stream);

// Recompute packed half4 neighbor offsets from the *current* point positions.
// out must hold (n_edges + kAdjacentOffsetPad) rows of 4 halves (pad zeroed by
// caller). One thread per edge.
void launch_build_adjacent_diff(const float *points, const int32_t *adj_idx,
                                const int32_t *adj_off, __half *out,
                                int n_points, int n_edges, cudaStream_t stream);

void launch_nearest_sites(const float *points, const float *queries,
                          int32_t *out_idx, int n_points, int n_queries,
                          cudaStream_t stream);

}  // namespace vu_cuda
