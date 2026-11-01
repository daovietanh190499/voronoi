#include "kernels.h"

#include <cmath>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace vu_cuda {
namespace {

constexpr int kFaceChunk = 4;
constexpr int kAdjPad = 32;

__constant__ float kC0 = 0.28209479177387814f;
__constant__ float kC1 = 0.4886025119029199f;
__constant__ float kC2[5] = {1.0925484305920792f, -1.0925484305920792f,
                             0.31539156525252005f, -1.0925484305920792f,
                             0.5462742152960396f};
__constant__ float kC3[7] = {
    -0.5900435899266435f, 2.890611442640554f,  -0.4570457994644658f,
    0.3731763325901154f,  -0.4570457994644658f, 1.445305721320277f,
    -0.5900435899266435f};

__device__ __forceinline__ float3 make_f3(float x, float y, float z) {
  return make_float3(x, y, z);
}
__device__ __forceinline__ float3 operator-(float3 a, float3 b) {
  return make_f3(a.x - b.x, a.y - b.y, a.z - b.z);
}
__device__ __forceinline__ float3 operator+(float3 a, float3 b) {
  return make_f3(a.x + b.x, a.y + b.y, a.z + b.z);
}
__device__ __forceinline__ float3 operator*(float3 a, float s) {
  return make_f3(a.x * s, a.y * s, a.z * s);
}
__device__ __forceinline__ float dot(float3 a, float3 b) {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}
__device__ __forceinline__ float3 normalize(float3 v) {
  float n = sqrtf(dot(v, v) + 1e-20f);
  return v * (1.f / n);
}

template <int Degree>
__device__ __forceinline__ void eval_sh_basis_t(float3 d, float *basis) {
  float x = d.x, y = d.y, z = d.z;
  basis[0] = kC0;
  if constexpr (Degree > 0) {
    basis[1] = -kC1 * y;
    basis[2] = kC1 * z;
    basis[3] = -kC1 * x;
  }
  if constexpr (Degree > 1) {
    float xx = x * x, yy = y * y, zz = z * z;
    basis[4] = kC2[0] * x * y;
    basis[5] = kC2[1] * y * z;
    basis[6] = kC2[2] * (2.f * zz - xx - yy);
    basis[7] = kC2[3] * x * z;
    basis[8] = kC2[4] * (xx - yy);
  }
  if constexpr (Degree > 2) {
    float xx = x * x, yy = y * y, zz = z * z;
    basis[9] = kC3[0] * y * (3.f * xx - yy);
    basis[10] = kC3[1] * x * y * z;
    basis[11] = kC3[2] * y * (4.f * zz - xx - yy);
    basis[12] = kC3[3] * z * (2.f * zz - 3.f * xx - 3.f * yy);
    basis[13] = kC3[4] * x * (4.f * zz - xx - yy);
    basis[14] = kC3[5] * z * (xx - yy);
    basis[15] = kC3[6] * x * (xx - 3.f * yy);
  }
}

__device__ void eval_sh_basis(float3 d, int degree, float *basis) {
  for (int i = 0; i < 16; ++i)
    basis[i] = 0.f;
  if (degree <= 0) {
    eval_sh_basis_t<0>(d, basis);
  } else if (degree == 1) {
    eval_sh_basis_t<1>(d, basis);
  } else if (degree == 2) {
    eval_sh_basis_t<2>(d, basis);
  } else {
    eval_sh_basis_t<3>(d, basis);
  }
}

__device__ float3 eval_rgb_sh_f(const float *attr, const float *basis, int bands,
                                float dens) {
  float3 rgb = make_f3(0.5f, 0.5f, 0.5f);
  if (dens > 1e-6f) {
    for (int b = 0; b < bands; ++b) {
      float w = basis[b];
      rgb.x += w * attr[b * 3 + 0];
      rgb.y += w * attr[b * 3 + 1];
      rgb.z += w * attr[b * 3 + 2];
    }
  }
  rgb.x = fmaxf(rgb.x, 0.f);
  rgb.y = fmaxf(rgb.y, 0.f);
  rgb.z = fmaxf(rgb.z, 0.f);
  return rgb;
}

template <int Degree>
__device__ __forceinline__ float3 eval_rgb_sh_h_t(const __half *attr,
                                                  const float *basis,
                                                  float dens) {
  constexpr int bands = (Degree + 1) * (Degree + 1);
  constexpr int sh_dim = 3 * bands;
  if (dens <= 1e-6f)
    return make_f3(0.f, 0.f, 0.f);
  float3 rgb = make_f3(0.5f, 0.5f, 0.5f);
  float *rgb_ch = &rgb.x;
#pragma unroll
  for (int i = 0; i < sh_dim; ++i) {
    rgb_ch[i % 3] += basis[i / 3] * __half2float(attr[i]);
  }
  rgb.x = fmaxf(rgb.x, 0.f);
  rgb.y = fmaxf(rgb.y, 0.f);
  rgb.z = fmaxf(rgb.z, 0.f);
  return rgb;
}

// Load neighbor xyz from points (slow path).
__device__ bool find_next_face_points(const float *points,
                                      const int32_t *adj_idx,
                                      const int32_t *adj_off, int cur, float3 o,
                                      float3 d, float3 primal, float *t1_out,
                                      int *next_out) {
  int begin = adj_off[cur];
  int end = adj_off[cur + 1];
  float t1 = 1e30f;
  int next_idx = -1;
  for (int e = begin; e < end; ++e) {
    int nb = adj_idx[e];
    float3 q =
        make_f3(points[nb * 3 + 0], points[nb * 3 + 1], points[nb * 3 + 2]);
    float3 nrm = q - primal;
    float3 face = primal + nrm * 0.5f;
    float dp = dot(nrm, d);
    if (dp <= 0.f)
      continue;
    float t = dot(face - o, nrm) / dp;
    if (t < t1) {
      t1 = t;
      next_idx = nb;
    }
  }
  *t1_out = t1;
  *next_out = next_idx;
  return next_idx >= 0;
}

// Packed half4 adjacent offsets — requires adj_diff padded by +kAdjPad entries
// so OOB chunk loads are safe (same as radfoam).
__device__ __forceinline__ bool find_next_face_offsets(
    const int32_t *adj_idx, const int32_t *adj_off, const __half *adj_diff,
    int cur, float3 o, float3 d, float3 primal, float *t1_out,
    int *next_local_out) {
  int begin = adj_off[cur];
  int end = adj_off[cur + 1];
  int num_faces = end - begin;
  float t1 = 1e30f;
  int next_local = -1;

  for (int i = 0; i < num_faces; i += kFaceChunk) {
    half2 chunk[kFaceChunk * 2];
#pragma unroll
    for (int j = 0; j < kFaceChunk; ++j) {
      const __half *src = adj_diff + (begin + i + j) * 4;
      chunk[2 * j] = *reinterpret_cast<const half2 *>(src);
      chunk[2 * j + 1] = *reinterpret_cast<const half2 *>(src + 2);
    }
#pragma unroll
    for (int j = 0; j < kFaceChunk; ++j) {
      float3 offset = make_f3(__half2float(chunk[2 * j].x),
                              __half2float(chunk[2 * j].y),
                              __half2float(chunk[2 * j + 1].x));
      float3 face_origin = primal + offset * 0.5f;
      float dp = dot(offset, d);
      if (dp > 0.f) {
        float t = dot(face_origin - o, offset) / dp;
        if (t < t1 && (i + j) < num_faces) {
          t1 = t;
          next_local = i + j;
        }
      }
    }
  }

  *t1_out = t1;
  *next_local_out = next_local;
  return next_local >= 0;
}

__device__ __forceinline__ bool step_face(
    const float *points, const int32_t *adj_idx, const int32_t *adj_off,
    const __half *adj_diff, int cur, float3 o, float3 d, float3 primal,
    float *t1_out, int *next_idx_out) {
  if (adj_diff != nullptr) {
    int local = -1;
    if (!find_next_face_offsets(adj_idx, adj_off, adj_diff, cur, o, d, primal,
                                t1_out, &local))
      return false;
    *next_idx_out = adj_idx[adj_off[cur] + local];
    return true;
  }
  return find_next_face_points(points, adj_idx, adj_off, cur, o, d, primal,
                               t1_out, next_idx_out);
}

__device__ __forceinline__ float3 cell_intersection_grad(float3 primal,
                                                         float3 opposite,
                                                         float3 o, float3 d) {
  float3 face_origin = (primal + opposite) * 0.5f;
  float3 face_normal = opposite - primal;
  float num = dot(face_origin - o, face_normal);
  float dp = dot(face_normal, d);
  float3 grad = d * num + (o - primal) * dp;
  // No epsilon (matches radfoam): degenerate faces give inf/NaN, which the
  // autograd wrapper zeroes. An epsilon turns them into huge finite grads.
  return grad * (1.f / (dp * dp));
}

__device__ __forceinline__ void atomic_add_f3(float *dst, float3 v) {
  atomicAdd(dst + 0, v.x);
  atomicAdd(dst + 1, v.y);
  atomicAdd(dst + 2, v.z);
}

__global__ void raytrace_forward_kernel(
    const float *__restrict__ rays, const float *__restrict__ points,
    const float *__restrict__ attrs, const int32_t *__restrict__ adj_idx,
    const int32_t *__restrict__ adj_off, const int32_t *__restrict__ start,
    const __half *__restrict__ adj_diff, float *__restrict__ rgba_out,
    int32_t *__restrict__ n_isect_out, int n_rays, TraceConfig cfg) {
  int rid = blockIdx.x * blockDim.x + threadIdx.x;
  if (rid >= n_rays)
    return;

  float3 o = make_f3(rays[rid * 6 + 0], rays[rid * 6 + 1], rays[rid * 6 + 2]);
  float3 d = normalize(
      make_f3(rays[rid * 6 + 3], rays[rid * 6 + 4], rays[rid * 6 + 5]));

  int bands = (cfg.sh_degree + 1) * (cfg.sh_degree + 1);
  float basis[16];
  eval_sh_basis(d, cfg.sh_degree, basis);

  int cur = start[rid];
  float3 primal =
      make_f3(points[cur * 3 + 0], points[cur * 3 + 1], points[cur * 3 + 2]);
  float t0 = 0.f;
  float T = 1.f;
  float3 acc = make_f3(0.f, 0.f, 0.f);
  int steps = 0;

  for (int s = 0; s < cfg.max_steps; ++s) {
    if (T <= cfg.weight_threshold)
      break;
    float t1;
    int next_idx;
    if (!step_face(points, adj_idx, adj_off, adj_diff, cur, o, d, primal, &t1,
                   &next_idx))
      break;

    // Match radfoam: only integrate when the slab has positive thickness.
    if (t1 > t0) {
      const float *a = attrs + cur * cfg.attr_dim;
      float dens = a[cfg.attr_dim - 1];
      float3 rgb = eval_rgb_sh_f(a, basis, bands, dens);
      float dt = t1 - t0;
      float alpha = 1.f - expf(-dens * dt);
      float w = T * alpha;
      acc = acc + rgb * w;
      T = T * (1.f - alpha);
    }
    t0 = fmaxf(t0, t1);
    cur = next_idx;
    primal =
        make_f3(points[cur * 3 + 0], points[cur * 3 + 1], points[cur * 3 + 2]);
    ++steps;
  }

  float opacity = 1.f - T;
  if (cfg.white_bg) {
    acc.x += T;
    acc.y += T;
    acc.z += T;
  }
  rgba_out[rid * 4 + 0] = acc.x;
  rgba_out[rid * 4 + 1] = acc.y;
  rgba_out[rid * 4 + 2] = acc.z;
  rgba_out[rid * 4 + 3] = opacity;
  n_isect_out[rid] = steps;
}

__global__ void raytrace_backward_kernel(
    const float *__restrict__ rays, const float *__restrict__ points,
    const float *__restrict__ attrs, const int32_t *__restrict__ adj_idx,
    const int32_t *__restrict__ adj_off, const int32_t *__restrict__ start,
    const __half *__restrict__ adj_diff, const float *__restrict__ rgba,
    const float *__restrict__ grad_rgba, float *__restrict__ points_grad,
    float *__restrict__ attrs_grad, int n_rays, TraceConfig cfg) {
  int rid = blockIdx.x * blockDim.x + threadIdx.x;
  if (rid >= n_rays)
    return;

  float3 o = make_f3(rays[rid * 6 + 0], rays[rid * 6 + 1], rays[rid * 6 + 2]);
  float3 d = normalize(
      make_f3(rays[rid * 6 + 3], rays[rid * 6 + 4], rays[rid * 6 + 5]));
  int bands = (cfg.sh_degree + 1) * (cfg.sh_degree + 1);
  float basis[16];
  eval_sh_basis(d, cfg.sh_degree, basis);

  float3 g_rgb = make_f3(grad_rgba[rid * 4 + 0], grad_rgba[rid * 4 + 1],
                         grad_rgba[rid * 4 + 2]);
  float g_alpha = grad_rgba[rid * 4 + 3];
  float3 rgba_rgb =
      make_f3(rgba[rid * 4 + 0], rgba[rid * 4 + 1], rgba[rid * 4 + 2]);
  float rgba_a = rgba[rid * 4 + 3];

  if (cfg.white_bg) {
    g_alpha -= (g_rgb.x + g_rgb.y + g_rgb.z);
  }

  int cur = start[rid];
  float3 primal =
      make_f3(points[cur * 3 + 0], points[cur * 3 + 1], points[cur * 3 + 2]);
  float t0 = 0.f;
  float T = 1.f;
  float3 accumulated_rgb = make_f3(0.f, 0.f, 0.f);

  int prev_idx = -1;
  float3 prev_point = make_f3(0.f, 0.f, 0.f);
  float3 prev_point_grad = make_f3(0.f, 0.f, 0.f);
  float3 current_point_grad = make_f3(0.f, 0.f, 0.f);
  float3 next_point_grad = make_f3(0.f, 0.f, 0.f);

  for (int s = 0; s < cfg.max_steps; ++s) {
    if (T <= cfg.weight_threshold)
      break;
    float t1;
    int next_idx;
    if (!step_face(points, adj_idx, adj_off, adj_diff, cur, o, d, primal, &t1,
                   &next_idx))
      break;

    // Forward only integrates slabs with t1 > t0. Backward MUST skip the same
    // cells: otherwise cell_intersection_grad() of faces the ray never crosses
    // (prev/current bookkeeping) injects huge spurious point gradients.
    if (!(t1 > t0)) {
      cur = next_idx;
      primal = make_f3(points[cur * 3 + 0], points[cur * 3 + 1],
                       points[cur * 3 + 2]);
      continue;
    }

    float3 next_point = make_f3(points[next_idx * 3 + 0],
                                points[next_idx * 3 + 1],
                                points[next_idx * 3 + 2]);

    const float *a = attrs + cur * cfg.attr_dim;
    float dens = a[cfg.attr_dim - 1];
    float3 rgb = eval_rgb_sh_f(a, basis, bands, dens);
    float dt = fmaxf(t1 - t0, 0.f);
    float alpha = 1.f - expf(-dens * dt);
    float one_m_a = 1.f - alpha;
    float w = T * alpha;

    accumulated_rgb = accumulated_rgb + rgb * w;

    float3 d_rgb = g_rgb * w;
    float3 rgb_rest =
        (rgba_rgb - accumulated_rgb) * (1.f / (T * (one_m_a + 1e-6f)));
    float d_alpha = T * (dot(rgb - rgb_rest, g_rgb)) +
                    (1.f - rgba_a) * g_alpha / (one_m_a + 1e-6f);
    float d_dens = d_alpha * dt * one_m_a;
    float d_dt = (dt > 0.f) ? d_alpha * dens * one_m_a : 0.f;

    float *ag = attrs_grad + cur * cfg.attr_dim;
    atomicAdd(ag + (cfg.attr_dim - 1), d_dens);
    if (dens > 1e-6f) {
      for (int b = 0; b < bands; ++b) {
        float bw = basis[b];
        float gx = (rgb.x == 0.f) ? 0.f : d_rgb.x * bw;
        float gy = (rgb.y == 0.f) ? 0.f : d_rgb.y * bw;
        float gz = (rgb.z == 0.f) ? 0.f : d_rgb.z * bw;
        atomicAdd(ag + b * 3 + 0, gx);
        atomicAdd(ag + b * 3 + 1, gy);
        atomicAdd(ag + b * 3 + 2, gz);
      }
    }

    float d_t0 = -d_dt;
    float d_t1 = d_dt;

    float3 dt0_dprev = make_f3(0.f, 0.f, 0.f);
    float3 dt0_dcur = make_f3(0.f, 0.f, 0.f);
    if (prev_idx >= 0) {
      dt0_dprev = cell_intersection_grad(prev_point, primal, o, d);
      dt0_dcur = cell_intersection_grad(primal, prev_point, o, d);
    }
    float3 dt1_dcur = cell_intersection_grad(primal, next_point, o, d);
    float3 dt1_dnext = cell_intersection_grad(next_point, primal, o, d);

    prev_point_grad = prev_point_grad + dt0_dprev * d_t0;
    current_point_grad =
        current_point_grad + dt0_dcur * d_t0 + dt1_dcur * d_t1;
    next_point_grad = next_point_grad + dt1_dnext * d_t1;

    if (prev_idx >= 0) {
      atomic_add_f3(points_grad + prev_idx * 3, prev_point_grad);
    }
    prev_point = primal;
    prev_idx = cur;
    prev_point_grad = current_point_grad;
    current_point_grad = next_point_grad;
    next_point_grad = make_f3(0.f, 0.f, 0.f);

    T = T * one_m_a;
    t0 = fmaxf(t0, t1);
    cur = next_idx;
    primal = next_point;
  }

  if (cfg.flush_last_cell && prev_idx >= 0) {
    atomic_add_f3(points_grad + prev_idx * 3, prev_point_grad);
  }
}

__device__ __forceinline__ float3 cast_pinhole(const CameraConfig &cam, int i,
                                               int j) {
  float aspect = static_cast<float>(cam.width) / static_cast<float>(cam.height);
  float x = static_cast<float>(i) / static_cast<float>(cam.width);
  float y = static_cast<float>(j) / static_cast<float>(cam.height);
  float u = (2.f * x - 1.f) * aspect;
  float v = (1.f - 2.f * y);
  float w = 1.f / tanf(cam.fov * 0.5f);
  float3 fwd = make_f3(cam.forward[0], cam.forward[1], cam.forward[2]);
  float3 right = make_f3(cam.right[0], cam.right[1], cam.right[2]);
  float3 up = make_f3(cam.up[0], cam.up[1], cam.up[2]);
  return normalize(fwd * w + right * u + up * v);
}

__device__ __forceinline__ uint32_t pack_rgba8(float r, float g, float b,
                                               float a) {
  r = fminf(fmaxf(r, 0.f), 1.f);
  g = fminf(fmaxf(g, 0.f), 1.f);
  b = fminf(fmaxf(b, 0.f), 1.f);
  a = fminf(fmaxf(a, 0.f), 1.f);
  int ri = static_cast<int>(r * 255.f);
  int gi = static_cast<int>(g * 255.f);
  int bi = static_cast<int>(b * 255.f);
  int ai = static_cast<int>(a * 255.f);
  return (static_cast<uint32_t>(ai) << 24) | (static_cast<uint32_t>(bi) << 16) |
         (static_cast<uint32_t>(gi) << 8) | static_cast<uint32_t>(ri);
}

template <int Degree>
__global__ void trace_benchmark_kernel_t(
    const float *__restrict__ points, const __half *__restrict__ attrs,
    const int32_t *__restrict__ adj_idx, const int32_t *__restrict__ adj_off,
    const __half *__restrict__ adj_diff, const int32_t *__restrict__ start_point,
    uint32_t *__restrict__ rgba8_out, CameraConfig cam, TraceConfig cfg) {
  constexpr int bands = (Degree + 1) * (Degree + 1);
  constexpr int attr_dim = 3 * bands + 1;

  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  int pix_i = tid % cam.width;
  int pix_j = tid / cam.width;
  if (pix_i >= cam.width || pix_j >= cam.height)
    return;

  float3 o = make_f3(cam.position[0], cam.position[1], cam.position[2]);
  float3 d = cast_pinhole(cam, pix_i, pix_j);

  float basis[bands];
  eval_sh_basis_t<Degree>(d, basis);

  int cur = start_point[0];
  float3 primal =
      make_f3(points[cur * 3 + 0], points[cur * 3 + 1], points[cur * 3 + 2]);
  float t0 = 0.f;
  float T = 1.f;
  float3 acc = make_f3(0.f, 0.f, 0.f);

  for (int s = 0; s < cfg.max_steps; ++s) {
    if (T <= cfg.weight_threshold)
      break;

    float t1;
    int next_local;
    if (!find_next_face_offsets(adj_idx, adj_off, adj_diff, cur, o, d, primal,
                                &t1, &next_local))
      break;
    int next_idx = adj_idx[adj_off[cur] + next_local];

    if (t1 > t0) {
      const __half *a = attrs + cur * attr_dim;
      float dens = __half2float(a[attr_dim - 1]);
      float3 rgb = eval_rgb_sh_h_t<Degree>(a, basis, dens);
      float dt = t1 - t0;
      float alpha = 1.f - expf(-dens * dt);
      acc = acc + rgb * (T * alpha);
      T = T * (1.f - alpha);
    }
    t0 = fmaxf(t0, t1);
    cur = next_idx;
    primal =
        make_f3(points[cur * 3 + 0], points[cur * 3 + 1], points[cur * 3 + 2]);
  }

  rgba8_out[tid] = pack_rgba8(acc.x, acc.y, acc.z, 1.f);
}

__global__ void nearest_sites_kernel(const float *__restrict__ points,
                                     const float *__restrict__ queries,
                                     int32_t *__restrict__ out_idx, int n_points,
                                     int n_queries) {
  int qid = blockIdx.x * blockDim.x + threadIdx.x;
  if (qid >= n_queries)
    return;
  float3 q =
      make_f3(queries[qid * 3 + 0], queries[qid * 3 + 1], queries[qid * 3 + 2]);
  float best = 1e30f;
  int best_i = 0;
  for (int i = 0; i < n_points; ++i) {
    float3 p =
        make_f3(points[i * 3 + 0], points[i * 3 + 1], points[i * 3 + 2]);
    float3 dd = q - p;
    float dist2 = dot(dd, dd);
    if (dist2 < best) {
      best = dist2;
      best_i = i;
    }
  }
  out_idx[qid] = best_i;
}

}  // namespace

void launch_raytrace_forward(const float *rays, const float *points,
                             const float *attrs, const int32_t *adj_idx,
                             const int32_t *adj_off, const int32_t *start,
                             const __half *adj_diff, float *rgba_out,
                             int32_t *n_isect_out, int n_rays, int /*n_points*/,
                             TraceConfig cfg, cudaStream_t stream) {
  int threads = 128;
  int blocks = (n_rays + threads - 1) / threads;
  raytrace_forward_kernel<<<blocks, threads, 0, stream>>>(
      rays, points, attrs, adj_idx, adj_off, start, adj_diff, rgba_out,
      n_isect_out, n_rays, cfg);
}

void launch_raytrace_backward(const float *rays, const float *points,
                              const float *attrs, const int32_t *adj_idx,
                              const int32_t *adj_off, const int32_t *start,
                              const __half *adj_diff, const float *rgba,
                              const float *grad_rgba, float *points_grad,
                              float *attrs_grad, int n_rays, int /*n_points*/,
                              TraceConfig cfg, cudaStream_t stream) {
  int threads = 128;
  int blocks = (n_rays + threads - 1) / threads;
  raytrace_backward_kernel<<<blocks, threads, 0, stream>>>(
      rays, points, attrs, adj_idx, adj_off, start, adj_diff, rgba, grad_rgba,
      points_grad, attrs_grad, n_rays, cfg);
}

void launch_trace_benchmark(const float *points, const __half *attrs_half,
                            const int32_t *adj_idx, const int32_t *adj_off,
                            const __half *adj_diff, const int32_t *start_point,
                            uint32_t *rgba8_out, CameraConfig cam,
                            TraceConfig cfg, cudaStream_t stream) {
  int n_rays = cam.width * cam.height;
  int threads = 512;
  int blocks = (n_rays + threads - 1) / threads;
  switch (cfg.sh_degree) {
  case 0:
    trace_benchmark_kernel_t<0><<<blocks, threads, 0, stream>>>(
        points, attrs_half, adj_idx, adj_off, adj_diff, start_point, rgba8_out,
        cam, cfg);
    break;
  case 1:
    trace_benchmark_kernel_t<1><<<blocks, threads, 0, stream>>>(
        points, attrs_half, adj_idx, adj_off, adj_diff, start_point, rgba8_out,
        cam, cfg);
    break;
  case 2:
    trace_benchmark_kernel_t<2><<<blocks, threads, 0, stream>>>(
        points, attrs_half, adj_idx, adj_off, adj_diff, start_point, rgba8_out,
        cam, cfg);
    break;
  default:
    trace_benchmark_kernel_t<3><<<blocks, threads, 0, stream>>>(
        points, attrs_half, adj_idx, adj_off, adj_diff, start_point, rgba8_out,
        cam, cfg);
    break;
  }
}

__global__ void build_adjacent_diff_kernel(const float *__restrict__ points,
                                           const int32_t *__restrict__ adj_idx,
                                           const int32_t *__restrict__ adj_off,
                                           __half *__restrict__ out,
                                           int n_points) {
  int p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= n_points)
    return;
  float px = points[p * 3 + 0], py = points[p * 3 + 1], pz = points[p * 3 + 2];
  int b = adj_off[p], e = adj_off[p + 1];
  for (int k = b; k < e; ++k) {
    int q = adj_idx[k];
    __half *o = out + (size_t)k * 4;
    o[0] = __float2half(points[q * 3 + 0] - px);
    o[1] = __float2half(points[q * 3 + 1] - py);
    o[2] = __float2half(points[q * 3 + 2] - pz);
    o[3] = __float2half(0.f);
  }
}

void launch_build_adjacent_diff(const float *points, const int32_t *adj_idx,
                                const int32_t *adj_off, __half *out,
                                int n_points, int /*n_edges*/,
                                cudaStream_t stream) {
  int threads = 256;
  int blocks = (n_points + threads - 1) / threads;
  build_adjacent_diff_kernel<<<blocks, threads, 0, stream>>>(
      points, adj_idx, adj_off, out, n_points);
}

void launch_nearest_sites(const float *points, const float *queries,
                          int32_t *out_idx, int n_points, int n_queries,
                          cudaStream_t stream) {
  int threads = 128;
  int blocks = (n_queries + threads - 1) / threads;
  nearest_sites_kernel<<<blocks, threads, 0, stream>>>(points, queries, out_idx,
                                                      n_points, n_queries);
}

}  // namespace vu_cuda
