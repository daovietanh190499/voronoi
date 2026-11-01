#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>

#include "kernels.h"
#include "gcvt.h"

namespace {

torch::Tensor as_cuda_contig(torch::Tensor t, torch::ScalarType dtype) {
  if (t.scalar_type() != dtype)
    t = t.to(dtype);
  if (!t.is_contiguous())
    t = t.contiguous();
  return t;
}

torch::Tensor as_cpu_f32_vec3(torch::Tensor t) {
  t = t.reshape({-1}).contiguous();
  if (t.is_cuda() || t.scalar_type() != torch::kFloat32)
    t = t.to(torch::kCPU, torch::kFloat32).contiguous();
  TORCH_CHECK(t.numel() >= 3, "camera vector must have 3 elements");
  return t;
}

torch::Tensor build_adjacent_diff(torch::Tensor points, torch::Tensor adj_idx,
                                  torch::Tensor adj_off) {
  TORCH_CHECK(points.is_cuda());
  points = as_cuda_contig(points, torch::kFloat32);
  adj_idx = as_cuda_contig(adj_idx, torch::kInt32);
  adj_off = as_cuda_contig(adj_off, torch::kInt32);
  int n_edges = static_cast<int>(adj_idx.size(0));
  auto out = torch::zeros({n_edges + vu_cuda::kAdjacentOffsetPad, 4},
                          torch::dtype(torch::kFloat16).device(points.device()));
  auto stream = at::cuda::getCurrentCUDAStream();
  vu_cuda::launch_build_adjacent_diff(
      points.data_ptr<float>(), adj_idx.data_ptr<int32_t>(),
      adj_off.data_ptr<int32_t>(),
      reinterpret_cast<__half *>(out.data_ptr<at::Half>()),
      static_cast<int>(points.size(0)), n_edges, stream.stream());
  return out;
}

torch::Tensor nearest_sites(torch::Tensor points, torch::Tensor queries) {
  TORCH_CHECK(points.is_cuda() && queries.is_cuda(), "tensors must be CUDA");
  TORCH_CHECK(points.dim() == 2 && points.size(-1) == 3);
  TORCH_CHECK(queries.size(-1) == 3);
  points = as_cuda_contig(points, torch::kFloat32);
  queries = as_cuda_contig(queries, torch::kFloat32);
  auto flat_q = queries.reshape({-1, 3});
  auto out = torch::empty({flat_q.size(0)},
                          torch::dtype(torch::kInt32).device(points.device()));
  auto stream = at::cuda::getCurrentCUDAStream();
  vu_cuda::launch_nearest_sites(
      points.data_ptr<float>(), flat_q.data_ptr<float>(), out.data_ptr<int32_t>(),
      static_cast<int>(points.size(0)), static_cast<int>(flat_q.size(0)),
      stream.stream());
  auto shape = queries.sizes().vec();
  shape.pop_back();
  return out.reshape(shape);
}

std::vector<torch::Tensor> raytrace_forward(
    torch::Tensor points, torch::Tensor attrs, torch::Tensor adj_idx,
    torch::Tensor adj_off, torch::Tensor rays, torch::Tensor start,
    c10::optional<torch::Tensor> adj_diff_opt, int sh_degree,
    float weight_threshold, int max_steps, bool white_bg) {
  TORCH_CHECK(points.is_cuda() && attrs.is_cuda() && rays.is_cuda());
  points = as_cuda_contig(points, torch::kFloat32);
  attrs = as_cuda_contig(attrs, torch::kFloat32);
  adj_idx = as_cuda_contig(adj_idx, torch::kInt32);
  adj_off = as_cuda_contig(adj_off, torch::kInt32);
  rays = as_cuda_contig(rays, torch::kFloat32);
  start = as_cuda_contig(start, torch::kInt32);

  const __half *adj_diff_ptr = nullptr;
  torch::Tensor adj_diff;
  if (adj_diff_opt.has_value() && adj_diff_opt.value().defined()) {
    adj_diff = as_cuda_contig(adj_diff_opt.value(), torch::kFloat16);
    TORCH_CHECK(adj_diff.dim() == 2 && adj_diff.size(-1) == 4);
    // Allow +32 pad entries for safe OOB face-chunk loads.
    TORCH_CHECK(adj_diff.size(0) >= adj_idx.size(0));
    adj_diff_ptr = reinterpret_cast<const __half *>(adj_diff.data_ptr<at::Half>());
  }

  TORCH_CHECK(rays.size(-1) == 6);
  auto ray_shape = rays.sizes().vec();
  auto flat = rays.reshape({-1, 6});
  int n_rays = static_cast<int>(flat.size(0));
  auto start_flat = start.reshape({n_rays});

  auto rgba = torch::empty({n_rays, 4},
                           torch::dtype(torch::kFloat32).device(points.device()));
  auto n_isect = torch::empty(
      {n_rays}, torch::dtype(torch::kInt32).device(points.device()));

  vu_cuda::TraceConfig cfg;
  cfg.weight_threshold = weight_threshold;
  cfg.max_steps = max_steps;
  cfg.sh_degree = sh_degree;
  cfg.attr_dim = static_cast<int>(attrs.size(-1));
  cfg.white_bg = white_bg ? 1 : 0;

  auto stream = at::cuda::getCurrentCUDAStream();
  vu_cuda::launch_raytrace_forward(
      flat.data_ptr<float>(), points.data_ptr<float>(), attrs.data_ptr<float>(),
      adj_idx.data_ptr<int32_t>(), adj_off.data_ptr<int32_t>(),
      start_flat.data_ptr<int32_t>(), adj_diff_ptr, rgba.data_ptr<float>(),
      n_isect.data_ptr<int32_t>(), n_rays, static_cast<int>(points.size(0)),
      cfg, stream.stream());

  ray_shape.back() = 4;
  auto n_shape = rays.sizes().vec();
  n_shape.pop_back();
  return {rgba.reshape(ray_shape), n_isect.reshape(n_shape)};
}

std::vector<torch::Tensor> raytrace_backward(
    torch::Tensor points, torch::Tensor attrs, torch::Tensor adj_idx,
    torch::Tensor adj_off, torch::Tensor rays, torch::Tensor start,
    torch::Tensor rgba, torch::Tensor grad_rgba,
    c10::optional<torch::Tensor> adj_diff_opt, int sh_degree,
    float weight_threshold, int max_steps, bool white_bg,
    bool flush_last_cell) {
  TORCH_CHECK(points.is_cuda() && attrs.is_cuda() && grad_rgba.is_cuda());
  points = as_cuda_contig(points, torch::kFloat32);
  attrs = as_cuda_contig(attrs, torch::kFloat32);
  adj_idx = as_cuda_contig(adj_idx, torch::kInt32);
  adj_off = as_cuda_contig(adj_off, torch::kInt32);
  rays = as_cuda_contig(rays, torch::kFloat32);
  start = as_cuda_contig(start, torch::kInt32);
  rgba = as_cuda_contig(rgba, torch::kFloat32);
  grad_rgba = as_cuda_contig(grad_rgba, torch::kFloat32);

  const __half *adj_diff_ptr = nullptr;
  torch::Tensor adj_diff;
  if (adj_diff_opt.has_value() && adj_diff_opt.value().defined()) {
    adj_diff = as_cuda_contig(adj_diff_opt.value(), torch::kFloat16);
    TORCH_CHECK(adj_diff.dim() == 2 && adj_diff.size(-1) == 4);
    TORCH_CHECK(adj_diff.size(0) >= adj_idx.size(0));
    adj_diff_ptr = reinterpret_cast<const __half *>(adj_diff.data_ptr<at::Half>());
  }

  auto flat = rays.reshape({-1, 6});
  int n_rays = static_cast<int>(flat.size(0));
  auto start_flat = start.reshape({n_rays});
  auto rgba_flat = rgba.reshape({n_rays, 4});
  auto grad_flat = grad_rgba.reshape({n_rays, 4});

  auto points_grad = torch::zeros_like(points);
  auto attrs_grad = torch::zeros_like(attrs);

  vu_cuda::TraceConfig cfg;
  cfg.weight_threshold = weight_threshold;
  cfg.max_steps = max_steps;
  cfg.sh_degree = sh_degree;
  cfg.attr_dim = static_cast<int>(attrs.size(-1));
  cfg.white_bg = white_bg ? 1 : 0;
  cfg.flush_last_cell = flush_last_cell ? 1 : 0;

  auto stream = at::cuda::getCurrentCUDAStream();
  vu_cuda::launch_raytrace_backward(
      flat.data_ptr<float>(), points.data_ptr<float>(), attrs.data_ptr<float>(),
      adj_idx.data_ptr<int32_t>(), adj_off.data_ptr<int32_t>(),
      start_flat.data_ptr<int32_t>(), adj_diff_ptr, rgba_flat.data_ptr<float>(),
      grad_flat.data_ptr<float>(), points_grad.data_ptr<float>(),
      attrs_grad.data_ptr<float>(), n_rays, static_cast<int>(points.size(0)),
      cfg, stream.stream());

  return {points_grad, attrs_grad};
}

void fill_camera(vu_cuda::CameraConfig *cam, torch::Tensor position,
                 torch::Tensor forward, torch::Tensor right, torch::Tensor up,
                 float fov, int width, int height) {
  position = as_cpu_f32_vec3(position);
  forward = as_cpu_f32_vec3(forward);
  right = as_cpu_f32_vec3(right);
  up = as_cpu_f32_vec3(up);
  auto *p = position.data_ptr<float>();
  auto *f = forward.data_ptr<float>();
  auto *r = right.data_ptr<float>();
  auto *u = up.data_ptr<float>();
  for (int i = 0; i < 3; ++i) {
    cam->position[i] = p[i];
    cam->forward[i] = f[i];
    cam->right[i] = r[i];
    cam->up[i] = u[i];
  }
  cam->fov = fov;
  cam->width = width;
  cam->height = height;
}

torch::Tensor trace_benchmark(
    torch::Tensor points, torch::Tensor attrs, torch::Tensor adj_idx,
    torch::Tensor adj_off, torch::Tensor adj_diff, torch::Tensor position,
    torch::Tensor forward, torch::Tensor right, torch::Tensor up, float fov,
    int width, int height, torch::Tensor start_point, int sh_degree,
    float weight_threshold, int max_steps,
    c10::optional<torch::Tensor> out_opt) {
  TORCH_CHECK(points.is_cuda() && attrs.is_cuda() && adj_diff.is_cuda());
  points = as_cuda_contig(points, torch::kFloat32);
  attrs = as_cuda_contig(attrs, torch::kFloat16);
  adj_idx = as_cuda_contig(adj_idx, torch::kInt32);
  adj_off = as_cuda_contig(adj_off, torch::kInt32);
  adj_diff = as_cuda_contig(adj_diff, torch::kFloat16);
  start_point = as_cuda_contig(start_point, torch::kInt32).reshape({1});

  TORCH_CHECK(adj_diff.dim() == 2 && adj_diff.size(-1) == 4);
  TORCH_CHECK(adj_diff.size(0) >= adj_idx.size(0));

  torch::Tensor out;
  if (out_opt.has_value() && out_opt.value().defined()) {
    out = out_opt.value();
    TORCH_CHECK(out.is_cuda());
    TORCH_CHECK(out.scalar_type() == torch::kUInt32);
    TORCH_CHECK(out.numel() == static_cast<int64_t>(width) * height);
    if (!out.is_contiguous())
      out = out.contiguous();
  } else {
    out = torch::empty({height, width},
                       torch::dtype(torch::kUInt32).device(points.device()));
  }

  vu_cuda::CameraConfig cam;
  fill_camera(&cam, position, forward, right, up, fov, width, height);

  vu_cuda::TraceConfig cfg;
  cfg.weight_threshold = weight_threshold;
  cfg.max_steps = max_steps;
  cfg.sh_degree = sh_degree;
  cfg.attr_dim = static_cast<int>(attrs.size(-1));
  cfg.white_bg = 0;

  auto stream = at::cuda::getCurrentCUDAStream();
  vu_cuda::launch_trace_benchmark(
      points.data_ptr<float>(),
      reinterpret_cast<const __half *>(attrs.data_ptr<at::Half>()),
      adj_idx.data_ptr<int32_t>(), adj_off.data_ptr<int32_t>(),
      reinterpret_cast<const __half *>(adj_diff.data_ptr<at::Half>()),
      start_point.data_ptr<int32_t>(), out.data_ptr<uint32_t>(), cam, cfg,
      stream.stream());
  return out;
}

}  // namespace

torch::Tensor gcvt_run_labels(torch::Tensor density, int n_points,
                               int depth, int max_iter) {
  auto [labels, sites, energy, n_iter] =
      vu_cuda::launch_gcvt_run(density, n_points, depth, max_iter,
                               torch::Tensor{});
  return labels;
}

std::tuple<torch::Tensor, torch::Tensor, float, int>
gcvt_run_full(torch::Tensor density, int n_points, int depth, int max_iter) {
  return vu_cuda::launch_gcvt_run(density, n_points, depth, max_iter,
                                  torch::Tensor{});
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.doc() = "voronoi_utils native CUDA kernels (independent of radfoam)";
  m.def("nearest_sites", &nearest_sites, "Brute-force nearest site indices");
  m.def("build_adjacent_diff", &build_adjacent_diff,
        "Packed half4 neighbor offsets from current points (+pad rows)");
  m.def("raytrace_forward", &raytrace_forward,
        "Voronoi face-walk forward (optional half4 adjacent offsets)");
  m.def("raytrace_backward", &raytrace_backward,
        "Voronoi face-walk backward (points + attr grads)",
        py::arg("points"), py::arg("attrs"), py::arg("adj_idx"),
        py::arg("adj_off"), py::arg("rays"), py::arg("start"), py::arg("rgba"),
        py::arg("grad_rgba"), py::arg("adj_diff"), py::arg("sh_degree"),
        py::arg("weight_threshold"), py::arg("max_steps"), py::arg("white_bg"),
        py::arg("flush_last_cell") = false);
  m.def("trace_benchmark", &trace_benchmark,
        "Camera-path FPS kernel (half attrs + half4 offsets)",
        py::arg("points"), py::arg("attrs"), py::arg("adj_idx"),
        py::arg("adj_off"), py::arg("adj_diff"), py::arg("position"),
        py::arg("forward"), py::arg("right"), py::arg("up"), py::arg("fov"),
        py::arg("width"), py::arg("height"), py::arg("start_point"),
        py::arg("sh_degree"), py::arg("weight_threshold"), py::arg("max_steps"),
        py::arg("out") = py::none());
  m.def("gcvt_run_labels", &gcvt_run_labels,
        "gCVT-3D: returns label volume [S,S,S] int32");
  m.def("gcvt_run_full", &gcvt_run_full,
        "gCVT-3D: returns (labels, sites_xyz_int, energy, n_iter)");
}
