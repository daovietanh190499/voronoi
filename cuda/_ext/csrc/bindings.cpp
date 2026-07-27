#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>

#include "kernels.h"
#include "gcvt.h"

namespace {

torch::Tensor nearest_sites(torch::Tensor points, torch::Tensor queries) {
  TORCH_CHECK(points.is_cuda() && queries.is_cuda(), "tensors must be CUDA");
  TORCH_CHECK(points.dim() == 2 && points.size(-1) == 3);
  TORCH_CHECK(queries.size(-1) == 3);
  points = points.contiguous().to(torch::kFloat32);
  queries = queries.contiguous().to(torch::kFloat32);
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
  points = points.contiguous().to(torch::kFloat32);
  attrs = attrs.contiguous().to(torch::kFloat32);
  adj_idx = adj_idx.contiguous().to(torch::kInt32);
  adj_off = adj_off.contiguous().to(torch::kInt32);
  rays = rays.contiguous().to(torch::kFloat32);
  start = start.contiguous().to(torch::kInt32);

  const __half *adj_diff_ptr = nullptr;
  torch::Tensor adj_diff;
  if (adj_diff_opt.has_value() && adj_diff_opt.value().defined()) {
    adj_diff = adj_diff_opt.value().contiguous().to(torch::kFloat16);
    TORCH_CHECK(adj_diff.dim() == 2 && adj_diff.size(-1) == 4);
    TORCH_CHECK(adj_diff.size(0) == adj_idx.size(0));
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
    float weight_threshold, int max_steps, bool white_bg) {
  TORCH_CHECK(points.is_cuda() && attrs.is_cuda() && grad_rgba.is_cuda());
  points = points.contiguous().to(torch::kFloat32);
  attrs = attrs.contiguous().to(torch::kFloat32);
  adj_idx = adj_idx.contiguous().to(torch::kInt32);
  adj_off = adj_off.contiguous().to(torch::kInt32);
  rays = rays.contiguous().to(torch::kFloat32);
  start = start.contiguous().to(torch::kInt32);
  rgba = rgba.contiguous().to(torch::kFloat32);
  grad_rgba = grad_rgba.contiguous().to(torch::kFloat32);

  const __half *adj_diff_ptr = nullptr;
  torch::Tensor adj_diff;
  if (adj_diff_opt.has_value() && adj_diff_opt.value().defined()) {
    adj_diff = adj_diff_opt.value().contiguous().to(torch::kFloat16);
    TORCH_CHECK(adj_diff.dim() == 2 && adj_diff.size(-1) == 4);
    TORCH_CHECK(adj_diff.size(0) == adj_idx.size(0));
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
  position = position.contiguous().to(torch::kFloat32).cpu();
  forward = forward.contiguous().to(torch::kFloat32).cpu();
  right = right.contiguous().to(torch::kFloat32).cpu();
  up = up.contiguous().to(torch::kFloat32).cpu();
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
    float weight_threshold, int max_steps) {
  TORCH_CHECK(points.is_cuda() && attrs.is_cuda() && adj_diff.is_cuda());
  points = points.contiguous().to(torch::kFloat32);
  attrs = attrs.contiguous().to(torch::kFloat16);
  adj_idx = adj_idx.contiguous().to(torch::kInt32);
  adj_off = adj_off.contiguous().to(torch::kInt32);
  adj_diff = adj_diff.contiguous().to(torch::kFloat16);
  start_point = start_point.contiguous().to(torch::kInt32).reshape({1});

  TORCH_CHECK(adj_diff.dim() == 2 && adj_diff.size(-1) == 4);
  TORCH_CHECK(adj_diff.size(0) == adj_idx.size(0));

  auto out = torch::empty({height, width},
                          torch::dtype(torch::kUInt32).device(points.device()));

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
  m.def("raytrace_forward", &raytrace_forward,
        "Voronoi face-walk forward (optional half4 adjacent offsets)");
  m.def("raytrace_backward", &raytrace_backward,
        "Voronoi face-walk backward (points + attr grads)");
  m.def("trace_benchmark", &trace_benchmark,
        "Camera-path FPS kernel (half attrs + half4 offsets)");
  m.def("gcvt_run_labels", &gcvt_run_labels,
        "gCVT-3D: returns label volume [S,S,S] int32");
  m.def("gcvt_run_full", &gcvt_run_full,
        "gCVT-3D: returns (labels, sites_xyz_int, energy, n_iter)");
}
