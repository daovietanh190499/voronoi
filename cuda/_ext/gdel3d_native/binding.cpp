
#include <torch/extension.h>
#include <pybind11/stl.h>
#include <vector>
#include <tuple>

void gdel3d_run(const float* xyz, int n, std::vector<int>& tets,
                double* total_ms, int* fail_verts);

static std::tuple<torch::Tensor, double, int> triangulate_stats(torch::Tensor pts)
{
    TORCH_CHECK(pts.dim() == 2 && pts.size(1) == 3, "pts must be (N,3)");
    TORCH_CHECK(pts.size(0) >= 5, "need >= 5 points");
    auto dev = pts.device();
    auto cpu = pts.detach().to(torch::kCPU, torch::kFloat32).contiguous();
    const int n = (int) cpu.size(0);

    std::vector<int> tets;
    double ms = 0.0;
    int fails = 0;
    {
        pybind11::gil_scoped_release no_gil;
        gdel3d_run(cpu.data_ptr<float>(), n, tets, &ms, &fails);
    }
    const int64_t T = (int64_t) tets.size() / 4;
    torch::Tensor out;
    if (T == 0) {
        out = torch::zeros({0, 4}, torch::dtype(torch::kInt64));
    } else {
        out = torch::from_blob(tets.data(), {T, 4}, torch::dtype(torch::kInt32))
                  .clone().to(torch::kInt64);
    }
    return std::make_tuple(out.to(dev), ms, fails);
}

static torch::Tensor triangulate(torch::Tensor pts)
{
    return std::get<0>(triangulate_stats(pts));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.doc() = "gDel3D native (GPU) Delaunay 3D, ported to modern CUDA";
    m.def("triangulate", &triangulate, "pts (N,3) -> tets (T,4) int64 (finite tets only)");
    m.def("triangulate_stats", &triangulate_stats, "-> (tets, gdel_total_ms, n_failed_verts)");
}
