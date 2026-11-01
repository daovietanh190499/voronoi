# voronoi_utils

Thư viện **Voronoi / Radiant Foam–style** độc lập: ray tracing khả vi phân trên GPU, **không** `import radfoam`.

Kernel CUDA (face-walk forward/backward, half4 adjacent offsets, nearest sites). Topology Delaunay theo API **gDel3D**. Pipeline train/eval dùng autograd CUDA (points, density, SH).

## Cấu trúc

| Module | Vai trò |
|--------|---------|
| `voronoi_utils.cuda` | Native CUDA: `raytrace` fwd+bwd, **gCVT-3D**, adjacency, Delaunay |
| `voronoi_utils.common` | Types, COLMAP I/O, SH layout, starts |
| `voronoi_utils.example` | Ví dụ runnable (CSR, CVT, Delaunay, custom params, RadFoam train) |
| `voronoi_utils.benchmarks` | Smoke / so sánh / **gCVT parity** |

```
voronoi_utils/
├── cuda/
│   ├── raytrace.py          # Python API + autograd
│   ├── gcvt.py              # 3D CVT (PBA + Lloyd) trên density grid
│   ├── Voronoi.py
│   ├── build_adjacency.py
│   ├── delaunay_triangulation.py
│   └── _ext/                # Extension native
│       ├── csrc/kernels.cu
│       ├── csrc/gcvt_kernels.cu
│       ├── csrc/bindings.cpp
│       └── setup.py
├── example/
│   ├── voronoi_csr/         # Voronoi + CSR adjacency
│   ├── cvt/                 # density grid → gCVT
│   ├── delaunay/            # Delaunay dual
│   ├── custom_parameter/    # ParamLayout tùy chỉnh
│   └── radfoam/             # train scene kiểu Radiant Foam
├── benchmarks/
└── common/
```

## Build CUDA extension

```bash
cd voronoi_utils/cuda/_ext
TORCH_CUDA_ARCH_LIST=7.5 python setup.py build_ext --inplace
```

Hoặc lần `import` đầu có thể JIT qua `voronoi_utils.cuda._ext.get_ext()`.

```bash
export PYTHONPATH=/path/to/research:/path/to/research/voronoi_utils/cuda/_ext
```

Yêu cầu: Python ≥ 3.10, PyTorch CUDA, GPU compute capability ≥ 7.0.

## Quick start

```python
from voronoi_utils.common.io_model_pt import load_radfoam_model_pt
from voronoi_utils.common.starts import starting_points_from_rays
from voronoi_utils.cuda.Voronoi import Voronoi
from voronoi_utils.cuda.raytrace import raytrace, build_adjacent_offsets

ckpt = load_radfoam_model_pt("path/to/model.pt", device="cuda")
v = Voronoi.from_radfoam_checkpoint(ckpt)
adj = v.adjacency
offsets = build_adjacent_offsets(v.xyz, adj)
start = starting_points_from_rays(v.xyz, None, rays)

out = raytrace(
    v, rays,
    adjacency=adj,
    start_idx=start,
    adjacent_offsets=offsets,
    max_steps=1024,
    white_bg=False,
)
loss = out.rgba[..., :3].mean()
loss.backward()  # grads: points, density, SH
```

## Examples

```bash
cd /path/to/research
export PYTHONPATH=.:./voronoi_utils/cuda/_ext

python voronoi_utils/example/voronoi_csr/main.py
python voronoi_utils/example/cvt/main.py
python voronoi_utils/example/delaunay/main.py
python voronoi_utils/example/custom_parameter/main.py
```

| Example | Nội dung |
|---------|----------|
| `voronoi_csr` | Sites ngẫu nhiên → Delaunay dual / kNN → CSR adjacency |
| `cvt` | Density grid blob → `optimize_gcvt3d` → rebuild adjacency |
| `delaunay` | gDel3D tetrahedra + dual CSR |
| `custom_parameter` | `ParamLayout` tùy chỉnh (albedo/roughness/…) thay SH+density |
| `radfoam` | Train NeRF-style trên COLMAP (SH + density) |

## gCVT-3D (Centroidal Voronoi trên density grid)

Tối ưu vị trí sites theo mật độ voxel 3D (PBA + Lloyd), port từ [gCentroidal-Voronoi-Tessellation](https://github.com/orzzzjq/gCentroidal-Voronoi-Tessellation). Kết quả label volume khớp bit-exact với binary `gcvt3d` trên các case parity đã kiểm tra.

Chi tiết: [`../documents/gCVT3D_integration.md`](../documents/gCVT3D_integration.md).

```python
import torch
from voronoi_utils.cuda import Voronoi, optimize_gcvt3d

density = torch.ones(128, 128, 128, device="cuda")
voronoi = Voronoi(xyz=torch.zeros(1000, 3))

result = optimize_gcvt3d(
    density, voronoi,
    depth=1, max_iter=200,
    return_labels=True, inplace=True,
)
# result.sites / result.labels / result.energy / result.elapsed_ms
# Sau inplace: voronoi.adjacency = None → cần rebuild Delaunay trước khi raytrace
```

Parity benchmark:

```bash
PYTHONPATH=.:./voronoi_utils/cuda/_ext \
  python voronoi_utils/benchmarks/bench_gcvt_parity.py \
    --size 128 --points 1000 --depth 1 --max-iter 200 \
    --gcvt3d-bin ../gCentroidal-Voronoi-Tessellation/gCVT-3D/gcvt3d
```

## Train (Radiant Foam–style)

```bash
cd /path/to/research
PYTHONPATH=.:./voronoi_utils/cuda/_ext \
  python voronoi_utils/example/radfoam/train.py \
    --config voronoi_utils/example/radfoam/config_bonsai_1k.yaml
```

Config mặc định (`config_bonsai_1k.yaml`): 1000 iter, `rays_per_batch=1e6`, `trace_max_steps=1024`, topology `gdel3d`, eval đủ test views. Data COLMAP thường nằm dưới `radfoam/data/mipnerf360/`.

## Ghi chú kỹ thuật

- **Parity với radfoam (garden 1k iter, T4)**: PSNR 23.37 / SSIM 0.602 / LPIPS 0.354 so với official 23.36 / 0.605 / 0.354. Ba nguyên nhân từng làm kém ~1.4 dB:
  1. `adjacent_offsets` (half4) cache lúc dựng Delaunay bị **stale** khi điểm di chuyển; radfoam tính lại trong mỗi forward/backward. Giờ `raytrace(..., refresh_offsets=True)` tự tính lại bằng kernel CUDA `build_adjacent_diff` (đóng góp lớn nhất).
  2. Backward không bỏ qua slab `t1 <= t0` như forward → gradient điểm sai gấp ~300 lần (cos≈0.002 so với radfoam). Đã sửa; bỏ epsilon `1e-20` ở `cell_intersection_grad` và đổi NaN/Inf thành 0 như radfoam.
  3. Khởi tạo density: radfoam hoán vị điểm nhưng không hoán vị density nên density thực chất bị xáo trộn (điểm xa bắt đầu đặc → nền). `VoronoiTrainScene(shuffle_init_density=True)` tái tạo hành vi này.

- **Delaunay**: public API chỉ `backend="gdel3d"`, chạy bằng **gDel3D native trên GPU** (đã port lên CUDA 13 / Thrust 3). Build: `bash voronoi_utils/cuda/_ext/gdel3d_native/build.sh` → `voronoi_utils/cuda/_gdel3d_native*.so`. Fallback Qhull CPU chỉ khi đặt `VORONOI_GDEL3D_ALLOW_CPU_FALLBACK=1`.
- **AABB tree** chưa port — nearest sites dùng brute-force CUDA (ổn cho start theo camera).
- Backward hỗ trợ **points + attributes** (cùng ý tưởng `cell_intersection_grad` như Radiant Foam).
- Raytrace CUDA kỳ vọng layout radfoam (SH + density). Attribute tùy chỉnh dùng `ParamLayout` như example `custom_parameter` (topology/adjacency vẫn dùng được).

## Acknowledgments

Phần lớn mã nguồn trong package này được phát triển và chỉnh sửa với sự hỗ trợ của **[Cursor](https://cursor.com)** (AI coding agent): thiết kế API độc lập khỏi radfoam, viết kernel CUDA face-walk / autograd, wiring train loop, tích hợp Delaunay qua API gDel3D, và port module **gCVT-3D**.

## References

Phương pháp và thuật toán tham khảo từ các công trình sau. Xin cite khi dùng ý tưởng tương ứng.

### Radiant Foam

Scene representation & differentiable Voronoi face-walk ray tracing:

- Project: [https://radfoam.github.io](https://radfoam.github.io)
- Code: [https://github.com/theialab/radfoam](https://github.com/theialab/radfoam)
- Paper: [arXiv:2502.01157](https://arxiv.org/abs/2502.01157)

```bibtex
@article{govindarajan2025radfoam,
  author  = {Govindarajan, Shrisudhan and Rebain, Daniel and Yi, Kwang Moo and Tagliasacchi, Andrea},
  title   = {Radiant Foam: Real-Time Differentiable Ray Tracing},
  journal = {arXiv:2502.01157},
  year    = {2025}
}
```

### gDel3D

GPU 3D Delaunay triangulation (API / upstream sources bundled under `cuda/_ext/gdel3d/`):

- Project: [https://www.comp.nus.edu.sg/~tants/gdel3d.html](https://www.comp.nus.edu.sg/~tants/gdel3d.html)
- Code: [https://github.com/ashwin/gDel3D](https://github.com/ashwin/gDel3D)
- Paper: Cao et al., *I3D* 2014 — [DOI 10.1145/2556700.2556710](https://doi.org/10.1145/2556700.2556710)

```bibtex
@inproceedings{cao2014gdel3d,
  author    = {Cao, Thanh-Tung and Nanjappa, Ashwin and Gao, Mingcen and Tan, Tiow-Seng},
  title     = {A {GPU} Accelerated Algorithm for {3D} Delaunay Triangulation},
  booktitle = {Proceedings of the 18th Meeting of the ACM SIGGRAPH Symposium on Interactive 3D Graphics and Games},
  series    = {I3D '14},
  pages     = {47--54},
  year      = {2014},
  publisher = {ACM},
  doi       = {10.1145/2556700.2556710}
}
```

### gCVT / gPBA (Centroidal Voronoi Tessellation)

GPU CVT trên lưới voxel (PBA + Lloyd multiscale), port trong `cuda/gcvt.py` / `cuda/_ext/csrc/gcvt_kernels.cu`:

- Code: [https://github.com/orzzzjq/gCentroidal-Voronoi-Tessellation](https://github.com/orzzzjq/gCentroidal-Voronoi-Tessellation)
- Paper (gCVT): Zheng et al., *IEEE TVCG* 2024 — [DOI 10.1109/TVCG.2022.3214821](https://doi.org/10.1109/TVCG.2022.3214821)
- Paper (gPBA): Cao et al., *I3D* 2010 — [DOI 10.1145/1836845.1836858](https://doi.org/10.1145/1836845.1836858)
- Tài liệu tích hợp: [`../documents/gCVT3D_integration.md`](../documents/gCVT3D_integration.md)

```bibtex
@article{zheng2024gcvt,
  author  = {Zheng, Jiaqi and Tan, Tiow-Seng},
  title   = {{gCVT}: {A} {GPU} Accelerated Algorithm for Centroidal Voronoi Tessellation},
  journal = {IEEE Transactions on Visualization and Computer Graphics},
  year    = {2024},
  volume  = {30},
  number  = {9},
  pages   = {6221--6233},
  doi     = {10.1109/TVCG.2022.3214821}
}

@inproceedings{cao2010gpba,
  author    = {Cao, Thanh-Tung and Tang, Ke and Mohamed, Anis and Tan, Tiow-Seng},
  title     = {Parallel Banding Algorithm to Compute Exact Distance Transform with the {GPU}},
  booktitle = {Proceedings of the 2010 ACM Symposium on Interactive 3D Graphics and Games},
  series    = {I3D '10},
  pages     = {83--90},
  year      = {2010},
  publisher = {ACM},
  doi       = {10.1145/1836845.1836858}
}
```
