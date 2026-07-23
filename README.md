# voronoi_utils

Thư viện **Voronoi / Radiant Foam–style** độc lập: ray tracing khả vi phân trên GPU, **không** `import radfoam`.

Kernel CUDA viết mới (face-walk forward/backward, half4 adjacent offsets, nearest sites). Topology Delaunay theo API **gDel3D**. Pipeline train/eval dùng chung autograd CUDA (points, density, SH).

## Cấu trúc

| Module | Vai trò |
|--------|---------|
| `voronoi_utils.cuda` | Native CUDA: `raytrace` fwd+bwd, adjacency, Delaunay API |
| `voronoi_utils.python` | Pure PyTorch face-walk (prototype / so sánh) |
| `voronoi_utils.train` | Train & eval qua CUDA autograd |
| `voronoi_utils.common` | Types, COLMAP I/O, SH layout, starts |
| `voronoi_utils.benchmarks` | Smoke / so sánh (tùy chọn) |

```
voronoi_utils/
├── cuda/
│   ├── raytrace.py          # Python API + autograd
│   ├── Voronoi.py
│   ├── build_adjacency.py
│   ├── delaunay_triangulation.py
│   └── _ext/                # Extension native
│       ├── csrc/kernels.cu  # face-walk fwd/bwd + NN
│       ├── csrc/bindings.cpp
│       └── setup.py
├── python/                  # Pure PyTorch
├── train/                   # train.py + config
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

Pure PyTorch (chậm hơn, không cần extension):

```python
from voronoi_utils.python.raytrace import raytrace
raytrace(..., engine="pytorch")
```

## Train

```bash
cd /path/to/research
PYTHONPATH=.:./voronoi_utils/cuda/_ext \
  python voronoi_utils/train/train.py \
    --config voronoi_utils/train/config_bonsai_1k.yaml
```

Config mặc định (`config_bonsai_1k.yaml`): 1000 iter, `rays_per_batch=1e6`, `trace_max_steps=1024`, topology `gdel3d`, eval đủ test views. Data COLMAP thường nằm dưới `radfoam/data/mipnerf360/`.

## Ghi chú kỹ thuật

- **Delaunay**: public API chỉ `backend="gdel3d"`. Bản native gDel3D CUDA trong tree có thể chưa build trên CUDA 12; `_gdel3d_ext` fallback Qhull với cùng API.
- **AABB tree** chưa port — nearest sites dùng brute-force CUDA (ổn cho start theo camera).
- Backward hỗ trợ **points + attributes** (cùng ý tưởng `cell_intersection_grad` như Radiant Foam).

## Acknowledgments

Phần lớn mã nguồn trong package này được phát triển và chỉnh sửa với sự hỗ trợ của **[Cursor](https://cursor.com)** (AI coding agent): thiết kế API độc lập khỏi radfoam, viết kernel CUDA face-walk / autograd, wiring train loop, và tích hợp Delaunay qua API gDel3D.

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
