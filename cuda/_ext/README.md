# voronoi_utils/cuda/_ext — native CUDA extension

Build:

```bash
cd voronoi_utils/cuda/_ext
TORCH_CUDA_ARCH_LIST=7.5 python setup.py build_ext --inplace
# or first import triggers JIT via get_ext()
```

Exports (`voronoi_utils_cuda_ext`):

- `raytrace_forward` — Voronoi face-walk (optional half4 adjacent offsets)
- `raytrace_backward` — grads for points + attributes
- `nearest_sites` — brute-force NN
- `trace_benchmark` — camera-path FPS kernel

Independent of radfoam (original kernels). See root `README.md` for citations.
