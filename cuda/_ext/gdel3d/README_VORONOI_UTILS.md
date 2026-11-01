# gDel3D vendor tree

Upstream: https://github.com/ashwin/gDel3D

## Status: ported to CUDA 13 / Thrust 3 (sm_75+)

Patches applied to the 2014 sources:

- `GPU/GPUDecl.h`: explicit `<thrust/device_malloc.h>` etc. includes.
- `GPU/KerCommon.h`: `<cuda_runtime.h>` instead of removed `device_functions.h`.
- `GPU/KerPredicates.cu`: `int_as_float` -> `__int_as_float`.
- `GPU/CudaWrapper.h`: `cudaDeviceProp::clockRate` -> `cudaDeviceGetAttribute`.
- `gdel3d_native/setup.py`: `-DTHRUST_DISABLE_ABI_NAMESPACE` (+ CUB) so host-compiled
  `.cpp` and nvcc objects agree on mangled Thrust symbols; `--fmad=false` for exact predicates.

Build + install:

```bash
bash voronoi_utils/cuda/_ext/gdel3d_native/build.sh
```

Verified: identical tetrahedra set vs SciPy/Qhull on random 1k and 100k points
(100k: ~0.1 s on T4 vs ~3.2 s Qhull).
