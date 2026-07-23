# gDel3D vendor tree

Upstream: https://github.com/ashwin/gDel3D

## Status on modern CUDA (sm_75+, CUDA 12+)

The 2014 gDel3D sources do **not** compile cleanly against current Thrust/nvcc
(legacy `thrust::device_malloc` API, old arch flags). We patched
`CMakeLists.txt` to target `sm_75`, but the build still fails without a larger
port.

Therefore `backend="gdel3d"` currently uses the **SciPy/Qhull fallback**
(`gdel3d_scipy_fallback`) so the flag and adjacency path stay usable.
Native `_gdel3d_ext` remains the intended future binding once gDel3D is ported.

```bash
# attempt (expected to fail on CUDA 12 without further patches)
cd gdel3d && mkdir -p build && cd build && cmake .. && make -j
```
