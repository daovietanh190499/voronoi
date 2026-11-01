#!/usr/bin/env bash
# Build native GPU gDel3D and install it as voronoi_utils/cuda/_gdel3d_native*.so
set -e
export PATH=/usr/local/cuda/bin:$PATH CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-7.5} MAX_JOBS=${MAX_JOBS:-8}
here="$(cd "$(dirname "$0")" && pwd)"
cd "$here"
python setup.py build_ext --build-lib /tmp/gdel_lib --build-temp /tmp/gdel_tmp
cp /tmp/gdel_lib/_gdel3d_native*.so "$here/../.."
