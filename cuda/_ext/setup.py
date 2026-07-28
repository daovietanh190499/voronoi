from pathlib import Path
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

root = Path(__file__).parent
csrc = root / "csrc"

setup(
    name="voronoi_utils_cuda",
    ext_modules=[
        CUDAExtension(
            name="voronoi_utils_cuda_ext",
            sources=[
                str(csrc / "bindings.cpp"),
                str(csrc / "kernels.cu"),
                str(csrc / "gcvt_kernels.cu"),
            ],
            include_dirs=[str(csrc)],
            extra_compile_args={
                "cxx": ["-O3"],
                # -O3 for raytrace; no --use_fast_math so gCVT stays parity-safe.
                "nvcc": ["-O3"],
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
