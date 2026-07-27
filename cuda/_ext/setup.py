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
                # gcvt_kernels.cu uses conservative -O2 (no fast_math) to
                # preserve parity with the upstream standalone binary.
                # Both files share the same nvcc flags; fast_math is safe for
                # raytrace kernels but kept off here for numerical parity.
                "nvcc": ["-O2"],
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
