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
            ],
            include_dirs=[str(csrc)],
            extra_compile_args={
                "cxx": ["-O3"],
                "nvcc": ["-O3", "--use_fast_math"],
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
