
from pathlib import Path
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension, CUDA_HOME

here = Path(__file__).resolve().parent
src  = here.parent / "gdel3d" / "GDelFlipping" / "src"
g    = src / "gDel3D"

sources = [
    here / "binding.cpp",
    here / "gdel3d_api.cu",
    g / "GpuDelaunay.cu",
    g / "GPU" / "KerDivision.cu",
    g / "GPU" / "KerPredicates.cu",
    g / "GPU" / "ThrustWrapper.cu",
    g / "CPU" / "predicates.cpp",
    g / "CPU" / "PredWrapper.cpp",
    g / "CPU" / "Splaying.cpp",
    g / "CPU" / "Star.cpp",
]

setup(
    name="gdel3d_native",
    ext_modules=[
        CUDAExtension(
            name="_gdel3d_native",
            sources=[str(s) for s in sources],
            include_dirs=[str(src), str(Path(CUDA_HOME)/"include"/"cccl")],
            extra_compile_args={
                # RealType = double (khong dinh nghia REAL_TYPE_FP32). Khong dung fast-math:
                # predicates Shewchuk can phep nhan/cong chinh xac => tat FMA contraction.
                "cxx":  ["-O2", "-std=c++17", "-ffp-contract=off", "-fno-strict-aliasing", "-w", "-DTHRUST_DISABLE_ABI_NAMESPACE", "-DTHRUST_IGNORE_ABI_NAMESPACE_ERROR", "-DCUB_DISABLE_NAMESPACE_MAGIC", "-DCUB_IGNORE_NAMESPACE_MAGIC_ERROR"],
                "nvcc": ["-O3", "-std=c++17", "--fmad=false", "-w", "-DTHRUST_DISABLE_ABI_NAMESPACE", "-DTHRUST_IGNORE_ABI_NAMESPACE_ERROR", "-DCUB_DISABLE_NAMESPACE_MAGIC", "-DCUB_IGNORE_NAMESPACE_MAGIC_ERROR"],
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
