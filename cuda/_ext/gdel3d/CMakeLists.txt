project(gflip3d)
cmake_minimum_required(VERSION 3.18)
find_package(CUDA QUIET REQUIRED)
set(CMAKE_BUILD_TYPE Release)
# RTX 2060 = sm_75 (upstream defaults sm_30/35 are unsupported by modern nvcc)
set(CUDA_NVCC_FLAGS
    ${CUDA_NVCC_FLAGS};
    -gencode arch=compute_75,code=sm_75
    -O3)
include_directories(
    GDelFlipping/Main
    )
cuda_add_executable(
    ${PROJECT_NAME}
    GDelFlipping/src/DelaunayChecker.cpp
    GDelFlipping/src/Demo.cpp
    GDelFlipping/src/InputCreator.cpp
    GDelFlipping/src/RandGen.cpp
    GDelFlipping/src/gDel3D/GpuDelaunay.cu
    GDelFlipping/src/gDel3D/CPU/predicates.cpp
    GDelFlipping/src/gDel3D/CPU/PredWrapper.cpp
    GDelFlipping/src/gDel3D/CPU/Splaying.cpp
    GDelFlipping/src/gDel3D/CPU/Star.cpp
    GDelFlipping/src/gDel3D/GPU/KerDivision.cu
    GDelFlipping/src/gDel3D/GPU/KerPredicates.cu
    GDelFlipping/src/gDel3D/GPU/ThrustWrapper.cu
    )
