// gCVT-3D CUDA kernels ported into voronoi_utils
// Original: MIT License, Copyright (c) 2020 Zheng Jiaqi @NUSComputing
// Kernel logic is kept identical to the upstream gCVT-3D reference to
// maximise parity.  Only the buffer management, Python bindings glue, and
// decode utilities are new.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>

#include <cmath>
#include <climits>
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "gcvt.h"

// ---------------------------------------------------------------------------
// Encoding macros (identical to upstream gCVT.h)
// ---------------------------------------------------------------------------
#define GCVT_MARKER    (-2147483648)
#define GCVT_MAX_INT    2147483647

#define ENCODE(x, y, z, a, b) \
    (((x) << 20) | ((y) << 10) | (z) | ((a) << 31) | ((b) << 30))
#define DECODE(value, x, y, z) \
    x = ((value) >> 20) & 0x3ff; \
    y = ((value) >> 10) & 0x3ff; \
    z =  (value)        & 0x3ff
#define NOTSITE(value)  (((value) >> 31) & 1)
#define HASNEXT(value)  (((value) >> 30) & 1)
#define GET_X(value)    (((value) >> 20) & 0x3ff)
#define GET_Y(value)    (((value) >> 10) & 0x3ff)
#define GET_Z(value)    (NOTSITE((value)) ? GCVT_MAX_INT : ((value) & 0x3ff))

#define TOID(x, y, z, size)  ((((z) * (size)) + (y)) * (size) + (x))
#define MARKER GCVT_MARKER

// Block dims — must match upstream for PBA correctness
#define BLOCKX    32
#define BLOCKY     4
#define BLOCKSIZE 32

// ---------------------------------------------------------------------------
// Kernel implementations (verbatim from upstream gCVTKernel.h)
// ---------------------------------------------------------------------------

__global__ void kernelFloodZ(int *input, int *output, int size)
{
    int tx = blockIdx.x * blockDim.x + threadIdx.x;
    int ty = blockIdx.y * blockDim.y + threadIdx.y;
    int tz = 0;

    int plane = size * size;
    int id = TOID(tx, ty, tz, size);
    int pixel1, pixel2;

    pixel1 = ENCODE(0,0,0,1,0);

    for (int i = 0; i < size; i++, id += plane) {
        pixel2 = input[id];
        if (!NOTSITE(pixel2)) pixel1 = pixel2;
        output[id] = pixel1;
    }

    int dist1, dist2, nz;
    id -= plane + plane;

    for (int i = size - 2; i >= 0; i--, id -= plane) {
        nz    = GET_Z(pixel1);
        dist1 = abs(nz - (tz + i));
        pixel2 = output[id];
        nz    = GET_Z(pixel2);
        dist2 = abs(nz - (tz + i));
        if (dist2 < dist1) pixel1 = pixel2;
        output[id] = pixel1;
    }
}

#define LL long long
__device__ bool dominate(LL x_1, LL y_1, LL z_1,
                          LL x_2, LL y_2, LL z_2,
                          LL x_3, LL y_3, LL z_3,
                          LL x_0, LL z_0)
{
    LL k_1 = y_2 - y_1, k_2 = y_3 - y_2;
    return (((y_1 + y_2) * k_1 +
             ((x_2 - x_1) * (x_1 + x_2 - (x_0 << 1)) +
              (z_2 - z_1) * (z_1 + z_2 - (z_0 << 1)))) * k_2
            >
            ((y_2 + y_3) * k_2 +
             ((x_3 - x_2) * (x_2 + x_3 - (x_0 << 1)) +
              (z_3 - z_2) * (z_2 + z_3 - (z_0 << 1)))) * k_1);
}
#undef LL

__global__ void kernelMaurerAxis(int *input, int *stack, int size)
{
    int tx = blockIdx.x * blockDim.x + threadIdx.x;
    int tz = blockIdx.y * blockDim.y + threadIdx.y;
    int ty = 0;
    int id = TOID(tx, ty, tz, size);

    int lasty = 0;
    int x1, y1, z1, x2, y2, z2, nx, ny, nz;
    int p = ENCODE(0,0,0,1,0), s1 = ENCODE(0,0,0,1,0), s2 = ENCODE(0,0,0,1,0);
    int flag = 0;

    for (ty = 0; ty < size; ++ty, id += size) {
        p = input[id];
        if (!NOTSITE(p)) {
            while (HASNEXT(s2)) {
                DECODE(s1, x1, y1, z1);
                DECODE(s2, x2, y2, z2);
                DECODE(p,  nx, ny, nz);
                if (!dominate(x1, y2, z1, x2, lasty, z2, nx, ty, nz, tx, tz))
                    break;
                lasty = y2; s2 = s1; y2 = y1;
                if (HASNEXT(s2)) s1 = stack[TOID(tx, y2, tz, size)];
            }
            DECODE(p, nx, ny, nz);
            s1 = s2;
            s2 = ENCODE(nx, lasty, nz, 0, flag);
            y2 = lasty;
            lasty = ty;
            stack[id] = s2;
            flag = 1;
        }
    }
    if (NOTSITE(p))
        stack[TOID(tx, ty - 1, tz, size)] = ENCODE(0, lasty, 0, 1, flag);
}

__global__ void kernelColorAxis(int *input, int *output, int size)
{
    __shared__ int block[BLOCKSIZE][BLOCKSIZE];

    int col = threadIdx.x;
    int tid = threadIdx.y;
    int tx  = blockIdx.x * blockDim.x + col;
    int tz  = blockIdx.y;

    int x1, y1, z1, x2, y2, z2;
    int last1 = ENCODE(0,0,0,1,0), last2 = ENCODE(0,0,0,1,0), lasty;
    long long dx, dy, dz, best, dist;

    lasty = size - 1;
    last2 = input[TOID(tx, lasty, tz, size)];
    DECODE(last2, x2, y2, z2);

    if (NOTSITE(last2)) {
        lasty = y2;
        if (HASNEXT(last2)) {
            last2 = input[TOID(tx, lasty, tz, size)];
            DECODE(last2, x2, y2, z2);
        }
    }
    if (HASNEXT(last2)) {
        last1 = input[TOID(tx, y2, tz, size)];
        DECODE(last1, x1, y1, z1);
    }

    int y_start, y_end, n_step = size / blockDim.x;
    for (int step = 0; step < n_step; ++step) {
        y_start = size - step * blockDim.x - 1;
        y_end   = size - (step + 1) * blockDim.x;

        for (int ty = y_start - tid; ty >= y_end; ty -= blockDim.y) {
            dx = x2 - tx; dy = lasty - ty; dz = z2 - tz;
            best = dx*dx + dy*dy + dz*dz;

            while (HASNEXT(last2)) {
                dx = x1 - tx; dy = y2 - ty; dz = z1 - tz;
                dist = dx*dx + dy*dy + dz*dz;
                if (dist > best) break;
                best = dist; lasty = y2; last2 = last1;
                DECODE(last2, x2, y2, z2);
                if (HASNEXT(last2)) {
                    last1 = input[TOID(tx, y2, tz, size)];
                    DECODE(last1, x1, y1, z1);
                }
            }
            block[threadIdx.x][ty - y_end] = ENCODE(lasty, x2, z2, NOTSITE(last2), 0);
        }
        __syncthreads();
        if (!threadIdx.y) {
            int id = TOID(y_end + threadIdx.x, blockIdx.x * blockDim.x, tz, size);
            for (int i = 0; i < blockDim.x; i++, id += size)
                output[id] = block[i][threadIdx.x];
        }
        __syncthreads();
    }
}

__global__ void kernelFill(int *array, int value, int size)
{
    int tx = blockIdx.x * blockDim.x + threadIdx.x;
    int ty = blockIdx.y * blockDim.y + threadIdx.y;
    int tz = blockIdx.z;
    array[TOID(tx, ty, tz, size)] = value;
}

__global__ void kernelCalcDensity(float *last, float *output, int size)
{
    int tx = blockIdx.x * blockDim.x + threadIdx.x;
    int ty = blockIdx.y * blockDim.y + threadIdx.y;
    int tz = blockIdx.z;
    int lx = tx << 1, ly = ty << 1, lz = tz << 1, ls = size << 1;
    float rho = 0.f;
    rho += last[TOID(lx,     ly,     lz,     ls)];
    rho += last[TOID(lx,     ly,     lz + 1, ls)];
    rho += last[TOID(lx,     ly + 1, lz,     ls)];
    rho += last[TOID(lx,     ly + 1, lz + 1, ls)];
    rho += last[TOID(lx + 1, ly,     lz,     ls)];
    rho += last[TOID(lx + 1, ly,     lz + 1, ls)];
    rho += last[TOID(lx + 1, ly + 1, lz,     ls)];
    rho += last[TOID(lx + 1, ly + 1, lz + 1, ls)];
    output[TOID(tx, ty, tz, size)] = rho / 8.f;
}

__global__ void kernelZoomIn(int *input, int *output, int size)
{
    int tx = blockIdx.x * blockDim.x + threadIdx.x;
    int ty = blockIdx.y * blockDim.y + threadIdx.y;
    int tz = blockIdx.z;
    int lx = tx << 1, ly = ty << 1, lz = tz << 1, ls = size << 1;
    int pixel, x, y, z;
    pixel = input[TOID(tx, ty, tz, size)];
    if (!NOTSITE(pixel)) {
        DECODE(pixel, x, y, z);
        pixel = ENCODE(x<<1, y<<1, z<<1, 0, 0);
    }
    output[TOID(lx, ly, lz, ls)] = pixel;
}

__global__ void kernelCalcProduct(float *density,
                                   float *totalX, float *totalY,
                                   float *totalZ, float *totalW, int size)
{
    int tx = blockIdx.x * blockDim.x + threadIdx.x;
    int ty = blockIdx.y * blockDim.y + threadIdx.y;
    int tz = blockIdx.z;
    int id = TOID(tx, ty, tz, size);
    float rho = density[id];
    totalX[id] = rho * tx;
    totalY[id] = rho * ty;
    totalZ[id] = rho * tz;
    totalW[id] = rho;
}

extern __shared__ int sharedVoro[];
__global__ void kernel2DVoronoi(int *voronoi, int *output, int size)
{
    int tid = threadIdx.x;
    int tx, ty = blockIdx.x, tz = blockIdx.y;
    int id = TOID(0, ty, tz, size);
    for (tx = tid; tx < size; tx += blockDim.x) sharedVoro[tx] = MARKER;
    __syncthreads();
    int pixel, x, y, z;
    for (tx = tid; tx < size; tx += blockDim.x) {
        pixel = voronoi[id + tx];
        DECODE(pixel, x, y, z);
        sharedVoro[x] = pixel;
    }
    __syncthreads();
    for (tx = tid; tx < size; tx += blockDim.x)
        output[id + tx] = sharedVoro[tx];
}

__global__ void kernelTotalX(int *voronoi,
                              float *totalX, float *totalY,
                              float *totalZ, float *totalW, int size)
{
    int tid = threadIdx.x;
    int tx, ty = blockIdx.x, tz = blockIdx.y;
    int id = TOID(0, ty, tz, size), toid;
    int pixel, x, y, z;
    for (tx = tid; tx < size; tx += blockDim.x) {
        __syncthreads();
        pixel = voronoi[id + tx];
        DECODE(pixel, x, y, z);
        if (x != tx) {
            toid = id + x;
            atomicAdd(totalX + toid, totalX[id + tx]);
            atomicAdd(totalY + toid, totalY[id + tx]);
            atomicAdd(totalZ + toid, totalZ[id + tx]);
            atomicAdd(totalW + toid, totalW[id + tx]);
        }
    }
}

__global__ void kernelTotalYZ(int *voronoi,
                               float *totalX, float *totalY,
                               float *totalZ, float *totalW, int size)
{
    int tx = blockIdx.x * blockDim.x + threadIdx.x;
    int ty = blockIdx.y * blockDim.y + threadIdx.y;
    int tz = blockIdx.z;
    int id = TOID(tx, ty, tz, size);
    int x, y, z;
    int pixel = voronoi[id];
    DECODE(pixel, x, y, z);
    if (NOTSITE(pixel)) return;
    if (ty == y && tz == z) return;
    int tid = TOID(x, y, z, size);
    atomicAdd(totalX + tid, totalX[id]);
    atomicAdd(totalY + tid, totalY[id]);
    atomicAdd(totalZ + tid, totalZ[id]);
    atomicAdd(totalW + tid, totalW[id]);
}

__global__ void kernelUpdateCentroid(int *voronoi, int *output,
                                     float *totalX, float *totalY,
                                     float *totalZ, float *totalW,
                                     float omiga, int size)
{
    int tx = blockIdx.x * blockDim.x + threadIdx.x;
    int ty = blockIdx.y * blockDim.y + threadIdx.y;
    int tz = blockIdx.z;
    int id = TOID(tx, ty, tz, size);
    int x, y, z;
    int pixel = voronoi[id];
    DECODE(pixel, x, y, z);
    if (tx != x || ty != y || tz != z) return;
    float pX = totalX[id], pY = totalY[id], pZ = totalZ[id], pW = totalW[id];
    float _x = pX / pW, _y = pY / pW, _z = pZ / pW;
    x = (int)(tx * 1.0 + (_x - tx * 1.0) * omiga + 0.5f);
    y = (int)(ty * 1.0 + (_y - ty * 1.0) * omiga + 0.5f);
    z = (int)(tz * 1.0 + (_z - tz * 1.0) * omiga + 0.5f);
    x = max(min(x, size - 1), 0);
    y = max(min(y, size - 1), 0);
    z = max(min(z, size - 1), 0);
    pixel = ENCODE(x, y, z, 0, 0);
    id = TOID(x, y, z, size);
    output[id] = pixel;
}

__global__ void kernelEnergyValue(int *voronoi, float *density,
                                   float *energy, int size)
{
    int tx = blockIdx.x * blockDim.x + threadIdx.x;
    int ty = blockIdx.y * blockDim.y + threadIdx.y;
    int tz = blockIdx.z;
    int id = TOID(tx, ty, tz, size);
    int x, y, z;
    int pixel = voronoi[id];
    float rho = density[id];
    DECODE(pixel, x, y, z);
    float dx = (tx - x) * 2.0f / size;
    float dy = (ty - y) * 2.0f / size;
    float dz = (tz - z) * 2.0f / size;
    energy[id] = rho * (dx*dx + dy*dy + dz*dz);
}

template <unsigned int blockSize>
__device__ void warpReduce(volatile float *sdata, unsigned int tid)
{
    if (blockSize >= 64) sdata[tid] += sdata[tid + 32];
    if (blockSize >= 32) sdata[tid] += sdata[tid + 16];
    if (blockSize >= 16) sdata[tid] += sdata[tid +  8];
    if (blockSize >=  8) sdata[tid] += sdata[tid +  4];
    if (blockSize >=  4) sdata[tid] += sdata[tid +  2];
    if (blockSize >=  2) sdata[tid] += sdata[tid +  1];
}

template <unsigned int blockSize>
__global__ void kernelReduce(float *input, float *output, unsigned int n)
{
    __shared__ float sdata[blockSize];
    unsigned int tid  = threadIdx.x;
    unsigned int i    = blockIdx.x * (blockSize * 2) + tid;
    unsigned int gSz  = blockSize * 2 * gridDim.x;
    sdata[tid] = 0.f;
    while (i < n) { sdata[tid] += input[i] + input[i + blockSize]; i += gSz; }
    __syncthreads();
    if (blockSize >= 512) { if (tid < 256) sdata[tid] += sdata[tid + 256]; __syncthreads(); }
    if (blockSize >= 256) { if (tid < 128) sdata[tid] += sdata[tid + 128]; __syncthreads(); }
    if (blockSize >= 128) { if (tid <  64) sdata[tid] += sdata[tid +  64]; __syncthreads(); }
    if (tid < 32) warpReduce<blockSize>(sdata, tid);
    if (tid == 0) output[blockIdx.x] = sdata[0];
}

// ---------------------------------------------------------------------------
// Host-side orchestration (mirrors gCVTHost.cu)
// ---------------------------------------------------------------------------
namespace vu_gcvt {

// ---- upstream CPU PRNG (same algorithm, same seed handling) ----
static unsigned long _z, _w, _jsr, _jcong;
static void randinit(unsigned long x_) { _z = _w = _jsr = _jcong = x_; }
static unsigned long znew() { return (_z = 36969*(_z & 0xfffful) + (_z >> 16)); }
static unsigned long wnew() { return (_w = 18000*(_w & 0xfffful) + (_w >> 16)); }
static unsigned long MWC()  { return ((znew() << 16) + wnew()); }
static unsigned long SHR3() { _jsr ^= (_jsr << 17); _jsr ^= (_jsr >> 13); return (_jsr ^= (_jsr << 5)); }
static unsigned long CONG() { return (_jcong = 69069 * _jcong + 1234567); }
static unsigned long rand_int() { return ((MWC() ^ CONG()) + SHR3()); }
static double rand01() { return ((double)rand_int() / ((double)ULONG_MAX + 1.0)); }

// ---- Buffer management ----
GCVTBuffers *gcvt_alloc(int S)
{
    auto *buf = new GCVTBuffers{};
    buf->texSize = S;
    buf->buffer  = 0;
    size_t n = (size_t)S * S * S;
    cudaMalloc((void**)&buf->textures[0], n * sizeof(int));
    cudaMalloc((void**)&buf->textures[1], n * sizeof(int));
    cudaMalloc((void**)&buf->totalX, n * sizeof(float));
    cudaMalloc((void**)&buf->totalY, n * sizeof(float));
    cudaMalloc((void**)&buf->totalZ, n * sizeof(float));
    cudaMalloc((void**)&buf->totalW, n * sizeof(float));
    cudaMalloc((void**)&buf->energyTex, n * sizeof(float));
    cudaMalloc((void**)&buf->energyScalar, sizeof(float));
    for (int i = 0; i < 10; ++i) {
        int s = S >> i;
        if (s < 64) { buf->density[i] = nullptr; break; }
        cudaMalloc((void**)&buf->density[i], (size_t)s*s*s * sizeof(float));
    }
    // Named pointers — upstream convention
    buf->voronoi = buf->textures[0];
    buf->temp    = buf->textures[1];
    return buf;
}

void gcvt_free(GCVTBuffers *buf)
{
    cudaFree(buf->textures[0]); cudaFree(buf->textures[1]);
    cudaFree(buf->totalX); cudaFree(buf->totalY);
    cudaFree(buf->totalZ); cudaFree(buf->totalW);
    cudaFree(buf->energyTex); cudaFree(buf->energyScalar);
    for (int i = 0; i < 10 && buf->density[i]; ++i)
        cudaFree(buf->density[i]);
    delete buf;
}

// ---- PBA phases (named-pointer style matching upstream cvtVoronoi/cvtTemp) ----
static void pba3DColorZAxis(GCVTBuffers *buf)
{
    int S = buf->texSize;
    dim3 block(BLOCKX, BLOCKY);
    dim3 grid(S / BLOCKX, S / BLOCKY);
    kernelFloodZ<<<grid, block>>>(buf->voronoi, buf->temp, S);
    std::swap(buf->voronoi, buf->temp);
    buf->buffer = 1 ^ buf->buffer;
}

static void pba3DComputeProximatePointsYAxis(GCVTBuffers *buf)
{
    int S = buf->texSize;
    dim3 block(BLOCKX, BLOCKY);
    dim3 grid(S / BLOCKX, S / BLOCKY);
    kernelMaurerAxis<<<grid, block>>>(buf->voronoi, buf->temp, S);
    // Note: upstream does NOT swap here; temp holds the Maurer stack output.
}

static void pba3DColorYAxis(GCVTBuffers *buf)
{
    int S = buf->texSize;
    dim3 block(BLOCKSIZE, 2);
    dim3 grid(S / BLOCKSIZE, S);
    // Reads from temp (Maurer result), writes to voronoi
    kernelColorAxis<<<grid, block>>>(buf->temp, buf->voronoi, S);
    // No swap — voronoi now holds the colored result
}

static void pba3DCompute(GCVTBuffers *buf)
{
    // Exact upstream sequence:
    // pba3DColorZAxis         -> voronoi = Z-flooded result
    // pba3DComputeProximatePointsYAxis -> temp = Maurer stack
    // pba3DColorYAxis         -> voronoi = Y-colored
    // pba3DComputeProximatePointsYAxis -> temp = Maurer stack (again)
    // pba3DColorYAxis         -> voronoi = final colored Voronoi
    pba3DColorZAxis(buf);
    pba3DComputeProximatePointsYAxis(buf);
    pba3DColorYAxis(buf);
    pba3DComputeProximatePointsYAxis(buf);
    pba3DColorYAxis(buf);
    // After this: buf->voronoi = current Voronoi, buf->temp = scratch
}

// ---- Density pyramid ----
static void calcDensity(GCVTBuffers *buf, int fullSize)
{
    dim3 block(BLOCKX, BLOCKY);
    for (int i = 1; i < 10; ++i) {
        int s = fullSize >> i;
        if (s < 64 || !buf->density[i]) break;
        dim3 grid(s / BLOCKX, s / BLOCKY, s);
        kernelCalcDensity<<<grid, block>>>(buf->density[i-1], buf->density[i], s);
    }
}

// ---- ZoomIn (mirrors upstream gCVTZoomIn exactly) ----
static void zoomIn(GCVTBuffers *buf)
{
    int S = buf->texSize;
    int Sl = S << 1;
    dim3 block(BLOCKX, BLOCKY);
    // Fill cvtTemp at size Sl
    dim3 gridFill(Sl / BLOCKX, Sl / BLOCKY, Sl);
    kernelFill<<<gridFill, block>>>(buf->temp, MARKER, Sl);
    // Zoom voronoi into temp
    dim3 gridZoom(S / BLOCKX, S / BLOCKY, S);
    kernelZoomIn<<<gridZoom, block>>>(buf->voronoi, buf->temp, S);
    // Upstream: cvtVoronoi = cvtTemp; cvtTemp = old_voronoi; flip buffer
    std::swap(buf->voronoi, buf->temp);
    buf->buffer = 1 ^ buf->buffer;
    buf->texSize = Sl;
}

// ---- Centroid (mirrors upstream gCVTComputeCentroid exactly) ----
static void computeCentroid(GCVTBuffers *buf, int scaleIdx)
{
    int S = buf->texSize;
    dim3 block(BLOCKX, BLOCKY);
    dim3 grid3d(S / BLOCKX, S / BLOCKY, S);
    // kernelCalcProduct reads density, writes totalX/Y/Z/W
    kernelCalcProduct<<<grid3d, block>>>(buf->density[scaleIdx],
                                         buf->totalX, buf->totalY,
                                         buf->totalZ, buf->totalW, S);
    // kernel2DVoronoi: reads cvtVoronoi, writes cvtTemp
    dim3 block1d(BLOCKSIZE);
    dim3 grid2d(S, S);
    int smem = S * 4;
    kernel2DVoronoi<<<grid2d, block1d, smem>>>(buf->voronoi, buf->temp, S);
    // kernelTotalX: reads cvtVoronoi, atomics into totalX/Y/Z/W
    kernelTotalX<<<grid2d, block1d>>>(buf->voronoi,
                                       buf->totalX, buf->totalY,
                                       buf->totalZ, buf->totalW, S);
    // kernelTotalYZ: reads cvtTemp, atomics into totalX/Y/Z/W
    kernelTotalYZ<<<grid3d, block>>>(buf->temp,
                                      buf->totalX, buf->totalY,
                                      buf->totalZ, buf->totalW, S);
}

// ---- UpdateCentroid (mirrors upstream gCVTUpdateCentroid exactly) ----
static void updateCentroid(GCVTBuffers *buf, float omiga)
{
    int S = buf->texSize;
    dim3 block(BLOCKX, BLOCKY);
    dim3 grid3d(S / BLOCKX, S / BLOCKY, S);
    // Fill cvtTemp with MARKER
    kernelFill<<<grid3d, block>>>(buf->temp, MARKER, S);
    // Move sites: read voronoi, write to temp
    kernelUpdateCentroid<<<grid3d, block>>>(buf->voronoi, buf->temp,
                                             buf->totalX, buf->totalY,
                                             buf->totalZ, buf->totalW,
                                             omiga, S);
    // Upstream: cvtVoronoi = cvtTemp; cvtTemp = old; flip
    std::swap(buf->voronoi, buf->temp);
    buf->buffer = 1 ^ buf->buffer;
}

// ---- Energy ----
static float computeEnergy(GCVTBuffers *buf, int scaleIdx, int cvtScale)
{
    int S = buf->texSize;
    dim3 block(BLOCKX, BLOCKY);
    dim3 grid3d(S / BLOCKX, S / BLOCKY, S);
    kernelEnergyValue<<<grid3d, block>>>(buf->voronoi,
                                          buf->density[scaleIdx],
                                          buf->energyTex, S);

    const int kBS = 512;
    int n = S * S * S;
    int blocksPerGrid;
    do {
        blocksPerGrid = min((int)ceilf((float)n / kBS), 32768);
        kernelReduce<kBS><<<blocksPerGrid, kBS>>>(buf->energyTex, buf->energyTex, n);
        n = blocksPerGrid;
    } while (n > kBS);
    if (n > 1) kernelReduce<kBS><<<1, kBS>>>(buf->energyTex, buf->energyTex, n);

    float h;
    cudaMemcpy(&h, buf->energyTex, sizeof(float), cudaMemcpyDeviceToHost);
    return h * powf(8.f, (float)cvtScale);
}

// ---- Site seeding (same PRNG as upstream) ----
static void seedSites(GCVTBuffers *buf, int32_t *host_tmp,
                      int nPoints, const GCVTSeedMode &seed)
{
    // When depth > 0, upstream temporarily doubles texSize for seeding
    // then halves it.  We follow the same convention: siteSize = texSize*2
    // when called from gcvt_run (before the first scale loop).
    int siteSize = buf->texSize << 1;
    int nVoxels  = siteSize * siteSize * siteSize;

    if (seed.seed_volume != nullptr) {
        // Use caller-provided volume
        memcpy(host_tmp, seed.seed_volume, (size_t)nVoxels * sizeof(int32_t));
    } else {
        for (int i = 0; i < nVoxels; ++i) host_tmp[i] = MARKER;
        randinit(seed.rng_seed);
        for (int i = 0; i < nPoints; ++i) {
            int tx, ty, tz, id;
            do {
                tx = (int)(rand01() * siteSize);
                ty = (int)(rand01() * siteSize);
                tz = (int)(rand01() * siteSize);
                id = TOID(tx, ty, tz, siteSize);
            } while (host_tmp[id] != MARKER);
            host_tmp[id] = ENCODE(tx, ty, tz, 0, 0);
        }
    }
    // Upload to voronoi (current Voronoi buffer, matching upstream convention)
    cudaMemcpy(buf->voronoi, host_tmp,
               (size_t)nVoxels * sizeof(int32_t), cudaMemcpyHostToDevice);
    // Note: buf->texSize stays at the halved value; callers advance it.
}

// ---- Main orchestrator ----
void gcvt_run(GCVTBuffers       *buf,
              const float       *density_d,
              const GCVTSeedMode &seed,
              int32_t           *output_d,
              int32_t           *host_tmp,
              GCVTConfig         cfg,
              float             *energy_out,
              int               *iter_out)
{
    int S      = cfg.grid_size;
    int depth  = cfg.depth;

    // Clamp depth so no scale drops below 64
    for (int i = 0; i < depth; ++i) {
        if ((S >> i) < 64) { depth = i; break; }
    }

    // Upload density
    cudaMemcpy(buf->density[0], density_d,
               (size_t)S*S*S * sizeof(float), cudaMemcpyDeviceToDevice);
    calcDensity(buf, S);

    // Seed sites at coarse scale.
    // Upstream: texSize >>= depth; generateRandomPoints(output, nPoints);
    // generateRandomPoints internally uses (texSize<<1) as the site grid,
    // then halves it back.  So after seeding buf->texSize is still S>>depth.
    buf->texSize = S >> depth;
    seedSites(buf, host_tmp, cfg.n_points, seed);
    // seedSites kept buf->texSize unchanged (same as upstream)

    float omiga      = 2.f;
    int   iteration  = 0;
    float energy     = 0.f;
    float lastEnergy = 1e18f;

    // Upstream loop: for (cvtScale = depth-1; ~cvtScale; --cvtScale)
    // At start of each scale body: texSize <<= 1
    for (int cvtScale = depth - 1; cvtScale >= 0; --cvtScale) {
        buf->texSize <<= 1;
        int scaleIdx = cvtScale;

        do {
            ++iteration;
            pba3DCompute(buf);

            if (iteration % 10 == 0) {
                energy = computeEnergy(buf, scaleIdx, cvtScale);
            }
            computeCentroid(buf, scaleIdx);
            updateCentroid(buf, omiga);

            if (iteration % 10 == 0) {
                float diff = lastEnergy - energy;
                float grad = diff / 10.f;
                omiga = fminf(2.f, 1.f + 1e-4f * diff);
                if (cvtScale > 0) {
                    if (grad < 5.f) break;
                } else {
                    if (grad < 1e-4f) break;
                }
                lastEnergy = energy;
            }
        } while (iteration < cfg.max_iter);

        if (cvtScale > 0) zoomIn(buf);
    }

    // Final PBA (upstream always does one more pba3DCompute after the loop)
    pba3DCompute(buf);

    cudaMemcpy(output_d, buf->voronoi,
               (size_t)S*S*S * sizeof(int32_t), cudaMemcpyDeviceToDevice);

    *energy_out = energy;
    *iter_out   = iteration;
}

// ---- Decode sites ----
int gcvt_decode_sites(const int32_t *labels, int S, int max_sites,
                      int32_t *sites_xyz_out)
{
    int count = 0;
    size_t n = (size_t)S * S * S;
    for (size_t i = 0; i < n && count < max_sites; ++i) {
        int v = labels[i];
        if (v == MARKER || NOTSITE(v)) continue;
        int x = GET_X(v), y = GET_Y(v), z = GET_Z(v);
        // Only record when voxel IS the site cell (tx==x, ty==y, tz==z)
        int tx = (int)(i % S);
        int ty = (int)((i / S) % S);
        int tz = (int)(i / ((size_t)S * S));
        if (tx == x && ty == y && tz == z) {
            sites_xyz_out[count * 3 + 0] = x;
            sites_xyz_out[count * 3 + 1] = y;
            sites_xyz_out[count * 3 + 2] = z;
            ++count;
        }
    }
    return count;
}

}  // namespace vu_gcvt

// ---------------------------------------------------------------------------
// PyTorch / Pybind entry point
// ---------------------------------------------------------------------------
namespace vu_cuda {

std::tuple<at::Tensor, at::Tensor, float, int>
launch_gcvt_run(at::Tensor density, int n_points,
                int depth, int max_iter,
                at::Tensor seed_xyz)
{
    TORCH_CHECK(density.is_cuda(), "density must be a CUDA tensor");
    TORCH_CHECK(density.dim() == 3, "density must be 3D (S,S,S)");
    int S = (int)density.size(0);
    TORCH_CHECK(density.size(1) == S && density.size(2) == S, "density must be cubic");
    TORCH_CHECK(S >= 64 && S % 32 == 0 && S < 1024,
                "grid_size must be >= 64, < 1024, and multiple of 32");
    TORCH_CHECK(n_points > 0 && n_points < S * S * S, "invalid n_points");
    TORCH_CHECK(depth >= 1,
                "depth must be >= 1 (depth=0 overflows seed buffer; "
                "matches upstream gcvt3d default of depth=1)");

    density = density.contiguous().to(torch::kFloat32);

    // Allocate scratch buffers
    vu_gcvt::GCVTBuffers *buf = vu_gcvt::gcvt_alloc(S);

    // Host scratch for seeding
    size_t nVox = (size_t)S * S * S;
    std::vector<int32_t> host_tmp(nVox);

    // Build seed mode
    vu_gcvt::GCVTSeedMode seed_mode;
    seed_mode.seed_volume = nullptr;
    seed_mode.rng_seed    = 0;

    // Output label volume on device
    at::Tensor labels_d = torch::empty({S, S, S},
                              torch::dtype(torch::kInt32).device(density.device()));

    vu_gcvt::GCVTConfig cfg;
    cfg.grid_size = S;
    cfg.n_points  = n_points;
    cfg.depth     = depth;
    cfg.max_iter  = max_iter;

    float energy = 0.f;
    int   n_iter = 0;

    vu_gcvt::gcvt_run(buf,
                      density.data_ptr<float>(),
                      seed_mode,
                      labels_d.data_ptr<int32_t>(),
                      host_tmp.data(),
                      cfg,
                      &energy, &n_iter);

    cudaDeviceSynchronize();

    // Copy labels to host to decode sites
    std::vector<int32_t> labels_h(nVox);
    cudaMemcpy(labels_h.data(), labels_d.data_ptr<int32_t>(),
               nVox * sizeof(int32_t), cudaMemcpyDeviceToHost);

    std::vector<int32_t> sites_raw(n_points * 3);
    int n_sites = vu_gcvt::gcvt_decode_sites(labels_h.data(), S, n_points,
                                              sites_raw.data());

    at::Tensor sites_t = torch::from_blob(
        sites_raw.data(), {n_sites, 3}, torch::kInt32).clone();

    vu_gcvt::gcvt_free(buf);

    return {labels_d, sites_t, energy, n_iter};
}

}  // namespace vu_cuda
