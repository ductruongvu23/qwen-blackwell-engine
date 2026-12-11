#include <stdexcept>
#include <string>

#include "cuda/q6.cuh"

namespace qbe {
namespace {

constexpr int WARPS = 8;  // blocks handled per CUDA block, one warp each

void check(cudaError_t e, const char* what) {
  if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

__global__ void quantize_kernel(const __nv_bfloat16* __restrict__ src, Q6Matrix m) {
  const int64_t b = (int64_t)blockIdx.x * WARPS + threadIdx.x / 32;
  if (b >= m.blocks()) return;  // uniform per warp
  const int lane = threadIdx.x & 31;
  const float x = __bfloat162float(src[b * Q6_BLOCK + lane]);

  float amax = fabsf(x);
  for (int o = 16; o; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
  const __half hs = __float2half(amax / 31.f);
  const float s = __half2float(hs);  // quantize with the stored (rounded) scale
  const float inv = s > 0.f ? 1.f / s : 0.f;
  const int q = min(31, max(-31, __float2int_rn(x * inv))) + 32;

  const int lo = q & 15, hi = q >> 4;
  const int lo16 = __shfl_down_sync(0xffffffffu, lo, 16);
  const int hi8 = __shfl_down_sync(0xffffffffu, hi, 8);
  const int hi16 = __shfl_down_sync(0xffffffffu, hi, 16);
  const int hi24 = __shfl_down_sync(0xffffffffu, hi, 24);
  if (lane < 16) m.ql[b * 16 + lane] = (uint8_t)(lo | (lo16 << 4));
  if (lane < 8) m.qh[b * 8 + lane] = (uint8_t)(hi | (hi8 << 2) | (hi16 << 4) | (hi24 << 6));
  if (lane == 0) m.scale[b] = hs;
}

__global__ void error_kernel(const __nv_bfloat16* __restrict__ src, Q6Matrix m, double* acc,
                             unsigned long long* nonfinite) {
  double e2 = 0, r2 = 0;
  unsigned long long bad = 0;
  const int lane = threadIdx.x & 31;
  const int64_t warps = (int64_t)gridDim.x * WARPS;
  for (int64_t b = (int64_t)blockIdx.x * WARPS + threadIdx.x / 32; b < m.blocks(); b += warps) {
    const float x = __bfloat162float(src[b * Q6_BLOCK + lane]);
    if (!isfinite(x)) { ++bad; continue; }
    const float d = x - q6_get(m, b, lane);
    e2 += (double)d * d;
    r2 += (double)x * x;
  }
  for (int o = 16; o; o >>= 1) {
    e2 += __shfl_xor_sync(0xffffffffu, e2, o);
    r2 += __shfl_xor_sync(0xffffffffu, r2, o);
    bad += __shfl_xor_sync(0xffffffffu, bad, o);
  }
  if (lane == 0) {
    atomicAdd(acc, e2);
    atomicAdd(acc + 1, r2);
    atomicAdd(nonfinite, bad);
  }
}

// One warp per output row; the warp walks the row one 32-value block at a time, one lane per value,
// so x, ql and qh reads are contiguous across the warp.
// shortcut: byte loads and one block per step; vectorize / unroll blocks when profiling decode.
__global__ void gemv_kernel(Q6Matrix m, const float* __restrict__ x, float* __restrict__ y) {
  const int64_t row = (int64_t)blockIdx.x * WARPS + threadIdx.x / 32;
  if (row >= m.rows) return;
  const int lane = threadIdx.x & 31;
  const int64_t nb = m.cols / Q6_BLOCK;
  float acc = 0.f;
#pragma unroll 4
  for (int64_t j = 0; j < nb; ++j) acc += q6_get(m, row * nb + j, lane) * x[j * Q6_BLOCK + lane];
  for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
  if (lane == 0) y[row] = acc;
}

size_t align256(size_t n) { return (n + 255) / 256 * 256; }

}  // namespace

size_t q6_arena_bytes(int64_t rows, int64_t cols) {
  const size_t nb = (size_t)(rows * cols / Q6_BLOCK);
  return align256(nb * 16) + align256(nb * 8) + align256(nb * 2);
}

Q6Matrix q6_quantize_bf16(const __nv_bfloat16* src, int64_t rows, int64_t cols, DeviceArena& arena, cudaStream_t s) {
  if (rows <= 0 || cols <= 0 || cols % Q6_BLOCK)
    throw std::runtime_error("q6: cols must be a positive multiple of 32, got " + std::to_string(cols));
  Q6Matrix m;
  m.rows = rows;
  m.cols = cols;
  m.ql = static_cast<uint8_t*>(arena.alloc(m.blocks() * 16));
  m.qh = static_cast<uint8_t*>(arena.alloc(m.blocks() * 8));
  m.scale = static_cast<__half*>(arena.alloc(m.blocks() * 2));
  const int64_t grid = (m.blocks() + WARPS - 1) / WARPS;
  quantize_kernel<<<(unsigned)grid, WARPS * 32, 0, s>>>(src, m);
  check(cudaGetLastError(), "q6 quantize launch");
  return m;
}

void q6_gemv(const Q6Matrix& m, const float* x, float* y, cudaStream_t s) {
  gemv_kernel<<<(unsigned)((m.rows + WARPS - 1) / WARPS), WARPS * 32, 0, s>>>(m, x, y);
  check(cudaGetLastError(), "q6 gemv launch");
}

Q6Error q6_error(const Q6Matrix& q, const __nv_bfloat16* src, cudaStream_t s) {
  double* d_acc;
  unsigned long long* d_bad;
  check(cudaMalloc(&d_acc, 2 * sizeof(double) + sizeof(unsigned long long)), "q6 error alloc");
  d_bad = reinterpret_cast<unsigned long long*>(d_acc + 2);
  check(cudaMemsetAsync(d_acc, 0, 2 * sizeof(double) + sizeof(unsigned long long), s), "q6 error memset");
  error_kernel<<<1024, WARPS * 32, 0, s>>>(src, q, d_acc, d_bad);
  check(cudaGetLastError(), "q6 error launch");
  double h[2];
  Q6Error r;
  check(cudaMemcpyAsync(h, d_acc, sizeof h, cudaMemcpyDeviceToHost, s), "q6 error copy");
  check(cudaMemcpyAsync(&r.nonfinite, d_bad, sizeof r.nonfinite, cudaMemcpyDeviceToHost, s), "q6 error copy");
  check(cudaStreamSynchronize(s), "q6 error sync");
  cudaFree(d_acc);
  r.err2 = h[0];
  r.ref2 = h[1];
  return r;
}

}  // namespace qbe
