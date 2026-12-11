#pragma once
// Q6: symmetric 6-bit blocks of 32 values along a row, one FP16 scale per block.
// Per block: ql[16] low nibbles (value i and i+16 share a byte), qh[8] high 2 bits
// (byte k holds values k, k+8, k+16, k+24), scale. q in [-31, 31] stored as q + 32.
// shortcut: FP16 scales give 6.5 bpw; Extensa's FP8-scale variant is 6.25 bpw (~35 more expert slots) — switch if slots matter.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "memory/device_arena.h"

namespace qbe {

constexpr int Q6_BLOCK = 32;

struct Q6Matrix {
  int64_t rows = 0, cols = 0;
  uint8_t* ql = nullptr;    // [blocks][16]
  uint8_t* qh = nullptr;    // [blocks][8]
  __half* scale = nullptr;  // [blocks]
  __host__ __device__ int64_t blocks() const { return rows * cols / Q6_BLOCK; }
};

// Bytes a [rows, cols] matrix takes in Q6 including arena alignment padding.
size_t q6_arena_bytes(int64_t rows, int64_t cols);

// Quantizes a row-major BF16 matrix (device memory) into `arena`. cols must be a multiple of 32.
Q6Matrix q6_quantize_bf16(const __nv_bfloat16* src, int64_t rows, int64_t cols, DeviceArena& arena, cudaStream_t s);

// Error of `q` against its source: sum (x - deq)^2, sum x^2, and count of non-finite source values.
struct Q6Error { double err2 = 0, ref2 = 0; unsigned long long nonfinite = 0; };
Q6Error q6_error(const Q6Matrix& q, const __nv_bfloat16* src, cudaStream_t s);

// y[rows] = W x[cols], FP32 activations and accumulation.
void q6_gemv(const Q6Matrix& m, const float* x, float* y, cudaStream_t s);

// Dequantizes value `lane` (0..31) of block `b`; shared by every Q6 kernel and host-side checks.
__host__ __device__ __forceinline__ float q6_get(const Q6Matrix& m, int64_t b, int lane) {
  const uint8_t* ql = m.ql + b * 16;
  const uint8_t* qh = m.qh + b * 8;
  int lo = lane < 16 ? (ql[lane] & 15) : (ql[lane - 16] >> 4);
  int hi = (qh[lane & 7] >> (2 * (lane >> 3))) & 3;
  return (float)((lo | (hi << 4)) - 32) * __half2float(m.scale[b]);
}

}  // namespace qbe
