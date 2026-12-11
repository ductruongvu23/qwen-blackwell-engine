#pragma once
// NVFP4 weights as stored by modelopt: E2M1 codes, two per byte with the even element in the low nibble,
// one FP8 E4M3 scale per 16 values along a row, one FP32 global scale. W = e2m1 * scale * scale2.
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace qbe {

struct Nvfp4Matrix {
  int64_t rows = 0, cols = 0;
  const uint8_t* w = nullptr;      // [rows][cols / 2]
  const uint8_t* scale = nullptr;  // [rows][cols / 16], FP8 E4M3 bits
  float scale2 = 1.f;
};

// y[rows] = W x[cols] (W4A16: FP32 activations and accumulation). cols must be a multiple of 16.
void nvfp4_gemv(const Nvfp4Matrix& m, const float* x, float* y, cudaStream_t s);

#ifdef __CUDACC__  // device helpers; plain C++ users only need the struct
// E2M1 magnitudes 0, .5, 1, 1.5, 2, 3, 4, 6; bit 3 is the sign.
// Arithmetic decode: the fallback where the hardware convert (sm_120f) is not compiled in.
__device__ __forceinline__ float e2m1(int c) {
  const int e = (c >> 1) & 3, m = c & 1;
  const float mag = e == 0 ? 0.5f * m : (1.f + 0.5f * m) * (float)(1 << (e - 1));
  return (c & 8) ? -mag : mag;
}

// sum over the 8 codes of w (element 0 in the low nibble) times x[0..8).
__device__ __forceinline__ float e2m1x8_dot(uint32_t w, const float* x) {
  uint32_t h[4];
#if defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || defined(__CUDA_ARCH_SPECIFIC__)  // sm_120f: one convert per byte
  asm("{ .reg .b8 b0, b1, b2, b3;\n\tmov.b32 {b0, b1, b2, b3}, %4;\n\tcvt.rn.f16x2.e2m1x2 %0, b0;\n\t"
      "cvt.rn.f16x2.e2m1x2 %1, b1;\n\tcvt.rn.f16x2.e2m1x2 %2, b2;\n\tcvt.rn.f16x2.e2m1x2 %3, b3;\n\t}"
      : "=r"(h[0]), "=r"(h[1]), "=r"(h[2]), "=r"(h[3]) : "r"(w));
#else
  for (int i = 0; i < 4; ++i) {
    const __half2 v = __floats2half2_rn(e2m1((w >> (8 * i)) & 15), e2m1((w >> (8 * i + 4)) & 15));
    h[i] = *reinterpret_cast<const uint32_t*>(&v);
  }
#endif
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h[i]));
    s = fmaf(f.x, x[2 * i], s);
    s = fmaf(f.y, x[2 * i + 1], s);
  }
  return s;
}

// Warp-wide dot of one row with x, one lane per 16-value scale group; the result (without scale2) is in every lane.
__device__ __forceinline__ float nvfp4_row_dot(const Nvfp4Matrix& m, int64_t row, const float* __restrict__ x) {
  const int lane = threadIdx.x & 31;
  const int64_t ng = m.cols / 16;
  float acc = 0.f;
  for (int64_t g = lane; g < ng; g += 32) {
    const uint2 w = *reinterpret_cast<const uint2*>(m.w + row * (m.cols / 2) + g * 8);
    __nv_fp8_e4m3 sc;
    sc.__x = m.scale[row * ng + g];
    float xg[16];  // x must be 16-byte aligned
    for (int i = 0; i < 4; ++i) *reinterpret_cast<float4*>(xg + 4 * i) = reinterpret_cast<const float4*>(x + g * 16)[i];
    acc += (e2m1x8_dot(w.x, xg) + e2m1x8_dot(w.y, xg + 8)) * (float)sc;
  }
  for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
  return acc;
}

// A lane's share of a COLS-wide row, held in registers so one warp can reuse x over several rows: Q chunks of CB
// bytes each, chunk q of lane l at code (q * 32 + l) * 2 * CB, so each load is one contiguous span across the warp.
template <int COLS>
struct Fp4Lane {
  static constexpr int CB = COLS / 64 >= 16 ? 16 : COLS / 64;  // 2048 -> 16-byte chunks, 512 -> 8
  static constexpr int Q = COLS / 64 / CB;
  static constexpr int N = Q * CB * 2;  // codes (and x values) per lane
  static_assert(CB == 8 || CB == 16, "COLS must be 512 or a multiple of 1024");
  __device__ static int col(int q) { return (q * 32 + (threadIdx.x & 31)) * 2 * CB; }
  __device__ static void load_x(const float* __restrict__ x, float (&xr)[N]) {
#pragma unroll
    for (int q = 0; q < Q; ++q)
#pragma unroll
      for (int i = 0; i < 2 * CB; i += 4)
        *reinterpret_cast<float4*>(xr + q * 2 * CB + i) = *reinterpret_cast<const float4*>(x + col(q) + i);
  }
  // This lane's part of row . x (without scale2); sum over the warp for the whole dot.
  __device__ static float dot(const Nvfp4Matrix& m, int64_t row, const float (&xr)[N]) {
    const uint8_t* wr = m.w + row * (COLS / 2);
    const uint8_t* sr = m.scale + row * (COLS / 16);
    float acc = 0.f;
#pragma unroll
    for (int q = 0; q < Q; ++q) {
      uint32_t w[CB / 4];
      if constexpr (CB == 16) *reinterpret_cast<uint4*>(w) = *reinterpret_cast<const uint4*>(wr + col(q) / 2);
      else *reinterpret_cast<uint2*>(w) = *reinterpret_cast<const uint2*>(wr + col(q) / 2);
#pragma unroll
      for (int g = 0; g < CB / 8; ++g) {
        __nv_fp8_e4m3 sc;
        sc.__x = sr[col(q) / 16 + g];
        const float* xg = xr + q * 2 * CB + 16 * g;
        acc += (e2m1x8_dot(w[2 * g], xg) + e2m1x8_dot(w[2 * g + 1], xg + 8)) * (float)sc;
      }
    }
    return acc;
  }
};

#endif  // __CUDACC__

}  // namespace qbe
