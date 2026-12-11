#include <cstdlib>
#include <type_traits>
#include <stdexcept>
#include <string>

#include "cuda/ops.cuh"

namespace qbe {
namespace {

constexpr int WARPS = 8;

__device__ __forceinline__ float sigmoidf(float x) { return 1.f / (1.f + __expf(-x)); }
__device__ __forceinline__ float siluf(float x) { return x * sigmoidf(x); }

__device__ __forceinline__ float warp_sum(float v) {
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
// Sum over the whole block (blockDim.x a multiple of 32, at most 1024); every thread gets the result.
__device__ float block_sum(float v) {
  __shared__ float part[32];
  v = warp_sum(v);
  __syncthreads();  // part may still be read by a previous call
  if ((threadIdx.x & 31) == 0) part[threadIdx.x / 32] = v;
  __syncthreads();
  const int lane = threadIdx.x & 31;
  float t = lane < (int)blockDim.x / 32 ? part[lane] : 0.f;
  return warp_sum(t);
}

// One warp per row, 8 BF16 per lane per step.
__global__ void bf16_gemv_kernel(const __nv_bfloat16* __restrict__ w, int64_t rows, int64_t cols,
                                 const float* __restrict__ x, float* __restrict__ y) {
  const int64_t row = (int64_t)blockIdx.x * WARPS + threadIdx.x / 32;
  if (row >= rows) return;
  const int lane = threadIdx.x & 31;
  float acc = 0.f;
  for (int64_t c = lane * 8; c < cols; c += 256) {
    const uint4 v = *reinterpret_cast<const uint4*>(w + row * cols + c);
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = __bfloat1622float2(p[i]);
      acc += f.x * x[c + 2 * i] + f.y * x[c + 2 * i + 1];
    }
  }
  acc = warp_sum(acc);
  if (lane == 0) y[row] = acc;
}

// One warp per row, 16 int8 per lane per step.
__global__ void i8_gemv_kernel(const int8_t* __restrict__ w, const float* __restrict__ scale, int64_t rows, int64_t cols,
                               const float* __restrict__ x, float* __restrict__ y) {
  const int64_t row = (int64_t)blockIdx.x * WARPS + threadIdx.x / 32;
  if (row >= rows) return;
  const int lane = threadIdx.x & 31;
  float acc = 0.f;
  for (int64_t c = lane * 16; c < cols; c += 512) {
    const int4 v = *reinterpret_cast<const int4*>(w + row * cols + c);
    const int8_t* q = reinterpret_cast<const int8_t*>(&v);
    const float4* x4 = reinterpret_cast<const float4*>(x + c);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float4 f = x4[i];
      acc += (float)q[4 * i] * f.x + (float)q[4 * i + 1] * f.y + (float)q[4 * i + 2] * f.z + (float)q[4 * i + 3] * f.w;
    }
  }
  acc = warp_sum(acc);
  if (lane == 0) y[row] = acc * scale[row];
}

// The same two kernels for N input vectors x[N][cols] -> y[N][rows]: each weight row is read once for all of them.
// Per vector the arithmetic is the one-vector kernel's, in the same order, so results match it bit for bit.
template <int N>
__global__ void bf16_gemv_n_kernel(const __nv_bfloat16* __restrict__ w, int64_t rows, int64_t cols,
                                   const float* __restrict__ x, float* __restrict__ y) {
  const int64_t row = (int64_t)blockIdx.x * WARPS + threadIdx.x / 32;
  if (row >= rows) return;
  const int lane = threadIdx.x & 31;
  float acc[N] = {};
  for (int64_t c = lane * 8; c < cols; c += 256) {
    const uint4 v = *reinterpret_cast<const uint4*>(w + row * cols + c);
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = __bfloat1622float2(p[i]);
#pragma unroll
      for (int j = 0; j < N; ++j) acc[j] += f.x * x[j * cols + c + 2 * i] + f.y * x[j * cols + c + 2 * i + 1];
    }
  }
#pragma unroll
  for (int j = 0; j < N; ++j) {
    const float a = warp_sum(acc[j]);
    if (lane == 0) y[j * rows + row] = a;
  }
}

template <int N>
__global__ void i8_gemv_n_kernel(const int8_t* __restrict__ w, const float* __restrict__ scale, int64_t rows,
                                 int64_t cols, const float* __restrict__ x, float* __restrict__ y) {
  const int64_t row = (int64_t)blockIdx.x * WARPS + threadIdx.x / 32;
  if (row >= rows) return;
  const int lane = threadIdx.x & 31;
  float acc[N] = {};
  for (int64_t c = lane * 16; c < cols; c += 512) {
    const int4 v = *reinterpret_cast<const int4*>(w + row * cols + c);
    const int8_t* q = reinterpret_cast<const int8_t*>(&v);
#pragma unroll
    for (int j = 0; j < N; ++j) {
      const float4* x4 = reinterpret_cast<const float4*>(x + j * cols + c);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float4 f = x4[i];
        acc[j] += (float)q[4 * i] * f.x + (float)q[4 * i + 1] * f.y + (float)q[4 * i + 2] * f.z + (float)q[4 * i + 3] * f.w;
      }
    }
  }
#pragma unroll
  for (int j = 0; j < N; ++j) {
    const float a = warp_sum(acc[j]);
    if (lane == 0) y[j * rows + row] = a * scale[row];
  }
}

// One block per row.
__global__ void i8_quantize_kernel(const __nv_bfloat16* __restrict__ w, int64_t cols, int8_t* q, float* scale) {
  const __nv_bfloat16* r = w + (int64_t)blockIdx.x * cols;
  float m = 0.f;
  for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) m = fmaxf(m, fabsf(__bfloat162float(r[c])));
  for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
  __shared__ float part[32];
  if ((threadIdx.x & 31) == 0) part[threadIdx.x / 32] = m;
  __syncthreads();
  m = 0.f;
  for (int i = 0; i < (int)blockDim.x / 32; ++i) m = fmaxf(m, part[i]);
  const float sc = m > 0.f ? m / 127.f : 1.f;
  if (threadIdx.x == 0) scale[blockIdx.x] = sc;
  for (int64_t c = threadIdx.x; c < cols; c += blockDim.x)
    q[(int64_t)blockIdx.x * cols + c] = (int8_t)__float2int_rn(__bfloat162float(r[c]) / sc);
}

__global__ void rmsnorm_1p_kernel(const float* x, const float* __restrict__ w, float* y, int group, float eps) {
  const float* xg = x + (int64_t)blockIdx.x * group;
  float ss = 0.f;
  for (int i = threadIdx.x; i < group; i += blockDim.x) ss += xg[i] * xg[i];
  const float r = rsqrtf(block_sum(ss) / group + eps);
  float* yg = y + (int64_t)blockIdx.x * group;
  const float* wg = w + (int64_t)blockIdx.x * group;
  for (int i = threadIdx.x; i < group; i += blockDim.x) yg[i] = xg[i] * r * (1.f + wg[i]);
}

__global__ void silu_scaled_kernel(float* t, int n, float inv_s) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) t[i] = siluf(t[i] * inv_s);
}

__global__ void hc_mix_kernel(const float* __restrict__ m, const float* __restrict__ hn, float* __restrict__ x,
                              const float* __restrict__ inj_raw, float* __restrict__ inj, int S, int D) {
  const int d = blockIdx.x * blockDim.x + threadIdx.x;
  if (d < D) {
    float acc = 0.f;
    for (int s = 0; s < S; ++s) acc += sigmoidf(m[s * D + d]) * hn[s * D + d];
    x[d] = acc / S;
  }
  if (d < S) inj[d] = 2.f * sigmoidf(inj_raw[d] / S);
}

__global__ void hc_inject_kernel(float* h, const float* __restrict__ inj, const float* __restrict__ y, int S, int D) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < S * D) h[i] += inj[i / D] * y[i % D];
}

__global__ void conv_silu_kernel(const float* __restrict__ x, float* state, const float* __restrict__ w,
                                 float* __restrict__ y, int C, int K, int dil) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C) return;
  const int n = (K - 1) * dil;  // state slots; slot j*dil is the input (K-1-j)*dil steps back
  float acc = w[c * K + K - 1] * x[c];
  for (int j = 0; j < K - 1; ++j) acc += w[c * K + j] * state[(int64_t)j * dil * C + c];
  for (int t = 0; t < n - 1; ++t) state[(int64_t)t * C + c] = state[(int64_t)(t + 1) * C + c];
  state[(int64_t)(n - 1) * C + c] = x[c];
  y[c] = siluf(acc);
}

// One block per stream.
__global__ void ple_gate_kernel(const float* __restrict__ k, const float* __restrict__ q, const float* __restrict__ v,
                                float* __restrict__ out, int D) {
  const int s = blockIdx.x;
  float acc = 0.f;
  for (int d = threadIdx.x; d < D; d += blockDim.x) acc += k[s * D + d] * q[s * D + d];
  float g = block_sum(acc) / sqrtf((float)D);
  g = g == 0.f ? 0.f : copysignf(sqrtf(fmaxf(fabsf(g), 1e-6f)), g);  // torch: sign(0) = 0
  const float gate = 1.f / (1.f + expf(-g));
  for (int d = threadIdx.x; d < D; d += blockDim.x) out[s * D + d] = gate * v[d];
}

__global__ void add2_kernel(float* h, const float* __restrict__ a, const float* __restrict__ b, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) h[i] += a[i] + b[i];
}

// One block per value head, one thread per value column (128).
__global__ void gdn_step_kernel(GdnParams p, const float* __restrict__ qkv, const float* __restrict__ a,
                                const float* __restrict__ b, const float* __restrict__ z, float* state,
                                float* __restrict__ out) {
  constexpr int DK = 128;
  __shared__ float qs[DK], ks[DK];
  const int h = blockIdx.x, j = threadIdx.x;
  const int kh = h / (p.hv / p.hk);
  const float qj = qkv[kh * DK + j], kj = qkv[p.hk * DK + kh * DK + j];
  const float vj = qkv[2 * p.hk * DK + h * DK + j];
  const float qn = rsqrtf(block_sum(qj * qj) + 1e-6f), kn = rsqrtf(block_sum(kj * kj) + 1e-6f);
  qs[j] = qj * qn * rsqrtf((float)DK);
  ks[j] = kj * kn;
  __syncthreads();

  const float x = a[h] + p.dt_bias[h];
  const float softplus = x > 20.f ? x : log1pf(expf(x));  // torch default threshold
  const float decay = expf(-expf(p.a_log[h]) * softplus);
  const float beta = 1.f / (1.f + expf(-b[h]));

  float* S = state + (int64_t)h * DK * DK;  // [k][v]
  float kv = 0.f;
  for (int i = 0; i < DK; ++i) kv += S[i * DK + j] * ks[i];
  const float delta = (vj - kv * decay) * beta;
  float o = 0.f;
  for (int i = 0; i < DK; ++i) {
    const float s = S[i * DK + j] * decay + ks[i] * delta;
    S[i * DK + j] = s;
    o += s * qs[i];
  }
  const float r = rsqrtf(block_sum(o * o) / DK + p.eps);
  out[h * DK + j] = o * r * p.norm_w[j] * (1.f / (1.f + expf(-z[h * DK + j])));
}

// Blocks 0..hq-1: query heads; hq..hq+hkv-1: key heads (and the V copy). blockDim = dh.
__global__ void attn_prep_kernel(AttnParams p, const float* __restrict__ qg, const float* __restrict__ k,
                                 const float* __restrict__ v, float* __restrict__ q_out, float* k_cache,
                                 float* v_cache, int pos) {
  if (p.pos_dev) pos = *p.pos_dev;
  __shared__ float xs[256];
  const int b = blockIdx.x, d = threadIdx.x;
  const bool is_q = b < p.hq;
  const int kh = b - p.hq;
  const float x = is_q ? qg[b * 2 * p.dh + d] : k[kh * p.dh + d];
  const float r = rsqrtf(block_sum(x * x) / p.dh + p.eps);
  xs[d] = x * r * (1.f + (is_q ? p.q_norm_w : p.k_norm_w)[d]);
  __syncthreads();
  float y = xs[d];
  if (d < p.rot) {  // rotate_half over the first `rot` dims; cos/sin are cat(f, f)
    const int half = p.rot / 2, j = d % half;
    const float inv_freq = 1.f / powf(p.theta, (float)(2 * j) / p.rot);
    float sn, cs;
    sincosf((float)pos * inv_freq, &sn, &cs);
    const float rot = d < half ? -xs[d + half] : xs[d - half];
    y = y * cs + rot * sn;
  }
  if (is_q) {
    q_out[b * p.dh + d] = y;
  } else {
    const int64_t at = ((int64_t)kh * p.max_ctx + pos) * p.dh + d;
    k_cache[at] = y;
    v_cache[at] = v[kh * p.dh + d];
  }
}

// One block per query head, blockDim = dh; dynamic shared memory holds n_ctx scores.
__global__ void attn_decode_kernel(AttnParams p, const float* __restrict__ q, const float* __restrict__ k_cache,
                                   const float* __restrict__ v_cache, const float* __restrict__ qg,
                                   float* __restrict__ out, int n_ctx) {
  if (p.pos_dev) n_ctx = *p.pos_dev + 1;
  extern __shared__ float sc[];
  __shared__ float qs[256];
  const int h = blockIdx.x, d = threadIdx.x, lane = d & 31, warp = d / 32, nw = blockDim.x / 32;
  const int kh = h / (p.hq / p.hkv);
  const float* K = k_cache + (int64_t)kh * p.max_ctx * p.dh;
  const float* V = v_cache + (int64_t)kh * p.max_ctx * p.dh;
  qs[d] = q[h * p.dh + d];
  __syncthreads();
  const float scale = rsqrtf((float)p.dh);
  for (int t = warp; t < n_ctx; t += nw) {  // warp per key
    float acc = 0.f;
    for (int i = lane; i < p.dh; i += 32) acc += qs[i] * K[(int64_t)t * p.dh + i];
    acc = warp_sum(acc);
    if (lane == 0) sc[t] = acc * scale;
  }
  __syncthreads();
  float m = -INFINITY;
  for (int t = d; t < n_ctx; t += blockDim.x) m = fmaxf(m, sc[t]);
  __shared__ float mx[32];
  for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
  if (lane == 0) mx[warp] = m;
  __syncthreads();
  m = mx[0];
  for (int w = 1; w < nw; ++w) m = fmaxf(m, mx[w]);
  float e = 0.f;
  for (int t = d; t < n_ctx; t += blockDim.x) {
    const float x = expf(sc[t] - m);
    sc[t] = x;
    e += x;
  }
  const float inv = 1.f / block_sum(e);  // block_sum syncs, so all sc[] writes are visible after it
  float o = 0.f;
  for (int t = 0; t < n_ctx; ++t) o += sc[t] * V[(int64_t)t * p.dh + d];
  out[h * p.dh + d] = o * inv * sigmoidf(qg[h * 2 * p.dh + p.dh + d]);
}

// Larger value wins; ties go to the lower index (as a serial scan would pick).
__device__ __forceinline__ void warp_argmax(float& v, int& i) {
  for (int o = 16; o; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, v, o);
    const int oi = __shfl_xor_sync(0xffffffffu, i, o);
    if (ov > v || (ov == v && oi < i)) v = ov, i = oi;
  }
}
// Block-wide argmax; every thread gets the winner.
__device__ void block_argmax(float& v, int& i) {
  __shared__ float pv[32];
  __shared__ int pi[32];
  warp_argmax(v, i);
  __syncthreads();  // pv / pi may still be read by a previous call
  const int lane = threadIdx.x & 31, nw = blockDim.x / 32;
  if (lane == 0) pv[threadIdx.x / 32] = v, pi[threadIdx.x / 32] = i;
  __syncthreads();
  v = lane < nw ? pv[lane] : -INFINITY;
  i = lane < nw ? pi[lane] : 0x7fffffff;
  warp_argmax(v, i);
}

// One block of E threads (E <= 1024, multiple of 32): softmax, then k rounds of block argmax.
__global__ void router_kernel(const float* __restrict__ logits, int E, int k, int* idx, float* weight) {
  const int e = threadIdx.x;
  const float l = e < E ? logits[e] : -INFINITY;
  float mx = l;
  int dummy = e;
  block_argmax(mx, dummy);
  const float ex = e < E ? expf(l - mx) : 0.f;
  const float sum = block_sum(ex);
  float mine = e < E ? ex / sum : -INFINITY, tot = 0.f;
  for (int j = 0; j < k; ++j) {
    float v = mine;
    int i = e;
    block_argmax(v, i);
    if (e == i) mine = -INFINITY;
    tot += v;
    if (e == 0) idx[j] = i, weight[j] = v;
  }
  if (e == 0)
    for (int j = 0; j < k; ++j) weight[j] /= tot;
}

// grid (rows / WARPS, k): warp per (expert slot, intermediate row).
__global__ void moe_gate_up_kernel(const Nvfp4Matrix* __restrict__ ex, const int* __restrict__ idx,
                                   const float* __restrict__ x, float* __restrict__ act, int I) {
  const int row = blockIdx.x * WARPS + threadIdx.x / 32, j = blockIdx.y;
  if (row >= I) return;
  const int e = idx[j];
  const Nvfp4Matrix g = ex[e * 3], u = ex[e * 3 + 1];
  const float gv = nvfp4_row_dot(g, row, x) * g.scale2;
  const float uv = nvfp4_row_dot(u, row, x) * u.scale2;
  if ((threadIdx.x & 31) == 0) act[j * I + row] = siluf(gv) * uv;
}

__global__ void moe_down_kernel(const Nvfp4Matrix* __restrict__ ex, const int* __restrict__ idx,
                                const float* __restrict__ weight, int k, const float* __restrict__ act,
                                float* __restrict__ y, int D, int I) {
  const int row = blockIdx.x * WARPS + threadIdx.x / 32;
  if (row >= D) return;
  float acc = 0.f;
  for (int j = 0; j < k; ++j) {
    const Nvfp4Matrix d = ex[idx[j] * 3 + 2];
    acc += weight[j] * d.scale2 * nvfp4_row_dot(d, row, act + j * I);
  }
  if ((threadIdx.x & 31) == 0) y[row] = acc;
}

// Same maths for the model's shapes (D, I compile-time), with each warp keeping its slice of the input in registers
// and reusing it over MOE_R rows: x is then read once per warp instead of once per row.
constexpr int MOE_R = 4;

template <int D, int I>
__global__ void moe_gate_up_reg_kernel(const Nvfp4Matrix* __restrict__ ex, const int* __restrict__ idx,
                                       const float* __restrict__ x, float* __restrict__ act) {
  using F = Fp4Lane<D>;
  const int row0 = (blockIdx.x * WARPS + threadIdx.x / 32) * MOE_R, j = blockIdx.y;
  const int e = idx[j];
  const Nvfp4Matrix g = ex[e * 3], u = ex[e * 3 + 1];
  float xr[F::N];
  F::load_x(x, xr);
#pragma unroll
  for (int r = 0; r < MOE_R; ++r) {
    const float gv = warp_sum(F::dot(g, row0 + r, xr)) * g.scale2;
    const float uv = warp_sum(F::dot(u, row0 + r, xr)) * u.scale2;
    if ((threadIdx.x & 31) == 0) act[j * I + row0 + r] = siluf(gv) * uv;
  }
}

template <int D, int I>
__global__ void moe_down_reg_kernel(const Nvfp4Matrix* __restrict__ ex, const int* __restrict__ idx,
                                    const float* __restrict__ weight, int k, const float* __restrict__ act,
                                    float* __restrict__ y) {
  using F = Fp4Lane<I>;
  const int row0 = (blockIdx.x * WARPS + threadIdx.x / 32) * MOE_R;
  float acc[MOE_R] = {};
  for (int j = 0; j < k; ++j) {
    const Nvfp4Matrix d = ex[idx[j] * 3 + 2];
    float ar[F::N];
    F::load_x(act + j * I, ar);
    const float wj = weight[j] * d.scale2;
#pragma unroll
    for (int r = 0; r < MOE_R; ++r) acc[r] += wj * F::dot(d, row0 + r, ar);
  }
#pragma unroll
  for (int r = 0; r < MOE_R; ++r) {
    const float v = warp_sum(acc[r]);
    if ((threadIdx.x & 31) == 0) y[row0 + r] = v;
  }
}

__global__ void add_gated_kernel(float* y, const float* __restrict__ sh, const float* __restrict__ gl, int D) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < D) y[i] += sh[i] / (1.f + expf(-gl[0]));
}

__global__ void silu_mul_kernel(float* a, const float* __restrict__ b, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) a[i] = siluf(a[i]) * b[i];
}

unsigned blocks(int64_t n, int per) { return (unsigned)((n + per - 1) / per); }

}  // namespace

void cuda_check(cudaError_t e, const char* what) {
  if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

void i8_quantize_bf16(const __nv_bfloat16* w, int64_t rows, int64_t cols, int8_t* q, float* scale, cudaStream_t s) {
  if (cols % 16) throw std::runtime_error("i8_quantize: cols not a multiple of 16");
  i8_quantize_kernel<<<(unsigned)rows, 256, 0, s>>>(w, cols, q, scale);
  cuda_check(cudaGetLastError(), "i8 quantize");
}

void linear(const Linear& w, const float* x, float* y, cudaStream_t s) {
  if (w.i8) {
    i8_gemv_kernel<<<blocks(w.rows, WARPS), WARPS * 32, 0, s>>>(w.i8, w.i8_scale, w.rows, w.cols, x, y);
    cuda_check(cudaGetLastError(), "i8 gemv");
    return;
  }
  if (w.q6.ql) {
    q6_gemv(w.q6, x, y, s);
    return;
  }
  if (!w.bf16 || w.cols % 8) throw std::runtime_error("linear: no weights or cols not a multiple of 8");
  bf16_gemv_kernel<<<blocks(w.rows, WARPS), WARPS * 32, 0, s>>>(w.bf16, w.rows, w.cols, x, y);
  cuda_check(cudaGetLastError(), "bf16 gemv");
}

void linear_n(const Linear& w, const float* x, float* y, int n, cudaStream_t s) {
  if (w.q6.ql || n > 4 || (!w.i8 && (!w.bf16 || w.cols % 8))) {  // Q6, or more vectors than the kernels take
    for (int j = 0; j < n; ++j) linear(w, x + j * w.cols, y + j * w.rows, s);
    return;
  }
  const unsigned g = blocks(w.rows, WARPS);
  auto go = [&](auto tag) {
    constexpr int N = decltype(tag)::value;
    if (w.i8) i8_gemv_n_kernel<N><<<g, WARPS * 32, 0, s>>>(w.i8, w.i8_scale, w.rows, w.cols, x, y);
    else bf16_gemv_n_kernel<N><<<g, WARPS * 32, 0, s>>>(w.bf16, w.rows, w.cols, x, y);
  };
  switch (n) {
    case 1: go(std::integral_constant<int, 1>{}); break;
    case 2: go(std::integral_constant<int, 2>{}); break;
    case 3: go(std::integral_constant<int, 3>{}); break;
    default: go(std::integral_constant<int, 4>{}); break;
  }
  cuda_check(cudaGetLastError(), "gemv n");
}

void rmsnorm_1p(const float* x, const float* w, float* y, int groups, int group, float eps, cudaStream_t s) {
  rmsnorm_1p_kernel<<<groups, 256, 0, s>>>(x, w, y, group, eps);
  cuda_check(cudaGetLastError(), "rmsnorm");
}

void silu_scaled(float* t, int n, float inv_s, cudaStream_t s) {
  silu_scaled_kernel<<<blocks(n, 256), 256, 0, s>>>(t, n, inv_s);
  cuda_check(cudaGetLastError(), "silu_scaled");
}

void hc_mix(const float* m, const float* hn, float* x, const float* inj_raw, float* inj, int S, int D, cudaStream_t s) {
  hc_mix_kernel<<<blocks(D, 256), 256, 0, s>>>(m, hn, x, inj_raw, inj, S, D);
  cuda_check(cudaGetLastError(), "hc_mix");
}

void hc_inject(float* h, const float* inj, const float* y, int S, int D, cudaStream_t s) {
  hc_inject_kernel<<<blocks((int64_t)S * D, 256), 256, 0, s>>>(h, inj, y, S, D);
  cuda_check(cudaGetLastError(), "hc_inject");
}

void conv_silu_step(const float* x, float* state, const float* w, float* y, int C, int K, cudaStream_t s, int dil) {
  if (K < 2 || dil < 1) throw std::runtime_error("conv: K >= 2, dil >= 1");
  conv_silu_kernel<<<blocks(C, 256), 256, 0, s>>>(x, state, w, y, C, K, dil);
  cuda_check(cudaGetLastError(), "conv_silu");
}

void ple_gate(const float* k, const float* q, const float* v, float* out, int S, int D, cudaStream_t s) {
  ple_gate_kernel<<<S, 256, 0, s>>>(k, q, v, out, D);
  cuda_check(cudaGetLastError(), "ple_gate");
}

void add2(float* h, const float* a, const float* b, int n, cudaStream_t s) {
  add2_kernel<<<blocks(n, 256), 256, 0, s>>>(h, a, b, n);
  cuda_check(cudaGetLastError(), "add2");
}

void gdn_step(const GdnParams& p, const float* qkv, const float* a, const float* b, const float* z, float* state,
              float* out, cudaStream_t s) {
  gdn_step_kernel<<<p.hv, 128, 0, s>>>(p, qkv, a, b, z, state, out);
  cuda_check(cudaGetLastError(), "gdn_step");
}

void attn_prep(const AttnParams& p, const float* qg, const float* k, const float* v, float* q_out, float* k_cache,
               float* v_cache, int pos, cudaStream_t s) {
  if (p.dh != 256 || pos < 0 || pos >= p.max_ctx) throw std::runtime_error("attn_prep: dh must be 256, pos < max_ctx");
  attn_prep_kernel<<<p.hq + p.hkv, p.dh, 0, s>>>(p, qg, k, v, q_out, k_cache, v_cache, pos);
  cuda_check(cudaGetLastError(), "attn_prep");
}

void attn_decode(const AttnParams& p, const float* q, const float* k_cache, const float* v_cache, const float* qg,
                 float* out, int n_ctx, cudaStream_t s) {
  if (n_ctx < 1 || n_ctx > 8192 || n_ctx > p.max_ctx) throw std::runtime_error("attn_decode: n_ctx out of range");
  if (p.pos_dev && p.max_ctx > 8192) throw std::runtime_error("attn_decode: max_ctx > 8192");
  attn_decode_kernel<<<p.hq, p.dh, (p.pos_dev ? p.max_ctx : n_ctx) * sizeof(float), s>>>(p, q, k_cache, v_cache, qg, out, n_ctx);
  cuda_check(cudaGetLastError(), "attn_decode");
}

void router_topk(const float* logits, int E, int k, int* idx, float* weight, cudaStream_t s) {
  if (E > 1024 || E % 32 || k > E) throw std::runtime_error("router: E must be a multiple of 32, <= 1024");
  router_kernel<<<1, E, 0, s>>>(logits, E, k, idx, weight);
  cuda_check(cudaGetLastError(), "router");
}

void moe_experts(const Nvfp4Matrix* experts, const int* idx, const float* weight, int k, const float* x, float* act,
                 float* y, int D, int I, cudaStream_t s) {
  static const bool old = std::getenv("QBE_OLD_MOE") != nullptr;  // the row-per-warp kernels, for comparison
  if (D == 2048 && I == 512 && !old) {
    moe_gate_up_reg_kernel<2048, 512><<<dim3(I / (WARPS * MOE_R), k), WARPS * 32, 0, s>>>(experts, idx, x, act);
    cuda_check(cudaGetLastError(), "moe gate_up");
    moe_down_reg_kernel<2048, 512><<<D / (WARPS * MOE_R), WARPS * 32, 0, s>>>(experts, idx, weight, k, act, y);
    cuda_check(cudaGetLastError(), "moe down");
    return;
  }
  moe_gate_up_kernel<<<dim3(blocks(I, WARPS), k), WARPS * 32, 0, s>>>(experts, idx, x, act, I);
  cuda_check(cudaGetLastError(), "moe gate_up");
  moe_down_kernel<<<blocks(D, WARPS), WARPS * 32, 0, s>>>(experts, idx, weight, k, act, y, D, I);
  cuda_check(cudaGetLastError(), "moe down");
}

void add_gated(float* y, const float* shared, const float* gate_logit, int D, cudaStream_t s) {
  add_gated_kernel<<<blocks(D, 256), 256, 0, s>>>(y, shared, gate_logit, D);
  cuda_check(cudaGetLastError(), "add_gated");
}

void silu_mul(float* a, const float* b, int n, cudaStream_t s) {
  silu_mul_kernel<<<blocks(n, 256), 256, 0, s>>>(a, b, n);
  cuda_check(cudaGetLastError(), "silu_mul");
}

}  // namespace qbe
