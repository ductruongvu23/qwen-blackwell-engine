#pragma once
// Decode (batch 1) building blocks for one Qwen4 layer. Activations are FP32. Semantics: docs/architecture/qwen4_forward.md.
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "cuda/nvfp4.cuh"
#include "cuda/q6.cuh"

namespace qbe {

void cuda_check(cudaError_t e, const char* what);

// A dense weight either as the checkpoint's BF16 (exact path, the reference) or Q6 (the default VRAM format).
struct Linear {
  int64_t rows = 0, cols = 0;
  const __nv_bfloat16* bf16 = nullptr;  // set for the BF16 path
  Q6Matrix q6;                          // set (q6.ql != nullptr) for the Q6 path
  const int8_t* i8 = nullptr;           // set for the int8 path: [rows][cols], W = i8 * i8_scale[row]
  const float* i8_scale = nullptr;
};
// Per-row symmetric int8 (absmax / 127) of a BF16 [rows][cols] matrix on the device. cols % 16 == 0.
void i8_quantize_bf16(const __nv_bfloat16* w, int64_t rows, int64_t cols, int8_t* q, float* scale, cudaStream_t s);
// y[rows] = W x.
void linear(const Linear& w, const float* x, float* y, cudaStream_t s);
// y[n][rows] = W x[n][cols]: the weights are read once for all n vectors (n <= 4; more, or Q6, loops linear()).
void linear_n(const Linear& w, const float* x, float* y, int n, cudaStream_t s);

// y = x * rsqrt(mean(x^2) + eps) * (1 + w), per group of `group` values (n = groups * group). y may alias x.
void rmsnorm_1p(const float* x, const float* w, float* y, int groups, int group, float eps, cudaStream_t s);

// Hyper-connection pieces (GatedResidual). D = hidden, S = streams.
//   t = silu(t / S)                                     (in place, n values)
void silu_scaled(float* t, int n, float inv_s, cudaStream_t s);
//   x[d] = mean_s sigmoid(m[s*D+d]) * hn[s*D+d];  inj[s] = 2 * sigmoid(inj_raw[s] / S)
void hc_mix(const float* m, const float* hn, float* x, const float* inj_raw, float* inj, int S, int D, cudaStream_t s);
//   h[s*D+d] += inj[s] * y[d]
void hc_inject(float* h, const float* inj, const float* y, int S, int D, cudaStream_t s);

// Depthwise causal conv (kernel K, dilation dil) + silu over C channels for one new input x. state holds the
// (K-1)*dil previous inputs as [(K-1)*dil][C], oldest first, shifted in place. w is [C][K]; w[c][K-1] multiplies the
// newest input, w[c][j] the input (K-1-j)*dil steps back.
void conv_silu_step(const float* x, float* state, const float* w, float* y, int C, int K, cudaStream_t s, int dil = 1);

// PLE gate: per stream s, g = <k_s, q_s> / sqrt(D), g = sign(g) sqrt(max(|g|, 1e-6)); out_s = sigmoid(g) * v.
void ple_gate(const float* k, const float* q, const float* v, float* out, int S, int D, cudaStream_t s);
// h[n] += a + b
void add2(float* h, const float* a, const float* b, int n, cudaStream_t s);

// One Gated DeltaNet token step. qkv: conv output [2*HK*128 + HV*128]; a, b: [HV]; z: [HV*128];
// state: [HV][128 k][128 v] FP32, updated in place; out: [HV*128] = RMSNormGated(o) * sigmoid(z).
struct GdnParams {
  int hk = 16, hv = 32;
  const float* a_log = nullptr;    // [HV]
  const float* dt_bias = nullptr;  // [HV]
  const float* norm_w = nullptr;   // [128]
  float eps = 1e-6f;
};
void gdn_step(const GdnParams& p, const float* qkv, const float* a, const float* b, const float* z, float* state,
              float* out, cudaStream_t s);

// Full attention, one token at position `pos`. Head dim must be 256 (one thread per element).
struct AttnParams {
  int hq = 16, hkv = 2, dh = 256, rot = 64, max_ctx = 0;
  float theta = 1e7f, eps = 1e-6f;
  const float* q_norm_w = nullptr;  // [dh], 1+w
  const float* k_norm_w = nullptr;  // [dh], 1+w
  // When set, the position is read on the device (pos = *pos_dev, n_ctx = pos + 1) and the host-side pos / n_ctx
  // arguments are ignored, so a captured CUDA graph stays valid from step to step.
  const int* pos_dev = nullptr;
};
// qg: q_proj output [hq][2*dh] (query, then gate per head); k, v: [hkv*dh]. Writes normed+RoPE'd q to q_out [hq*dh]
// and K, V for `pos` into the caches [hkv][max_ctx][dh].
void attn_prep(const AttnParams& p, const float* qg, const float* k, const float* v, float* q_out, float* k_cache,
               float* v_cache, int pos, cudaStream_t s);
// Dense causal attention over positions 0..n_ctx-1, then * sigmoid(gate): out [hq*dh].
// shortcut: dense attention equals the QSA indexer only while n_ctx <= 2048 (all groups selected); add the indexer
// before longer contexts. Scores live in shared memory, so n_ctx <= 8192.
void attn_decode(const AttnParams& p, const float* q, const float* k_cache, const float* v_cache, const float* qg,
                 float* out, int n_ctx, cudaStream_t s);

// softmax(logits[E]) -> top-k -> renormalize. Writes idx[k] and weight[k] on the device (no host sync).
void router_topk(const float* logits, int E, int k, int* idx, float* weight, cudaStream_t s);

// Routed experts for one token, all k in two launches. experts: device table [E][3] = gate, up, down.
// act: scratch [k][I]. y[D] = sum_j weight[j] * down_e(silu(gate_e x) * up_e x).
void moe_experts(const Nvfp4Matrix* experts, const int* idx, const float* weight, int k, const float* x, float* act,
                 float* y, int D, int I, cudaStream_t s);

// y[D] += sigmoid(*gate_logit) * shared[D]
void add_gated(float* y, const float* shared, const float* gate_logit, int D, cudaStream_t s);
// a[n] = silu(a) * b
void silu_mul(float* a, const float* b, int n, cudaStream_t s);

}  // namespace qbe
