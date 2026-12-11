#pragma once
// One Qwen4 decoder layer (Gated DeltaNet or full attention, then MoE), decode step for one token, weights in VRAM.
// The dense format is a feature flag: BF16 is the exact reference path, I8 (per-row int8) the default, Q6 smaller.
#include <string>
#include <vector>

#include "core/safetensors.h"
#include "cuda/ops.cuh"
#include "memory/device_arena.h"

namespace qbe {

enum class DenseFormat { BF16, Q6, I8 };

struct HyperConn {
  const float* norm_w = nullptr;  // [S*D]
  Linear down, up, inject;
};

struct DecoderLayer {
  static constexpr int D = 2048, S = 4, LOWRANK = 256, HK = 16, HV = 32, DH = 128, CONV = 8192, K = 4;
  static constexpr int E = 256, TOPK = 8, I = 512, SHARED_I = 512;

  bool is_attn = false;  // full attention instead of Gated DeltaNet
  HyperConn hc_attn, hc_mlp;
  // Gated DeltaNet
  Linear qkv, z, a, b, out;
  const float* conv_w = nullptr;  // [CONV][K]
  GdnParams gdn;
  // Full attention (KV cache FP32; shortcut: BF16/INT8 cache halves or quarters it, do it with the memory plan)
  Linear q_proj, k_proj, v_proj, o_proj;
  AttnParams attn;
  float *k_cache = nullptr, *v_cache = nullptr;  // [HKV][max_ctx][256]
  float *qg = nullptr, *kb = nullptr, *vb = nullptr, *qr = nullptr;
  int pos = 0;  // tokens already in the cache
  Linear router, sh_gate, sh_up, sh_down, sh_gate_logit;
  const Nvfp4Matrix* experts = nullptr;  // device [E][3]

  // Decode state, zero at sequence start.
  float* conv_state = nullptr;  // [K-1][CONV]
  float* rec_state = nullptr;   // [HV][DH][DH]

  // Scratch; x_attn, y_attn, x_mlp, y_mlp hold the last step's values for checks.
  float *hn, *t_low, *mix, *inj_raw, *inj, *x_attn, *qkv_raw, *qkv_c, *zb, *ab, *bb, *o, *y_attn;
  float *x_mlp, *logits, *topk_w, *act, *sh_g, *sh_u, *sh_out, *gate_logit, *y_mlp;
  int* topk_idx;

  // PLE (n-gram embedding injected before the attention hyper-connection; one layer in this model)
  struct Ple {
    static constexpr int NGRAM = 3, HEADS = 16, HEAD_DIM = 128, KS = 4, DIL = 3;
    Linear key_proj, value_proj;
    const float *norm_key = nullptr, *norm_query = nullptr, *norm_conv = nullptr, *conv_w = nullptr;
    std::vector<const TensorInfo*> shards;  // FP8 [rows_per_shard][128] each, concatenated along rows
    int64_t rows_per_shard = 0;
    float scale = 1.f;
    uint64_t mult[NGRAM] = {};
    int64_t head_size[HEADS] = {}, head_offset[HEADS] = {};
    int64_t eos = 0;
    // token history: last two tokens of the current segment and how many tokens it has so far
    int64_t prev[2] = {};
    int seg_len = 0;
    float *emb, *k, *v, *q, *g, *gn, *cv, *state;  // device; state [(KS-1)*DIL][S*D]
    float* emb_host = nullptr;                      // pinned staging for emb
  };
  bool has_ple = false;
  Ple ple;
};

// Final hyper-connection mixer (no inject) and lm_head.
struct ModelHead {
  HyperConn mixer;
  Linear lm_head;
  float *hn, *t_low, *mix, *x, *zeros;
};

// Uploads layer `layer`'s weights into `arena`. Dense matrices with >= 1M elements become Q6 / I8 per fmt;
// the router stays BF16 in both modes because expert selection is sensitive to it.
// max_ctx sizes the KV cache of attention layers.
// experts_in_vram = false leaves L.experts null: the caller supplies a table (see ExpertCache) before layer_step_moe.
DecoderLayer load_layer(const TensorIndex& idx, int layer, DenseFormat fmt, DeviceArena& arena, int max_ctx = 4096,
                        bool experts_in_vram = true);
void reset_state(DecoderLayer& L, cudaStream_t s);
// h: [S*D] residual streams on the device, updated in place. token: this step's input id (used by PLE).
void layer_step(DecoderLayer& L, float* h, int64_t token, cudaStream_t s);
// layer_step in two halves: everything up to the router's top-k (L.topk_idx / L.topk_w), then the experts onwards.
// Between them the caller may rewrite L.topk_idx into rows of its own L.experts table. The second half reads only
// h, L.x_mlp, L.inj, L.topk_idx and L.topk_w from the first (batched prefill saves and restores those per token).
// token < 0 on a PLE layer means the caller already ran ple_fetch for this step (so the half has no host work and can
// be captured in a CUDA graph).
void layer_step_attn_router(DecoderLayer& L, float* h, int64_t token, cudaStream_t s);
void layer_step_moe(DecoderLayer& L, float* h, cudaStream_t s);
// PLE host part for one step: reads the n-gram rows for `token`, queues their upload to L.ple.emb, updates history.
void ple_fetch(DecoderLayer& L, int64_t token, cudaStream_t s);
// The PLE table row ids for `token` given L.ple's history (host side; exposed for tests).
void ple_ids(const DecoderLayer::Ple& p, int64_t token, int64_t ids[DecoderLayer::Ple::HEADS]);

ModelHead load_head(const TensorIndex& idx, DenseFormat fmt, DeviceArena& arena);
// logits[vocab] for residual streams h [S*D].
void head_logits(ModelHead& m, const float* h, float* logits, cudaStream_t s);

}  // namespace qbe
