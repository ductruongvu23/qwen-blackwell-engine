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
// The same for any prefix, e.g. "mtp.layers.0.".
DecoderLayer load_layer_at(const TensorIndex& idx, const std::string& prefix, DenseFormat fmt, DeviceArena& arena,
                           int max_ctx, bool experts_in_vram);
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
// dst: where the rows go on the device (default L.ple.emb).
void ple_fetch(DecoderLayer& L, int64_t token, cudaStream_t s, float* dst = nullptr);
// The PLE table row ids for `token` given L.ple's history (host side; exposed for tests).
void ple_ids(const DecoderLayer::Ple& p, int64_t token, int64_t ids[DecoderLayer::Ple::HEADS]);

// A few tokens through one layer at a time (speculative verification): every dense matrix is read once for all of
// them (linear_n); attention and the DeltaNet / PLE recurrences go token by token, in order. One scratch set serves
// all layers. Each token's arithmetic is the one-token path's, so results match layer_step bit for bit.
struct LayerBatch {
  static constexpr int N = 2;
  int n = N;
  float* h;        // [N][S*D] residual streams, updated in place
  int* pos;        // device [N]: attention positions
  float* ple_emb;  // [N][16 * 128]: PLE rows per token (ple_fetch with dst)
  float *hn, *t_low, *mix, *inj_raw, *inj, *x_attn, *qg, *kb, *vb, *qr, *o, *y_attn, *qkv_raw, *qkv_c, *zb, *ab, *bb;
  float *x_mlp, *logits, *topk_w, *act, *sh_g, *sh_u, *sh_out, *gate_logit, *y_mlp, *zeros;
  int* topk_idx;  // [N][TOPK]: expert ids after layer_pre_n; the caller rewrites them into slots for layer_moe_n
};
LayerBatch make_layer_batch();
// snap_*: if set, the recurrent state right after token 0 is copied there (null on attention layers / no PLE).
void layer_pre_n(DecoderLayer& L, LayerBatch& b, float* snap_rec, float* snap_conv, float* snap_ple, cudaStream_t s);
void layer_moe_n(DecoderLayer& L, LayerBatch& b, cudaStream_t s);

ModelHead load_head(const TensorIndex& idx, DenseFormat fmt, DeviceArena& arena);
// logits[n][vocab] for b.h.
void head_logits_n(ModelHead& m, LayerBatch& b, float* logits, cudaStream_t s);

// The checkpoint's multi-token-prediction layer (`mtp.*`), used as a draft model: from the last layer's streams at
// position t and the embedding of token t+1 it predicts token t+2. transformers ignores these weights; the wiring here
// (per-stream fc_hidden + fc_embedding, one full-attention layer, its own final mixer, the shared lm_head) is the one
// tools/reference/mtp_probe.py found to agree with the main model (13/20 vs 2-3/20 for the alternatives).
struct MtpHead {
  const float *norm_e = nullptr, *norm_h = nullptr;
  Linear fc_e, fc_h;
  DecoderLayer layer;  // experts through the caller's table
  ModelHead head;
  float *emb, *e_proj, *hn, *h, *zeros;  // emb: the caller uploads token t+1's embedding [D] here
};
MtpHead load_mtp(const TensorIndex& idx, DenseFormat fmt, DeviceArena& arena, int max_ctx, const ModelHead& main);
// m.h = the MTP layer's input streams, from h_last [S*D] and m.emb. Then run the layer halves on m.h and head_logits.
void mtp_input(MtpHead& m, const float* h_last, cudaStream_t s);
// logits[vocab] for residual streams h [S*D].
void head_logits(ModelHead& m, const float* h, float* logits, cudaStream_t s);

}  // namespace qbe
