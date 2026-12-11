#include <cuda_fp8.h>

#include <cstdlib>
#include <cstring>
#include <stdexcept>

#include "model/decoder_layer.h"

namespace qbe {
namespace {

struct Loader {
  const TensorIndex& idx;
  DeviceArena& arena;
  DenseFormat fmt;
  std::vector<uint8_t> raw;

  const TensorInfo& info(const std::string& name, const char* dtype) {
    auto it = idx.find(name);
    if (it == idx.end()) throw std::runtime_error("missing tensor " + name);
    if (it->second.dtype != dtype) throw std::runtime_error(name + ": expected " + dtype + ", got " + it->second.dtype);
    return it->second;
  }
  void* upload(const void* p, size_t n) {
    void* d = arena.alloc(n);
    cuda_check(cudaMemcpy(d, p, n, cudaMemcpyHostToDevice), "upload");
    return d;
  }
  // BF16 tensor -> FP32 on the device (norm weights, conv taps, small vectors).
  const float* f32(const std::string& name, int64_t expect) {
    const TensorInfo& t = info(name, "BF16");
    if (t.numel() != expect) throw std::runtime_error(name + ": unexpected size");
    read_tensor(t, raw);
    std::vector<float> f(t.numel());
    for (size_t i = 0; i < f.size(); ++i) {
      const uint32_t u = (uint32_t)reinterpret_cast<const uint16_t*>(raw.data())[i] << 16;
      std::memcpy(&f[i], &u, 4);
    }
    return static_cast<const float*>(upload(f.data(), f.size() * 4));
  }
  Linear linear(const std::string& name, int64_t rows, int64_t cols, bool quantize = true) {
    const TensorInfo& t = info(name, "BF16");
    if (t.shape.size() != 2 || t.shape[0] != rows || t.shape[1] != cols) throw std::runtime_error(name + ": bad shape");
    read_tensor(t, raw);
    // QBE_KEEP_BF16=a,b,...: matrices whose name contains any of these stay BF16 (precision experiments).
    if (const char* keep = std::getenv("QBE_KEEP_BF16"))
      for (const char *b = keep, *e; *b; b = *e ? e + 1 : e) {
        e = std::strchr(b, ',');
        if (!e) e = b + std::strlen(b);
        if (e > b && name.find(std::string(b, e)) != std::string::npos) quantize = false;
      }
    Linear w;
    w.rows = rows;
    w.cols = cols;
    if (fmt == DenseFormat::I8 && quantize && rows * cols >= (1 << 20)) {
      __nv_bfloat16* tmp;
      cuda_check(cudaMalloc(&tmp, raw.size()), "i8 staging");
      cuda_check(cudaMemcpy(tmp, raw.data(), raw.size(), cudaMemcpyHostToDevice), "i8 staging copy");
      int8_t* q = static_cast<int8_t*>(arena.alloc(rows * cols));
      float* sc = scratch(rows);
      i8_quantize_bf16(tmp, rows, cols, q, sc, 0);
      cuda_check(cudaDeviceSynchronize(), "i8 quantize");
      cudaFree(tmp);
      w.i8 = q;
      w.i8_scale = sc;
    } else if (fmt == DenseFormat::Q6 && quantize && rows * cols >= (1 << 20)) {
      __nv_bfloat16* tmp;
      cuda_check(cudaMalloc(&tmp, raw.size()), "q6 staging");
      cuda_check(cudaMemcpy(tmp, raw.data(), raw.size(), cudaMemcpyHostToDevice), "q6 staging copy");
      w.q6 = q6_quantize_bf16(tmp, rows, cols, arena, 0);
      cuda_check(cudaDeviceSynchronize(), "q6 quantize");
      cudaFree(tmp);
    } else {
      w.bf16 = static_cast<const __nv_bfloat16*>(upload(raw.data(), raw.size()));
    }
    return w;
  }
  Nvfp4Matrix nvfp4(const std::string& p, int64_t rows, int64_t cols) {
    Nvfp4Matrix m;
    m.rows = rows;
    m.cols = cols;
    const TensorInfo& w = info(p + ".weight", "U8");
    if (w.shape.size() != 2 || w.shape[0] != rows || w.shape[1] * 2 != cols) throw std::runtime_error(p + ": bad shape");
    read_tensor(w, raw);
    m.w = static_cast<const uint8_t*>(upload(raw.data(), raw.size()));
    const TensorInfo& sc = info(p + ".weight_scale", "F8_E4M3");
    if (sc.numel() != rows * cols / 16) throw std::runtime_error(p + ": bad scale shape");
    read_tensor(sc, raw);
    m.scale = static_cast<const uint8_t*>(upload(raw.data(), raw.size()));
    read_tensor(info(p + ".weight_scale_2", "F32"), raw);
    std::memcpy(&m.scale2, raw.data(), 4);
    return m;
  }
  HyperConn hc(const std::string& p, bool inject = true) {
    using L = DecoderLayer;
    HyperConn h;
    h.norm_w = f32(p + ".hc_norm.weight", L::S * L::D);
    h.down = linear(p + ".input_mix_weight_down.weight", L::LOWRANK, L::S * L::D);
    h.up = linear(p + ".input_mix_weight_up.weight", L::S * L::D, L::LOWRANK);
    if (inject) h.inject = linear(p + ".block_inject_weight.weight", L::S, L::S * L::D);
    return h;
  }
  template <class T> std::vector<T> host(const std::string& name, const char* dtype, int64_t n) {
    const TensorInfo& t = info(name, dtype);
    if (t.numel() != n || t.nbytes != n * sizeof(T)) throw std::runtime_error(name + ": unexpected size");
    read_tensor(t, raw);
    std::vector<T> v(n);
    std::memcpy(v.data(), raw.data(), raw.size());
    return v;
  }
  float* scratch(size_t n) { return static_cast<float*>(arena.alloc(n * 4)); }
};

void hyper_connection(const HyperConn& w, DecoderLayer& L, const float* h, float* x, cudaStream_t s) {
  rmsnorm_1p(h, w.norm_w, L.hn, L.S, L.D, 1e-6f, s);
  linear(w.down, L.hn, L.t_low, s);
  silu_scaled(L.t_low, L.LOWRANK, 1.f / L.S, s);
  linear(w.up, L.t_low, L.mix, s);
  linear(w.inject, L.hn, L.inj_raw, s);
  hc_mix(L.mix, L.hn, x, L.inj_raw, L.inj, L.S, L.D, s);
}

}  // namespace

DecoderLayer load_layer(const TensorIndex& idx, int layer, DenseFormat fmt, DeviceArena& arena, int max_ctx,
                        bool experts_in_vram) {
  return load_layer_at(idx, "model.language_model.layers." + std::to_string(layer) + ".", fmt, arena, max_ctx,
                       experts_in_vram);
}

DecoderLayer load_layer_at(const TensorIndex& idx, const std::string& p, DenseFormat fmt, DeviceArena& arena,
                           int max_ctx, bool experts_in_vram) {
  using L = DecoderLayer;
  Loader ld{idx, arena, fmt, {}};
  DecoderLayer g;
  g.hc_attn = ld.hc(p + "attn_hyper_connection");
  g.hc_mlp = ld.hc(p + "mlp_hyper_connection");
  g.is_attn = idx.count(p + "self_attn.q_proj.weight") > 0;
  if (g.is_attn) {
    const std::string sa = p + "self_attn.";
    AttnParams& ap = g.attn;
    const int qd = ap.hq * ap.dh, kvd = ap.hkv * ap.dh;
    g.q_proj = ld.linear(sa + "q_proj.weight", 2 * qd, L::D);
    g.k_proj = ld.linear(sa + "k_proj.weight", kvd, L::D);
    g.v_proj = ld.linear(sa + "v_proj.weight", kvd, L::D);
    g.o_proj = ld.linear(sa + "o_proj.weight", L::D, qd);
    ap.q_norm_w = ld.f32(sa + "q_norm.weight", ap.dh);
    ap.k_norm_w = ld.f32(sa + "k_norm.weight", ap.dh);
    ap.max_ctx = max_ctx;
    g.k_cache = ld.scratch((size_t)kvd * max_ctx);
    g.v_cache = ld.scratch((size_t)kvd * max_ctx);
    g.qg = ld.scratch(2 * qd);
    g.kb = ld.scratch(kvd);
    g.vb = ld.scratch(kvd);
    g.qr = ld.scratch(qd);
  } else {
    const std::string la = p + "linear_attn.";
    g.qkv = ld.linear(la + "in_proj_qkv.weight", L::CONV, L::D);
    g.z = ld.linear(la + "in_proj_z.weight", L::HV * L::DH, L::D);
    g.a = ld.linear(la + "in_proj_a.weight", L::HV, L::D);
    g.b = ld.linear(la + "in_proj_b.weight", L::HV, L::D);
    g.out = ld.linear(la + "out_proj.weight", L::D, L::HV * L::DH);
    g.conv_w = ld.f32(la + "conv1d.weight", L::CONV * L::K);
    g.gdn.hk = L::HK;
    g.gdn.hv = L::HV;
    g.gdn.a_log = ld.f32(la + "A_log", L::HV);
    g.gdn.dt_bias = ld.f32(la + "dt_bias", L::HV);
    g.gdn.norm_w = ld.f32(la + "norm.weight", L::DH);
    g.conv_state = ld.scratch((size_t)(L::K - 1) * L::CONV);
    g.rec_state = ld.scratch((size_t)L::HV * L::DH * L::DH);
  }
  const std::string pp = p + "ple.";
  g.has_ple = idx.count(pp + "key_proj.weight") > 0;
  if (g.has_ple) {
    using P = DecoderLayer::Ple;
    P& q = g.ple;
    const int ed = P::HEADS * P::HEAD_DIM;
    q.key_proj = ld.linear(pp + "key_proj.weight", L::S * L::D, ed);
    q.value_proj = ld.linear(pp + "value_proj.weight", L::D, ed);
    q.norm_key = ld.f32(pp + "norm_key.weight", L::S * L::D);
    q.norm_query = ld.f32(pp + "norm_query.weight", L::S * L::D);
    q.norm_conv = ld.f32(pp + "norm_conv.weight", L::S * L::D);
    q.conv_w = ld.f32(pp + "conv1d.weight", (int64_t)L::S * L::D * P::KS);
    const std::string ne = pp + "ple_embedding.";
    const auto mult = ld.host<int64_t>(ne + "layer_multipliers", "I64", P::NGRAM);
    const auto hs = ld.host<int64_t>(ne + "ngram_heads_vocab_sizes", "I64", P::HEADS);
    const auto ho = ld.host<int64_t>(ne + "ngram_heads_offsets", "I64", P::HEADS);
    for (int i = 0; i < P::NGRAM; ++i) q.mult[i] = (uint64_t)mult[i];
    for (int i = 0; i < P::HEADS; ++i) q.head_size[i] = hs[i], q.head_offset[i] = ho[i];
    q.scale = ld.host<float>(ne + "ngram_embedding.weight_scale", "F32", 1)[0];
    for (int i = 0;; ++i) {
      auto it = idx.find(ne + "ngram_embedding.shard_" + std::to_string(i) + ".weight");
      if (it == idx.end()) break;
      const TensorInfo& t = it->second;
      if (t.dtype != "F8_E4M3" || t.shape.size() != 2 || t.shape[1] != P::HEAD_DIM ||
          (i > 0 && t.shape[0] != q.rows_per_shard))
        throw std::runtime_error("ngram shard " + std::to_string(i) + ": unexpected layout");
      q.rows_per_shard = t.shape[0];
      q.shards.push_back(&t);
    }
    if (q.shards.empty() || ho[P::HEADS - 1] + hs[P::HEADS - 1] > q.rows_per_shard * (int64_t)q.shards.size())
      throw std::runtime_error("ngram table smaller than its heads");
    q.eos = 248044;  // config eos_token_id; shortcut: hardcoded, read config.json when a second model is supported
    q.emb = ld.scratch(ed);
    cuda_check(cudaMallocHost(&q.emb_host, ed * 4), "ple emb host");  // shortcut: never freed (one per loaded layer)
    q.k = ld.scratch(L::S * L::D);
    q.v = ld.scratch(L::D);
    q.q = ld.scratch(L::S * L::D);
    q.g = ld.scratch(L::S * L::D);
    q.gn = ld.scratch(L::S * L::D);
    q.cv = ld.scratch(L::S * L::D);
    q.state = ld.scratch((size_t)(P::KS - 1) * P::DIL * L::S * L::D);
  }
  const std::string m = p + "mlp.";
  g.router = ld.linear(m + "gate.weight", L::E, L::D, /*quantize=*/false);
  g.sh_gate = ld.linear(m + "shared_expert.gate_proj.weight", L::SHARED_I, L::D);
  g.sh_up = ld.linear(m + "shared_expert.up_proj.weight", L::SHARED_I, L::D);
  g.sh_down = ld.linear(m + "shared_expert.down_proj.weight", L::D, L::SHARED_I);
  g.sh_gate_logit = ld.linear(m + "shared_expert_gate.weight", 1, L::D);
  std::vector<Nvfp4Matrix> ex(L::E * 3);
  for (int e = 0; experts_in_vram && e < L::E; ++e) {
    const std::string pe = m + "experts." + std::to_string(e) + ".";
    ex[e * 3] = ld.nvfp4(pe + "gate_proj", L::I, L::D);
    ex[e * 3 + 1] = ld.nvfp4(pe + "up_proj", L::I, L::D);
    ex[e * 3 + 2] = ld.nvfp4(pe + "down_proj", L::D, L::I);
  }
  if (experts_in_vram) g.experts = static_cast<const Nvfp4Matrix*>(ld.upload(ex.data(), ex.size() * sizeof(Nvfp4Matrix)));

  g.hn = ld.scratch(L::S * L::D);
  g.t_low = ld.scratch(L::LOWRANK);
  g.mix = ld.scratch(L::S * L::D);
  g.inj_raw = ld.scratch(L::S);
  g.inj = ld.scratch(L::S);
  g.x_attn = ld.scratch(L::D);
  g.qkv_raw = ld.scratch(L::CONV);
  g.qkv_c = ld.scratch(L::CONV);
  g.zb = ld.scratch(L::HV * L::DH);
  g.ab = ld.scratch(L::HV);
  g.bb = ld.scratch(L::HV);
  g.o = ld.scratch(L::HV * L::DH);
  g.y_attn = ld.scratch(L::D);
  g.x_mlp = ld.scratch(L::D);
  g.logits = ld.scratch(L::E);
  g.topk_w = ld.scratch(L::TOPK);
  g.topk_idx = static_cast<int*>(arena.alloc(L::TOPK * sizeof(int)));
  g.act = ld.scratch(L::TOPK * L::I);
  g.sh_g = ld.scratch(L::SHARED_I);
  g.sh_u = ld.scratch(L::SHARED_I);
  g.sh_out = ld.scratch(L::D);
  g.gate_logit = ld.scratch(1);
  g.y_mlp = ld.scratch(L::D);
  return g;
}

void reset_state(DecoderLayer& L, cudaStream_t s) {
  L.pos = 0;  // stale KV entries past pos are never read
  if (L.has_ple) {
    using P = DecoderLayer::Ple;
    L.ple.seg_len = 0;
    cuda_check(cudaMemsetAsync(L.ple.state, 0, (size_t)(P::KS - 1) * P::DIL * L.S * L.D * 4, s), "reset ple");
  }
  if (L.is_attn) return;
  cuda_check(cudaMemsetAsync(L.conv_state, 0, (size_t)(L.K - 1) * L.CONV * 4, s), "reset conv");
  cuda_check(cudaMemsetAsync(L.rec_state, 0, (size_t)L.HV * L.DH * L.DH * 4, s), "reset rec");
}

void ple_ids(const DecoderLayer::Ple& p, int64_t token, int64_t ids[DecoderLayer::Ple::HEADS]) {
  using P = DecoderLayer::Ple;
  // Tokens before the current segment (after an EOS, or before the sequence) read as EOS.
  const int64_t hist[P::NGRAM] = {token, p.seg_len >= 1 ? p.prev[0] : p.eos, p.seg_len >= 2 ? p.prev[1] : p.eos};
  const int per = P::HEADS / (P::NGRAM - 1);
  for (int n = 2; n <= P::NGRAM; ++n) {
    uint64_t mixed = (uint64_t)hist[0] * p.mult[0];  // int64 multiply wraps like torch
    for (int j = 1; j < n; ++j) mixed ^= (uint64_t)hist[j] * p.mult[j];
    for (int hd = (n - 2) * per; hd < (n - 1) * per; ++hd) {
      int64_t r = (int64_t)mixed % p.head_size[hd];
      if (r < 0) r += p.head_size[hd];  // torch.remainder is non-negative for a positive divisor
      ids[hd] = r + p.head_offset[hd];
    }
  }
}

void ple_fetch(DecoderLayer& L, int64_t token, cudaStream_t s, float* dst) {
  using P = DecoderLayer::Ple;
  P& p = L.ple;
  int64_t ids[P::HEADS];
  ple_ids(p, token, ids);
  // shortcut: synchronous 128-byte reads from the checkpoint per head (OS-cached after first use); async NVMe later.
  cuda_check(cudaStreamSynchronize(s), "ple emb_host free");  // the previous step's upload may still read it
  uint8_t row[P::HEAD_DIM];
  for (int hd = 0; hd < P::HEADS; ++hd) {
    const TensorInfo& t = *p.shards[ids[hd] / p.rows_per_shard];
    read_tensor_range(t, (uint64_t)(ids[hd] % p.rows_per_shard) * P::HEAD_DIM, P::HEAD_DIM, row);
    for (int j = 0; j < P::HEAD_DIM; ++j) {
      __nv_fp8_e4m3 f;
      f.__x = row[j];
      p.emb_host[hd * P::HEAD_DIM + j] = (float)f * p.scale;
    }
  }
  cuda_check(cudaMemcpyAsync(dst ? dst : p.emb, p.emb_host, P::HEADS * P::HEAD_DIM * 4, cudaMemcpyHostToDevice, s),
             "ple emb");
  p.prev[1] = p.prev[0];
  p.prev[0] = token;
  p.seg_len = token == p.eos ? 0 : p.seg_len + 1;
}

namespace {
void ple_step(DecoderLayer& L, float* h, cudaStream_t s, const float* emb = nullptr) {
  using P = DecoderLayer::Ple;
  P& p = L.ple;
  if (!emb) emb = p.emb;
  linear(p.key_proj, emb, p.k, s);
  rmsnorm_1p(p.k, p.norm_key, p.k, L.S, L.D, 1e-6f, s);
  linear(p.value_proj, emb, p.v, s);
  rmsnorm_1p(h, p.norm_query, p.q, L.S, L.D, 1e-6f, s);
  ple_gate(p.k, p.q, p.v, p.g, L.S, L.D, s);
  rmsnorm_1p(p.g, p.norm_conv, p.gn, L.S, L.D, 1e-6f, s);
  conv_silu_step(p.gn, p.state, p.conv_w, p.cv, L.S * L.D, P::KS, s, P::DIL);
  add2(h, p.g, p.cv, L.S * L.D, s);
}
}  // namespace

void layer_step(DecoderLayer& L, float* h, int64_t token, cudaStream_t s) {
  layer_step_attn_router(L, h, token, s);
  layer_step_moe(L, h, s);
}

void layer_step_attn_router(DecoderLayer& L, float* h, int64_t token, cudaStream_t s) {
  if (L.has_ple) {
    if (token >= 0) ple_fetch(L, token, s);
    ple_step(L, h, s);
  }
  hyper_connection(L.hc_attn, L, h, L.x_attn, s);
  if (L.is_attn) {
    linear(L.q_proj, L.x_attn, L.qg, s);
    linear(L.k_proj, L.x_attn, L.kb, s);
    linear(L.v_proj, L.x_attn, L.vb, s);
    attn_prep(L.attn, L.qg, L.kb, L.vb, L.qr, L.k_cache, L.v_cache, L.pos, s);
    attn_decode(L.attn, L.qr, L.k_cache, L.v_cache, L.qg, L.o, L.pos + 1, s);
    linear(L.o_proj, L.o, L.y_attn, s);
    ++L.pos;
  } else {
    linear(L.qkv, L.x_attn, L.qkv_raw, s);
    linear(L.z, L.x_attn, L.zb, s);
    linear(L.a, L.x_attn, L.ab, s);
    linear(L.b, L.x_attn, L.bb, s);
    conv_silu_step(L.qkv_raw, L.conv_state, L.conv_w, L.qkv_c, L.CONV, L.K, s);
    gdn_step(L.gdn, L.qkv_c, L.ab, L.bb, L.zb, L.rec_state, L.o, s);
    linear(L.out, L.o, L.y_attn, s);
  }
  hc_inject(h, L.inj, L.y_attn, L.S, L.D, s);

  hyper_connection(L.hc_mlp, L, h, L.x_mlp, s);
  linear(L.router, L.x_mlp, L.logits, s);
  router_topk(L.logits, L.E, L.TOPK, L.topk_idx, L.topk_w, s);
}

void layer_step_moe(DecoderLayer& L, float* h, cudaStream_t s) {
  moe_experts(L.experts, L.topk_idx, L.topk_w, L.TOPK, L.x_mlp, L.act, L.y_mlp, L.D, L.I, s);
  linear(L.sh_gate, L.x_mlp, L.sh_g, s);
  linear(L.sh_up, L.x_mlp, L.sh_u, s);
  silu_mul(L.sh_g, L.sh_u, L.SHARED_I, s);
  linear(L.sh_down, L.sh_g, L.sh_out, s);
  linear(L.sh_gate_logit, L.x_mlp, L.gate_logit, s);
  add_gated(L.y_mlp, L.sh_out, L.gate_logit, L.D, s);
  hc_inject(h, L.inj, L.y_mlp, L.S, L.D, s);
}

LayerBatch make_layer_batch() {
  using L = DecoderLayer;
  using P = DecoderLayer::Ple;
  constexpr int N = LayerBatch::N;
  LayerBatch b;
  auto f = [](size_t per) {
    float* p;
    cuda_check(cudaMalloc(&p, per * N * 4), "layer batch");
    return p;
  };
  b.h = f(L::S * L::D);
  b.ple_emb = f(P::HEADS * P::HEAD_DIM);
  b.hn = f(L::S * L::D);
  b.t_low = f(L::LOWRANK);
  b.mix = f(L::S * L::D);
  b.inj_raw = f(L::S);
  b.inj = f(L::S);
  b.x_attn = f(L::D);
  b.qg = f(2 * 16 * 256);
  b.kb = f(2 * 256);
  b.vb = f(2 * 256);
  b.qr = f(16 * 256);
  b.o = f(L::HV * L::DH);
  b.y_attn = f(L::D);
  b.qkv_raw = f(L::CONV);
  b.qkv_c = f(L::CONV);
  b.zb = f(L::HV * L::DH);
  b.ab = f(L::HV);
  b.bb = f(L::HV);
  b.x_mlp = f(L::D);
  b.logits = f(L::E);
  b.topk_w = f(L::TOPK);
  b.act = f(L::TOPK * L::I);
  b.sh_g = f(L::SHARED_I);
  b.sh_u = f(L::SHARED_I);
  b.sh_out = f(L::D);
  b.gate_logit = f(1);
  b.y_mlp = f(L::D);
  b.zeros = f(L::S);
  cuda_check(cudaMemset(b.zeros, 0, N * L::S * 4), "batch zeros");
  cuda_check(cudaMalloc(&b.topk_idx, N * L::TOPK * sizeof(int)), "layer batch");
  cuda_check(cudaMalloc(&b.pos, N * sizeof(int)), "layer batch");
  return b;
}

namespace {
// hyper_connection() for b.n tokens: x[t] from b.h[t], with the low-rank matrices read once.
void hyper_connection_n(const HyperConn& w, LayerBatch& b, float* x, float* inj, cudaStream_t s) {
  using L = DecoderLayer;
  const int n = b.n;
  for (int t = 0; t < n; ++t) rmsnorm_1p(b.h + t * L::S * L::D, w.norm_w, b.hn + t * L::S * L::D, L::S, L::D, 1e-6f, s);
  linear_n(w.down, b.hn, b.t_low, n, s);
  silu_scaled(b.t_low, n * L::LOWRANK, 1.f / L::S, s);
  linear_n(w.up, b.t_low, b.mix, n, s);
  if (w.inject.rows) linear_n(w.inject, b.hn, b.inj_raw, n, s);
  for (int t = 0; t < n; ++t)
    hc_mix(b.mix + t * L::S * L::D, b.hn + t * L::S * L::D, x + t * L::D, w.inject.rows ? b.inj_raw + t * L::S : b.zeros,
           w.inject.rows ? inj + t * L::S : b.zeros + L::S, L::S, L::D, s);
}
}  // namespace

void layer_pre_n(DecoderLayer& L, LayerBatch& b, float* snap_rec, float* snap_conv, float* snap_ple, cudaStream_t s) {
  using P = DecoderLayer::Ple;
  const int n = b.n, SD = L.S * L.D;
  if (L.has_ple)
    for (int t = 0; t < n; ++t) {
      ple_step(L, b.h + t * SD, s, b.ple_emb + t * P::HEADS * P::HEAD_DIM);
      if (t == 0 && snap_ple)
        cuda_check(cudaMemcpyAsync(snap_ple, L.ple.state, (size_t)(P::KS - 1) * P::DIL * SD * 4, cudaMemcpyDeviceToDevice,
                                   s), "snap ple");
    }
  hyper_connection_n(L.hc_attn, b, b.x_attn, b.inj, s);
  if (L.is_attn) {
    const int qd = L.attn.hq * L.attn.dh, kvd = L.attn.hkv * L.attn.dh;
    linear_n(L.q_proj, b.x_attn, b.qg, n, s);
    linear_n(L.k_proj, b.x_attn, b.kb, n, s);
    linear_n(L.v_proj, b.x_attn, b.vb, n, s);
    for (int t = 0; t < n; ++t) {  // in order: token t attends to the keys of tokens before it
      AttnParams ap = L.attn;
      ap.pos_dev = b.pos + t;
      attn_prep(ap, b.qg + t * 2 * qd, b.kb + t * kvd, b.vb + t * kvd, b.qr + t * qd, L.k_cache, L.v_cache, 0, s);
      attn_decode(ap, b.qr + t * qd, L.k_cache, L.v_cache, b.qg + t * 2 * qd, b.o + t * qd, 1, s);  // n_ctx from pos_dev
    }
    linear_n(L.o_proj, b.o, b.y_attn, n, s);
  } else {
    linear_n(L.qkv, b.x_attn, b.qkv_raw, n, s);
    linear_n(L.z, b.x_attn, b.zb, n, s);
    linear_n(L.a, b.x_attn, b.ab, n, s);
    linear_n(L.b, b.x_attn, b.bb, n, s);
    for (int t = 0; t < n; ++t) {
      conv_silu_step(b.qkv_raw + t * L.CONV, L.conv_state, L.conv_w, b.qkv_c + t * L.CONV, L.CONV, L.K, s);
      gdn_step(L.gdn, b.qkv_c + t * L.CONV, b.ab + t * L.HV, b.bb + t * L.HV, b.zb + t * L.HV * L.DH, L.rec_state,
               b.o + t * L.HV * L.DH, s);
      if (t == 0 && snap_rec) {
        cuda_check(cudaMemcpyAsync(snap_rec, L.rec_state, (size_t)L.HV * L.DH * L.DH * 4, cudaMemcpyDeviceToDevice, s),
                   "snap rec");
        cuda_check(cudaMemcpyAsync(snap_conv, L.conv_state, (size_t)(L.K - 1) * L.CONV * 4, cudaMemcpyDeviceToDevice, s),
                   "snap conv");
      }
    }
    linear_n(L.out, b.o, b.y_attn, n, s);
  }
  for (int t = 0; t < n; ++t) hc_inject(b.h + t * SD, b.inj + t * L.S, b.y_attn + t * L.D, L.S, L.D, s);
  hyper_connection_n(L.hc_mlp, b, b.x_mlp, b.inj, s);
  linear_n(L.router, b.x_mlp, b.logits, n, s);
  for (int t = 0; t < n; ++t) router_topk(b.logits + t * L.E, L.E, L.TOPK, b.topk_idx + t * L.TOPK, b.topk_w + t * L.TOPK, s);
}

void layer_moe_n(DecoderLayer& L, LayerBatch& b, cudaStream_t s) {
  const int n = b.n;
  for (int t = 0; t < n; ++t)
    moe_experts(L.experts, b.topk_idx + t * L.TOPK, b.topk_w + t * L.TOPK, L.TOPK, b.x_mlp + t * L.D,
                b.act + t * L.TOPK * L.I, b.y_mlp + t * L.D, L.D, L.I, s);
  linear_n(L.sh_gate, b.x_mlp, b.sh_g, n, s);
  linear_n(L.sh_up, b.x_mlp, b.sh_u, n, s);
  silu_mul(b.sh_g, b.sh_u, n * L.SHARED_I, s);
  linear_n(L.sh_down, b.sh_g, b.sh_out, n, s);
  linear_n(L.sh_gate_logit, b.x_mlp, b.gate_logit, n, s);
  for (int t = 0; t < n; ++t) {
    add_gated(b.y_mlp + t * L.D, b.sh_out + t * L.D, b.gate_logit + t, L.D, s);
    hc_inject(b.h + t * L.S * L.D, b.inj + t * L.S, b.y_mlp + t * L.D, L.S, L.D, s);
  }
}

}  // namespace qbe

namespace qbe {

ModelHead load_head(const TensorIndex& idx, DenseFormat fmt, DeviceArena& arena) {
  using L = DecoderLayer;
  Loader ld{idx, arena, fmt, {}};
  ModelHead m;
  m.mixer = ld.hc("model.language_model.hyper_connection_mixer", /*inject=*/false);
  const TensorInfo& w = ld.info("lm_head.weight", "BF16");
  m.lm_head = ld.linear("lm_head.weight", w.shape.at(0), L::D);
  m.hn = ld.scratch(L::S * L::D);
  m.t_low = ld.scratch(L::LOWRANK);
  m.mix = ld.scratch(L::S * L::D);
  m.x = ld.scratch(L::D);
  m.zeros = ld.scratch(2 * L::S);
  cuda_check(cudaMemset(m.zeros, 0, 2 * L::S * 4), "zeros");
  return m;
}

MtpHead load_mtp(const TensorIndex& idx, DenseFormat fmt, DeviceArena& arena, int max_ctx, const ModelHead& main) {
  using L = DecoderLayer;
  Loader ld{idx, arena, fmt, {}};
  MtpHead m;
  m.norm_e = ld.f32("mtp.pre_fc_norm_embedding.weight", L::D);
  m.norm_h = ld.f32("mtp.pre_fc_norm_hidden.weight", L::S * L::D);
  m.fc_e = ld.linear("mtp.fc_embedding.weight", L::D, L::D);
  m.fc_h = ld.linear("mtp.fc_hidden.weight", L::D, L::D);
  m.layer = load_layer_at(idx, "mtp.layers.0.", fmt, arena, max_ctx, /*experts_in_vram=*/false);
  if (!m.layer.is_attn || m.layer.has_ple) throw std::runtime_error("mtp.layers.0: expected a full-attention layer");
  m.head = main;  // shares lm_head and scratch; only the final mixer differs
  m.head.mixer = ld.hc("mtp.hyper_connection_mixer", /*inject=*/false);
  m.emb = ld.scratch(L::D);
  m.e_proj = ld.scratch(L::D);
  m.hn = ld.scratch(L::S * L::D);
  m.h = ld.scratch(L::S * L::D);
  m.zeros = ld.scratch(L::D);
  cuda_check(cudaMemset(m.zeros, 0, L::D * 4), "mtp zeros");
  return m;
}

void mtp_input(MtpHead& m, const float* h_last, cudaStream_t s) {
  using L = DecoderLayer;
  rmsnorm_1p(m.emb, m.norm_e, m.emb, 1, L::D, 1e-6f, s);
  linear(m.fc_e, m.emb, m.e_proj, s);
  rmsnorm_1p(h_last, m.norm_h, m.hn, L::S, L::D, 1e-6f, s);
  for (int st = 0; st < L::S; ++st) {  // fc_hidden per stream, plus the token's projection on every stream
    linear(m.fc_h, m.hn + st * L::D, m.h + st * L::D, s);
    add2(m.h + st * L::D, m.e_proj, m.zeros, L::D, s);
  }
}

void head_logits_n(ModelHead& m, LayerBatch& b, float* logits, cudaStream_t s) {
  using L = DecoderLayer;
  hyper_connection_n(m.mixer, b, b.x_attn, nullptr, s);
  linear_n(m.lm_head, b.x_attn, logits, b.n, s);
}

void head_logits(ModelHead& m, const float* h, float* logits, cudaStream_t s) {
  using L = DecoderLayer;
  rmsnorm_1p(h, m.mixer.norm_w, m.hn, L::S, L::D, 1e-6f, s);
  linear(m.mixer.down, m.hn, m.t_low, s);
  silu_scaled(m.t_low, L::LOWRANK, 1.f / L::S, s);
  linear(m.mixer.up, m.t_low, m.mix, s);
  hc_mix(m.mix, m.hn, m.x, m.zeros, m.zeros + L::S, L::S, L::D, s);  // inject outputs unused
  linear(m.lm_head, m.x, logits, s);
}

}  // namespace qbe
