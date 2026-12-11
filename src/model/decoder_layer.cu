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
  using L = DecoderLayer;
  Loader ld{idx, arena, fmt, {}};
  const std::string p = "model.language_model.layers." + std::to_string(layer) + ".";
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

void ple_fetch(DecoderLayer& L, int64_t token, cudaStream_t s) {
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
  cuda_check(cudaMemcpyAsync(p.emb, p.emb_host, P::HEADS * P::HEAD_DIM * 4, cudaMemcpyHostToDevice, s), "ple emb");
  p.prev[1] = p.prev[0];
  p.prev[0] = token;
  p.seg_len = token == p.eos ? 0 : p.seg_len + 1;
}

namespace {
void ple_step(DecoderLayer& L, float* h, cudaStream_t s) {
  using P = DecoderLayer::Ple;
  P& p = L.ple;
  linear(p.key_proj, p.emb, p.k, s);
  rmsnorm_1p(p.k, p.norm_key, p.k, L.S, L.D, 1e-6f, s);
  linear(p.value_proj, p.emb, p.v, s);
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
