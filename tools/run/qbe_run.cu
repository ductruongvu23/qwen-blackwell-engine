// Decode server: dense weights resident in VRAM, routed experts through ExpertCache. Line protocol on stdin/stdout
// (tools/run/chat.py is the front end):
//   R                                   reset the sequence
//   G <max_new> <temp> <top_p> <seed> <n> <id>*n   feed n tokens, then sample up to max_new (stop ids end it)
// Replies: "T <id>" per sampled token, then "E <n_fed> <feed_ms> <n_new> <gen_ms> <hit%>".
// Usage: qbe_run <model_dir> [--dense i8|q6|bf16] [--ctx N] [--reserve-mib N] [--stop id,id] [--bench N] [--check ref_dir] [--ram-cache-mib N] [--profile path|none] [--skip-w W(0.1, 0 = exact)] [--mtp 0|1]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "model/decoder_layer.h"
#include "model/expert_cache.h"
#include "model/mtp_experts.h"

using namespace qbe;
using Clock = std::chrono::steady_clock;

static double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

int main(int argc, char** argv) try {
  if (argc < 2) { fprintf(stderr, "usage: qbe_run <model_dir> [--dense i8|q6|bf16] [--ctx N] [--reserve-mib N] [--stop ids]\n"); return 2; }
  DenseFormat fmt = DenseFormat::I8;
  int max_ctx = 2048;  // dense attention equals the QSA indexer only up to 2048 tokens (see attn_decode)
  size_t reserve = 400ull << 20;
  size_t host_bytes = ExpertCache::default_host_bytes();
  std::string model_base = std::string(argv[1]);
  while (!model_base.empty() && (model_base.back() == '/' || model_base.back() == '\\')) model_base.pop_back();
  std::string profile = model_base + ".qbe_profile";  // expert usage counts, next to (not inside) the model folder
  int use_mtp = 0;  // 1: run the checkpoint's MTP layer as a draft model (see MtpHead)
  std::vector<int> stop = {248046, 248044};  // generation_config.json eos_token_id
  std::string check_dir;  // tools/reference/model_ref.py output: compare logits token by token and exit
  int bench = 0;  // > 0: greedy-generate this many tokens from a fixed prompt and exit (profiling, no stdin)
  // Experts that would need an SSD read and whose routing weight is below this are dropped for the token (weight 0)
  // instead of waited for; 0 is exact. 0.1 measured: ~35% faster chat, KLD vs reference 0.028 -> 0.040, same top-1.
  float skip_w = 0.1f;
  for (int i = 2; i + 1 < argc; i += 2) {
    const std::string k = argv[i], v = argv[i + 1];
    if (k == "--dense") fmt = v == "bf16" ? DenseFormat::BF16 : v == "q6" ? DenseFormat::Q6 : DenseFormat::I8;
    else if (k == "--ctx") max_ctx = std::min(std::stoi(v), 2048);
    else if (k == "--bench") bench = std::stoi(v);
    else if (k == "--check") check_dir = v;
    else if (k == "--skip-w") skip_w = std::stof(v);
    else if (k == "--mtp") use_mtp = std::stoi(v) != 0;
    else if (k == "--profile") profile = v == "none" ? "" : v;
    else if (k == "--ram-cache-mib") host_bytes = std::stoull(v) << 20;
    else if (k == "--reserve-mib") reserve = std::stoull(v) << 20;
    else if (k == "--stop") { stop.clear(); std::stringstream ss(v); for (std::string t; std::getline(ss, t, ',');) stop.push_back(std::stoi(t)); }
    else { fprintf(stderr, "unknown option %s\n", k.c_str()); return 2; }
  }
  using L = DecoderLayer;
  const auto t_load = Clock::now();
  TensorIndex idx = load_safetensors_dir(argv[1]);
  int n_layers = 0;
  while (idx.count("model.language_model.layers." + std::to_string(n_layers) + ".mlp.gate.weight")) ++n_layers;
  const int MTP = n_layers;  // the MTP layer's id in the expert cache (its experts are added to idx as that layer's)
  if (use_mtp) add_mtp_experts(idx, model_base + ".qbe_mtp", MTP);
  const TensorInfo& et = idx.at("model.language_model.embed_tokens.weight");
  if (et.dtype != "BF16" || et.shape.size() != 2 || et.shape[1] != L::D) throw std::runtime_error("embed_tokens layout");
  const int64_t vocab = et.shape[0];

  // shortcut: fixed arena sizes for this model, a bit above what load reports; size from the index for other models.
  DeviceArena arena(((fmt == DenseFormat::Q6 ? 2400ull : fmt == DenseFormat::I8 ? 2420ull : 4600ull) +
                     (use_mtp ? (fmt == DenseFormat::BF16 ? 160ull : 96ull) : 0)) << 20);
  std::vector<DecoderLayer> layers;
  for (int li = 0; li < n_layers; ++li) layers.push_back(load_layer(idx, li, fmt, arena, max_ctx, /*experts_in_vram=*/false));
  ModelHead head = load_head(idx, fmt, arena);
  MtpHead mtp;
  if (use_mtp) mtp = load_mtp(idx, fmt, arena, max_ctx, head);
  const int NL = n_layers + use_mtp;  // expert-cache layers
  float *h, *logits, *pred_logits, *pred_w;
  int *pred_idx, *pred_host;
  // Prefetch guesses: layers li+1..li+AHEAD's routers on layer li's MLP input, PK candidates each. Off by default: since
  // SSD reads are split into parallel parts, demand reads beat ~57%-right guesses competing for the SSD (2026-12-11).
  const int AHEAD = std::getenv("QBE_AHEAD") ? std::atoi(std::getenv("QBE_AHEAD")) : 0;
  const int PK = std::getenv("QBE_PK") ? std::atoi(std::getenv("QBE_PK")) : 8;
  if (AHEAD < 0 || PK < 1 || PK > L::E) throw std::runtime_error("QBE_AHEAD >= 0 and 1 <= QBE_PK <= 256");
  const int A1 = std::max(AHEAD, 1);  // buffers stay allocated with prefetching off
  cuda_check(cudaMalloc(&pred_logits, A1 * L::E * 4), "pred logits");
  cuda_check(cudaMalloc(&pred_w, A1 * PK * 4), "pred w");
  cuda_check(cudaMalloc(&pred_idx, A1 * PK * 4), "pred idx");
  cuda_check(cudaMallocHost(&pred_host, A1 * PK * 4), "pred host");
  int* topk_idx_host;
  int* slots_host;
  float* topk_w_host;
  cuda_check(cudaMallocHost(&topk_w_host, L::TOPK * sizeof(float) * NL), "topk w host");
  if (skip_w < 0 || skip_w >= 1.f / L::TOPK) throw std::runtime_error("--skip-w must be in [0, 1/8)");
  uint64_t skipped = 0;
  cuda_check(cudaMalloc(&h, L::S * L::D * 4), "h");
  cuda_check(cudaMalloc(&logits, vocab * 4), "logits");
  cuda_check(cudaMallocHost(&topk_idx_host, L::TOPK * sizeof(int) * NL), "topk host");
  cuda_check(cudaMallocHost(&slots_host, L::TOPK * sizeof(int) * NL), "slots host");
  // Speculative decoding: recurrent state after the first of two verified tokens, to roll back a rejected draft.
  using P = DecoderLayer::Ple;
  const size_t REC = (size_t)L::HV * L::DH * L::DH, CONVS = (size_t)(L::K - 1) * L::CONV,
               PLES = (size_t)(P::KS - 1) * P::DIL * L::S * L::D;
  std::vector<float*> bk_rec(n_layers, nullptr), bk_conv(n_layers, nullptr), bk_ple(n_layers, nullptr);
  std::vector<P> bk_ple_host(n_layers);
  for (int li = 0; use_mtp && li < n_layers; ++li) {
    if (!layers[li].is_attn) {
      cuda_check(cudaMalloc(&bk_rec[li], REC * 4), "backup rec");
      cuda_check(cudaMalloc(&bk_conv[li], CONVS * 4), "backup conv");
    }
    if (layers[li].has_ple) cuda_check(cudaMalloc(&bk_ple[li], PLES * 4), "backup ple");
  }
  cuda_check(cudaDeviceSynchronize(), "load");
  size_t free_b, total_b;
  cuda_check(cudaMemGetInfo(&free_b, &total_b), "meminfo");
  if (free_b < reserve + (256ull << 20)) throw std::runtime_error("not enough VRAM left for experts");
  ExpertCache cache(idx, NL, L::E, free_b - reserve, host_bytes, L::E);  // L::E: prefill asks per layer
  for (auto& l : layers) l.experts = cache.table();
  mtp.layer.experts = cache.table();
  const auto t_pre = Clock::now();
  const bool preloaded = !profile.empty() && cache.load_profile(profile, 0);
  const double preload_s = ms_since(t_pre) / 1000;
  fprintf(stderr, "READY layers=%d dense=%s arena=%.0f MiB experts: %d in VRAM + %d in RAM (%.1f%% of %d) load=%.1f s\n",
          n_layers, fmt == DenseFormat::Q6 ? "q6" : fmt == DenseFormat::I8 ? "i8" : "bf16", arena.used() / 1048576.0,
          cache.slots(), cache.host_slots(), 100.0 * (cache.slots() + cache.host_slots()) / (n_layers * L::E),
          n_layers * L::E, ms_since(t_load) / 1000);
  if (preloaded) fprintf(stderr, "preloaded experts from %s in %.1f s\n", profile.c_str(), preload_s);
  fflush(stderr);

  cudaStream_t s;
  cuda_check(cudaStreamCreate(&s), "stream");
  float *lg, *h0;  // pinned
  int* pos_host;
  cuda_check(cudaMallocHost(&lg, vocab * 4), "logits host");
  cuda_check(cudaMallocHost(&h0, L::S * L::D * 4), "h0 host");
  cuda_check(cudaMallocHost(&pos_host, 4), "pos host");
  int* pos_dev;
  cuda_check(cudaMalloc(&pos_dev, 4), "pos dev");
  for (auto& l : layers) l.attn.pos_dev = pos_dev;
  mtp.layer.attn.pos_dev = pos_dev;
  std::vector<uint16_t> erow(L::D);
  int pos = 0;
  std::vector<int> last_pred(L::TOPK, -1);
  uint64_t pred_hit = 0, pred_total = 0;  // predicted next-layer experts that the router then picked
  double t_sync = 0, t_ensure = 0, t_pref = 0;  // host time blocked on the GPU, in ensure(), in prefetch()
  double t_in = 0, t_head = 0, t_samp = 0;       // embedding + PLE rows, last layer + head, sampling
  double t_mtp = 0, t_mtp_head = 0, t_verify_tail = 0;  // MTP drafts (all), of which their lm_head; verify's head
  auto reset = [&] {
    for (auto& l : layers) reset_state(l, s);
    if (use_mtp) reset_state(mtp.layer, s);
    pos = 0;
  };
  reset();

  // Each layer runs as two CUDA graphs (one launch each instead of ~15 kernel launches): up to the router (plus the
  // next layer's predicted router and both top-k copies to the host), then the experts onwards. Host work between them
  // is the expert cache; PLE rows are fetched before the first graph. QBE_NO_GRAPHS=1 launches kernels directly.
  const bool use_graphs = !std::getenv("QBE_NO_GRAPHS");
  auto pre = [&](int li, int tok) {
    DecoderLayer& l = layers[li];
    layer_step_attn_router(l, h, tok, s);
    cuda_check(cudaMemcpyAsync(topk_idx_host + li * L::TOPK, l.topk_idx, L::TOPK * sizeof(int), cudaMemcpyDeviceToHost, s),
               "topk");
    cuda_check(cudaMemcpyAsync(topk_w_host + li * L::TOPK, l.topk_w, L::TOPK * sizeof(float), cudaMemcpyDeviceToHost, s),
               "topk w");
    for (int a = 0; a < AHEAD && li + 1 + a < n_layers; ++a) {  // later routers on this MLP input: prefetch guesses
      linear(layers[li + 1 + a].router, l.x_mlp, pred_logits + a * L::E, s);
      router_topk(pred_logits + a * L::E, L::E, PK, pred_idx + a * PK, pred_w + a * PK, s);
    }
    if (AHEAD > 0 && li + 1 < n_layers)
      cuda_check(cudaMemcpyAsync(pred_host, pred_idx, AHEAD * PK * sizeof(int), cudaMemcpyDeviceToHost, s), "pred");
  };
  auto post = [&](int li) { layer_step_moe(layers[li], h, s); };
  auto head_fn = [&] {
    head_logits(head, h, logits, s);
    cuda_check(cudaMemcpyAsync(lg, logits, vocab * 4, cudaMemcpyDeviceToHost, s), "logits");
  };
  std::vector<cudaGraphExec_t> g_pre(n_layers), g_post(n_layers);
  cudaGraphExec_t g_head = nullptr;
  auto capture = [&](auto&& fn) {
    cudaGraph_t g;
    cudaGraphExec_t e;
    cuda_check(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "capture begin");
    fn();
    cuda_check(cudaStreamEndCapture(s, &g), "capture end");
    cuda_check(cudaGraphInstantiate(&e, g, 0), "graph instantiate");
    cudaGraphDestroy(g);
    return e;
  };
  if (use_graphs) {
    for (int li = 0; li < n_layers; ++li) {
      g_pre[li] = capture([&] { pre(li, -1); });  // -1: PLE rows come from ple_fetch
      g_post[li] = capture([&] { post(li); });
    }
    g_head = capture(head_fn);
  }
  auto run_pre = [&](int li, int tok) {
    if (use_graphs) cuda_check(cudaGraphLaunch(g_pre[li], s), "graph pre");
    else pre(li, layers[li].has_ple ? -1 : tok);
  };
  auto run_post = [&](int li) {
    if (use_graphs) cuda_check(cudaGraphLaunch(g_post[li], s), "graph post");
    else post(li);
  };
  auto run_head = [&] {
    if (use_graphs) cuda_check(cudaGraphLaunch(g_head, s), "graph head");
    else head_fn();
  };
  auto embed = [&](int tok, float* dst) {  // [S][D], the token's embedding repeated over the streams
    read_tensor_range(et, (uint64_t)tok * L::D * 2, L::D * 2, erow.data());
    for (int d = 0; d < L::D; ++d) {
      const uint32_t u = (uint32_t)erow[d] << 16;
      float f;
      std::memcpy(&f, &u, 4);
      for (int st = 0; st < L::S; ++st) dst[st * L::D + d] = f;
    }
  };

  // After a layer's first half (its top-k on the host): make its experts resident and hand their slots to the second
  // half. Experts that would need an SSD read and weigh less than skip_w are dropped (weight 0).
  // QBE_TRACE=file: append every decode step's routing (int32 pos, int32 layer, int32 ids[8], float weights[8]) for
  // offline cache studies (tools/analysis/expert_trace.py).
  static FILE* trace = std::getenv("QBE_TRACE") ? std::fopen(std::getenv("QBE_TRACE"), "ab") : nullptr;
  auto route = [&](int li, DecoderLayer& l) {
    const auto tw = Clock::now();
    int* ids = topk_idx_host + li * L::TOPK;
    int* sl = slots_host + li * L::TOPK;
    float* w = topk_w_host + li * L::TOPK;
    if (trace) {
      const int32_t hdr[2] = {pos, li};
      std::fwrite(hdr, 4, 2, trace), std::fwrite(ids, 4, L::TOPK, trace), std::fwrite(w, 4, L::TOPK, trace);
    }
    int keep[L::TOPK], nk = 0, ks[L::TOPK];
    for (int j = 0; j < L::TOPK; ++j)
      if (!(skip_w > 0 && w[j] < skip_w && cache.on_ssd(li, ids[j]))) keep[nk++] = j;
    if (nk == L::TOPK) {
      cache.ensure(li, ids, L::TOPK, sl, s);
    } else {  // nk >= 1: the weights sum to 1, so skip_w < 1/8 always keeps one
      int kid[L::TOPK];
      float wk[L::TOPK];
      for (int m = 0; m < nk; ++m) kid[m] = ids[keep[m]], wk[m] = w[keep[m]];
      cache.ensure(li, kid, nk, ks, s);
      for (int j = 0; j < L::TOPK; ++j) sl[j] = ks[0], w[j] = 0.f;  // dropped: any resident slot, weight 0
      for (int m = 0; m < nk; ++m) sl[keep[m]] = ks[m], w[keep[m]] = wk[m];
      cuda_check(cudaMemcpyAsync(l.topk_w, w, L::TOPK * sizeof(float), cudaMemcpyHostToDevice, s), "topk w");
      skipped += L::TOPK - nk;
    }
    t_ensure += ms_since(tw);
    cuda_check(cudaMemcpyAsync(l.topk_idx, sl, L::TOPK * sizeof(int), cudaMemcpyHostToDevice, s), "slots");
  };

  // MTP draft at position p: h holds the main model's last-layer streams for p, next_tok is token p+1. Fills the MTP
  // layer's KV cache for p and, with want, returns its guess for token p+2.
  float* mtp_e = nullptr;  // pinned [2][S*D] (embed() writes all streams; the MTP input uses one)
  int* mtp_pos = nullptr;  // pinned [2]
  int mtp_calls = 0;       // alternates the staging slot: a KV-only call does not wait for its copies
  float* lgm = nullptr;
  float* mtp_logits = nullptr;
  cudaGraphExec_t g_mpre = nullptr, g_mpost = nullptr, g_mhead = nullptr;
  uint64_t drafts = 0, accepted = 0;
  if (use_mtp) {
    cuda_check(cudaMallocHost(&mtp_e, 2 * L::S * L::D * 4), "mtp emb host");
    cuda_check(cudaMallocHost(&mtp_pos, 2 * sizeof(int)), "mtp pos");
    cuda_check(cudaMallocHost(&lgm, vocab * 4), "mtp logits host");
    cuda_check(cudaMalloc(&mtp_logits, vocab * 4), "mtp logits");
  }
  auto mtp_pre = [&] {
    mtp_input(mtp, h, s);
    layer_step_attn_router(mtp.layer, mtp.h, -1, s);
    cuda_check(cudaMemcpyAsync(topk_idx_host + MTP * L::TOPK, mtp.layer.topk_idx, L::TOPK * sizeof(int),
                               cudaMemcpyDeviceToHost, s), "mtp topk");
    cuda_check(cudaMemcpyAsync(topk_w_host + MTP * L::TOPK, mtp.layer.topk_w, L::TOPK * sizeof(float),
                               cudaMemcpyDeviceToHost, s), "mtp topk w");
  };
  auto mtp_post = [&] { layer_step_moe(mtp.layer, mtp.h, s); };
  auto mtp_head = [&] {
    head_logits(mtp.head, mtp.h, mtp_logits, s);
    cuda_check(cudaMemcpyAsync(lgm, mtp_logits, vocab * 4, cudaMemcpyDeviceToHost, s), "mtp logits");
  };
  if (use_mtp && use_graphs) g_mpre = capture(mtp_pre), g_mpost = capture(mtp_post), g_mhead = capture(mtp_head);
  // Without want only the KV entry for p is needed. It depends on the layer's input alone (one layer), so only the
  // first half runs: no host sync, no experts. Two of those must not be queued back to back without a sync between
  // (staging slots alternate; every other path syncs).
  auto mtp_draft = [&](int p, int next_tok, bool want) {
    const auto tm = Clock::now();
    float* e = mtp_e + (mtp_calls & 1) * L::S * L::D;
    int* ps = mtp_pos + (mtp_calls++ & 1);
    embed(next_tok, e);
    *ps = p;
    cuda_check(cudaMemcpyAsync(mtp.emb, e, L::D * 4, cudaMemcpyHostToDevice, s), "mtp emb");
    cuda_check(cudaMemcpyAsync(pos_dev, ps, 4, cudaMemcpyHostToDevice, s), "mtp pos");
    if (use_graphs) cuda_check(cudaGraphLaunch(g_mpre, s), "graph mtp pre");
    else mtp_pre();
    if (!want) return t_mtp += ms_since(tm), -1;
    cuda_check(cudaStreamSynchronize(s), "mtp router");
    route(MTP, mtp.layer);
    if (use_graphs) cuda_check(cudaGraphLaunch(g_mpost, s), "graph mtp post");
    else mtp_post();
    const auto th = Clock::now();
    if (use_graphs) cuda_check(cudaGraphLaunch(g_mhead, s), "graph mtp head");
    else mtp_head();
    cuda_check(cudaStreamSynchronize(s), "mtp head");
    const int d = (int)(std::max_element(lgm, lgm + vocab) - lgm);
    t_mtp_head += ms_since(th);
    t_mtp += ms_since(tm);
    return d;
  };

  // One token through the model; logits land in lg.
  auto step = [&](int tok) {
    if (pos >= max_ctx) throw std::runtime_error("context full (" + std::to_string(max_ctx) + " tokens)");
    auto ti = Clock::now();
    embed(tok, h0);
    *pos_host = pos;
    cuda_check(cudaMemcpyAsync(h, h0, L::S * L::D * 4, cudaMemcpyHostToDevice, s), "h0");
    cuda_check(cudaMemcpyAsync(pos_dev, pos_host, 4, cudaMemcpyHostToDevice, s), "pos");
    for (auto& l : layers)
      if (l.has_ple) ple_fetch(l, tok, s);
    t_in += ms_since(ti);
    for (int li = 0; li < n_layers; ++li) {
      DecoderLayer& l = layers[li];
      int* ids = topk_idx_host + li * L::TOPK;
      int* sl = slots_host + li * L::TOPK;
      run_pre(li, tok);
      auto tw = Clock::now();
      cuda_check(cudaStreamSynchronize(s), "router");
      t_sync += ms_since(tw);
      if (li > 0) {
        for (int j = 0; j < L::TOPK; ++j) pred_hit += std::find(last_pred.begin(), last_pred.end(), ids[j]) != last_pred.end();
        pred_total += L::TOPK;
      }
      route(li, l);
      run_post(li);
      if (AHEAD > 0 && li + 1 < n_layers) {  // while the GPU runs the experts
        std::vector<std::pair<int, int>> want;  // nearest layer first
        for (int a = 0; a < AHEAD && li + 1 + a < n_layers; ++a)
          for (int j = 0; j < PK; ++j) want.push_back({li + 1 + a, pred_host[a * PK + j]});
        tw = Clock::now();
        cache.prefetch(want);
        t_pref += ms_since(tw);
        last_pred.assign(pred_host, pred_host + std::min(PK, (int)L::TOPK));  // accuracy of the next-layer guess
      }
    }
    ti = Clock::now();
    run_head();
    ++pos;
    cuda_check(cudaStreamSynchronize(s), "step");
    t_head += ms_since(ti);
  };

  // Many tokens at once (the prompt), layer by layer: attention / DeltaNet stay token by token, but each layer's experts
  // are made resident once for the union of what all the tokens route to, so a prompt costs far fewer expert loads than
  // the same tokens one at a time. Logits of the last token land in lg.
  const int PB = 256;  // tokens per batch: bounds the buffers below; longer prompts go in several batches
  float *H, *H0;       // device [PB][S*D] residual streams; pinned staging for their embeddings
  int *tk_dev, *tk_host, *pos_vals;
  float *tw_dev, *X, *INJ;  // per token: routing weights, MLP input, inject coefficients (layer_step_moe reads them)
  cuda_check(cudaMalloc(&X, (size_t)PB * L::D * 4), "prefill x_mlp");
  cuda_check(cudaMalloc(&INJ, (size_t)PB * L::S * 4), "prefill inj");
  cuda_check(cudaMalloc(&H, (size_t)PB * L::S * L::D * 4), "prefill H");
  cuda_check(cudaMallocHost(&H0, (size_t)PB * L::S * L::D * 4), "prefill H0");
  cuda_check(cudaMalloc(&tk_dev, PB * L::TOPK * 4), "prefill topk");
  cuda_check(cudaMalloc(&tw_dev, PB * L::TOPK * 4), "prefill topk w");
  cuda_check(cudaMallocHost(&tk_host, PB * L::TOPK * 4), "prefill topk host");
  cuda_check(cudaMallocHost(&pos_vals, PB * 4), "prefill pos");
  const size_t HB = (size_t)L::S * L::D * 4;
  auto prefill = [&](const int* toks, int n) {
    for (int b0 = 0; b0 < n; b0 += PB) {
      const int T = std::min(PB, n - b0);
      if (pos + T > max_ctx) throw std::runtime_error("context full (" + std::to_string(max_ctx) + " tokens)");
      for (int t = 0; t < T; ++t) embed(toks[b0 + t], H0 + (size_t)t * L::S * L::D), pos_vals[t] = pos + t;
      cuda_check(cudaMemcpyAsync(H, H0, T * HB, cudaMemcpyHostToDevice, s), "prefill H0");
      for (int li = 0; li < n_layers; ++li) {
        DecoderLayer& l = layers[li];
        for (int t = 0; t < T; ++t) {
          cuda_check(cudaMemcpyAsync(h, H + (size_t)t * L::S * L::D, HB, cudaMemcpyDeviceToDevice, s), "h in");
          if (l.is_attn) cuda_check(cudaMemcpyAsync(pos_dev, pos_vals + t, 4, cudaMemcpyHostToDevice, s), "pos");
          if (l.has_ple) ple_fetch(l, toks[b0 + t], s);
          run_pre(li, toks[b0 + t]);
          cuda_check(cudaMemcpyAsync(H + (size_t)t * L::S * L::D, h, HB, cudaMemcpyDeviceToDevice, s), "h out");
          cuda_check(cudaMemcpyAsync(tk_dev + t * L::TOPK, l.topk_idx, L::TOPK * 4, cudaMemcpyDeviceToDevice, s), "tk");
          cuda_check(cudaMemcpyAsync(tw_dev + t * L::TOPK, l.topk_w, L::TOPK * 4, cudaMemcpyDeviceToDevice, s), "tw");
          cuda_check(cudaMemcpyAsync(X + (size_t)t * L::D, l.x_mlp, L::D * 4, cudaMemcpyDeviceToDevice, s), "x");
          cuda_check(cudaMemcpyAsync(INJ + t * L::S, l.inj, L::S * 4, cudaMemcpyDeviceToDevice, s), "inj");
        }
        cuda_check(cudaMemcpyAsync(tk_host, tk_dev, T * L::TOPK * 4, cudaMemcpyDeviceToHost, s), "tk host");
        cuda_check(cudaStreamSynchronize(s), "prefill router");
        std::vector<int> uni(tk_host, tk_host + T * L::TOPK), slot_of(L::E, -1);
        std::sort(uni.begin(), uni.end());
        uni.erase(std::unique(uni.begin(), uni.end()), uni.end());
        std::vector<int> us(uni.size());
        cache.ensure(li, uni.data(), (int)uni.size(), us.data(), s);
        for (size_t i = 0; i < uni.size(); ++i) slot_of[uni[i]] = us[i];
        for (int i = 0; i < T * L::TOPK; ++i) tk_host[i] = slot_of[tk_host[i]];
        cuda_check(cudaMemcpyAsync(tk_dev, tk_host, T * L::TOPK * 4, cudaMemcpyHostToDevice, s), "slots");
        for (int t = 0; t < T; ++t) {
          cuda_check(cudaMemcpyAsync(h, H + (size_t)t * L::S * L::D, HB, cudaMemcpyDeviceToDevice, s), "h in");
          cuda_check(cudaMemcpyAsync(l.topk_idx, tk_dev + t * L::TOPK, L::TOPK * 4, cudaMemcpyDeviceToDevice, s), "tk");
          cuda_check(cudaMemcpyAsync(l.topk_w, tw_dev + t * L::TOPK, L::TOPK * 4, cudaMemcpyDeviceToDevice, s), "tw");
          cuda_check(cudaMemcpyAsync(l.x_mlp, X + (size_t)t * L::D, L::D * 4, cudaMemcpyDeviceToDevice, s), "x");
          cuda_check(cudaMemcpyAsync(l.inj, INJ + t * L::S, L::S * 4, cudaMemcpyDeviceToDevice, s), "inj");
          run_post(li);
          cuda_check(cudaMemcpyAsync(H + (size_t)t * L::S * L::D, h, HB, cudaMemcpyDeviceToDevice, s), "h out");
        }
        cuda_check(cudaStreamSynchronize(s), "prefill layer");  // tk_host is reused by the next layer
      }
      if (use_mtp) {  // MTP KV for these positions; the last prompt token's needs the sampled token
        for (int t = 0; t < T && b0 + t + 1 < n; ++t) {
          cuda_check(cudaMemcpyAsync(h, H + (size_t)t * L::S * L::D, HB, cudaMemcpyDeviceToDevice, s), "mtp h");
          mtp_draft(pos + t, toks[b0 + t + 1], false);
          cuda_check(cudaStreamSynchronize(s), "mtp kv");
        }
        cuda_check(cudaMemcpyAsync(h, H + (size_t)(T - 1) * L::S * L::D, HB, cudaMemcpyDeviceToDevice, s), "h last");
      }
      pos += T;
    }
    run_head();  // h holds the last token's streams
    cuda_check(cudaStreamSynchronize(s), "prefill");
  };
  // Speculative verification: [y, d] through the model as one batch (dense weights read once for both), with the
  // recurrent state after y kept in bk_*. Logits after y land in lg2, after d in lg2 + vocab; h = d's streams.
  LayerBatch vb;
  float *lg2 = nullptr, *lg2_dev = nullptr, *tw2 = nullptr;
  int *tk2 = nullptr, *pos2 = nullptr;
  std::vector<cudaGraphExec_t> g_pre2(n_layers, nullptr), g_post2(n_layers, nullptr);
  cudaGraphExec_t g_head2 = nullptr;
  const int K2 = LayerBatch::N * L::TOPK;
  auto pre2 = [&](int li) {
    layer_pre_n(layers[li], vb, bk_rec[li], bk_conv[li], bk_ple[li], s);
    cuda_check(cudaMemcpyAsync(tk2, vb.topk_idx, K2 * sizeof(int), cudaMemcpyDeviceToHost, s), "tk2");
    cuda_check(cudaMemcpyAsync(tw2, vb.topk_w, K2 * sizeof(float), cudaMemcpyDeviceToHost, s), "tw2");
  };
  auto head2 = [&] {
    head_logits_n(head, vb, lg2_dev, s);
    cuda_check(cudaMemcpyAsync(lg2, lg2_dev, 2 * vocab * 4, cudaMemcpyDeviceToHost, s), "lg2");
  };
  if (use_mtp) {
    vb = make_layer_batch();
    cuda_check(cudaMalloc(&lg2_dev, 2 * vocab * 4), "lg2 dev");
    cuda_check(cudaMallocHost(&lg2, 2 * vocab * 4), "lg2");
    cuda_check(cudaMallocHost(&tk2, K2 * sizeof(int)), "tk2");
    cuda_check(cudaMallocHost(&tw2, K2 * sizeof(float)), "tw2");
    cuda_check(cudaMallocHost(&pos2, 2 * sizeof(int)), "pos2");
    if (use_graphs) {
      for (int li = 0; li < n_layers; ++li) {
        g_pre2[li] = capture([&] { pre2(li); });
        g_post2[li] = capture([&] { layer_moe_n(layers[li], vb, s); });
      }
      g_head2 = capture(head2);
    }
  }
  auto verify2 = [&](int y, int d) {
    if (pos + 2 > max_ctx) throw std::runtime_error("context full (" + std::to_string(max_ctx) + " tokens)");
    embed(y, H0);
    embed(d, H0 + L::S * L::D);
    pos2[0] = pos, pos2[1] = pos + 1;
    cuda_check(cudaMemcpyAsync(vb.h, H0, 2 * HB, cudaMemcpyHostToDevice, s), "verify h");
    cuda_check(cudaMemcpyAsync(vb.pos, pos2, 2 * sizeof(int), cudaMemcpyHostToDevice, s), "verify pos");
    for (int li = 0; li < n_layers; ++li)
      if (layers[li].has_ple) {
        DecoderLayer& l = layers[li];
        ple_fetch(l, y, s, vb.ple_emb);
        bk_ple_host[li].prev[0] = l.ple.prev[0], bk_ple_host[li].prev[1] = l.ple.prev[1];
        bk_ple_host[li].seg_len = l.ple.seg_len;
        ple_fetch(l, d, s, vb.ple_emb + P::HEADS * P::HEAD_DIM);
      }
    for (int li = 0; li < n_layers; ++li) {
      if (use_graphs) cuda_check(cudaGraphLaunch(g_pre2[li], s), "graph pre2");
      else pre2(li);
      auto tw = Clock::now();
      cuda_check(cudaStreamSynchronize(s), "router2");
      t_sync += ms_since(tw);
      tw = Clock::now();
      std::vector<float> wmax(L::E, 0.f);  // one ensure for both tokens; skip_w as in route()
      for (int i = 0; i < K2; ++i) wmax[tk2[i]] = std::max(wmax[tk2[i]], tw2[i]);
      std::vector<int> uni, slot_of(L::E, -1);
      for (int e = 0; e < L::E; ++e)
        if (wmax[e] > 0 && !(skip_w > 0 && wmax[e] < skip_w && cache.on_ssd(li, e))) uni.push_back(e);
      std::vector<int> us(uni.size());
      cache.ensure(li, uni.data(), (int)uni.size(), us.data(), s);  // never empty: each token's weights sum to 1
      for (size_t i = 0; i < uni.size(); ++i) slot_of[uni[i]] = us[i];
      bool dropped = false;
      for (int i = 0; i < K2; ++i) {
        if (slot_of[tk2[i]] < 0) tw2[i] = 0.f, tk2[i] = us[0], dropped = true, ++skipped;
        else tk2[i] = slot_of[tk2[i]];
      }
      cuda_check(cudaMemcpyAsync(vb.topk_idx, tk2, K2 * sizeof(int), cudaMemcpyHostToDevice, s), "slots2");
      if (dropped) cuda_check(cudaMemcpyAsync(vb.topk_w, tw2, K2 * sizeof(float), cudaMemcpyHostToDevice, s), "w2");
      t_ensure += ms_since(tw);
      if (use_graphs) cuda_check(cudaGraphLaunch(g_post2[li], s), "graph post2");
      else layer_moe_n(layers[li], vb, s);
    }
    const auto tv = Clock::now();
    if (use_graphs) cuda_check(cudaGraphLaunch(g_head2, s), "graph head2");
    else head2();
    cuda_check(cudaMemcpyAsync(h, vb.h + L::S * L::D, HB, cudaMemcpyDeviceToDevice, s), "h = d");
    cuda_check(cudaStreamSynchronize(s), "verify");
    t_verify_tail += ms_since(tv);
    pos += 2;
  };
  // Undo d after verify2: recurrent state and PLE history back to after y, h = y's streams. Attention needs nothing:
  // entries past pos are never read and get overwritten.
  auto rollback = [&] {
    for (int li = 0; li < n_layers; ++li) {
      DecoderLayer& l = layers[li];
      if (!l.is_attn) {
        cuda_check(cudaMemcpyAsync(l.rec_state, bk_rec[li], REC * 4, cudaMemcpyDeviceToDevice, s), "restore rec");
        cuda_check(cudaMemcpyAsync(l.conv_state, bk_conv[li], CONVS * 4, cudaMemcpyDeviceToDevice, s), "restore conv");
      }
      if (l.has_ple) {
        cuda_check(cudaMemcpyAsync(l.ple.state, bk_ple[li], PLES * 4, cudaMemcpyDeviceToDevice, s), "restore ple");
        l.ple.prev[0] = bk_ple_host[li].prev[0], l.ple.prev[1] = bk_ple_host[li].prev[1];
        l.ple.seg_len = bk_ple_host[li].seg_len;
      }
    }
    cuda_check(cudaMemcpyAsync(h, vb.h, HB, cudaMemcpyDeviceToDevice, s), "h back");
    --pos;
  };

  if (!check_dir.empty()) {
    auto slurp = [](const std::string& path) {
      std::ifstream f(path, std::ios::binary | std::ios::ate);
      if (!f) throw std::runtime_error("missing " + path);
      std::vector<char> b((size_t)f.tellg());
      f.seekg(0);
      f.read(b.data(), b.size());
      return b;
    };
    // QBE_CHECK_WRITE=1: make this run the reference (writes logits.f32 for tokens.i32), e.g. to measure later runs'
    // drift from this engine's exact output rather than from the PyTorch model.
    const bool write_ref = std::getenv("QBE_CHECK_WRITE") != nullptr;
    const auto tb = slurp(check_dir + "/tokens.i32");
    const int T = (int)(tb.size() / 4);
    auto lb = write_ref ? std::vector<char>((size_t)T * vocab * 4) : slurp(check_dir + "/logits.f32");
    float* ref = reinterpret_cast<float*>(lb.data());
    if ((int64_t)lb.size() != (int64_t)T * vocab * 4) throw std::runtime_error("reference logits shape");
    const int32_t* toks = reinterpret_cast<const int32_t*>(tb.data());
    auto kld = [&](const float* r, const float* lg) {  // KL(ref || lg)
      double mr = -1e30, mg = -1e30, sr = 0, sg = 0, k = 0;
      for (int64_t i = 0; i < vocab; ++i) mr = std::max(mr, (double)r[i]), mg = std::max(mg, (double)lg[i]);
      for (int64_t i = 0; i < vocab; ++i) sr += std::exp(r[i] - mr), sg += std::exp(lg[i] - mg);
      const double lr = mr + std::log(sr), lgs = mg + std::log(sg);
      for (int64_t i = 0; i < vocab; ++i) k += std::exp(r[i] - lr) * ((r[i] - lr) - (lg[i] - lgs));
      return k;
    };
    // With --mtp: the draft at each position against tools/reference/mtp_probe.py's mtp_logits.f32 (BF16 experts there,
    // NVFP4 here) and against the main reference's next prediction.
    std::vector<char> mb;
    if (use_mtp) mb = slurp(check_dir + "/mtp_logits.f32");
    if (use_mtp && (int64_t)mb.size() != (int64_t)(T - 1) * vocab * 4) throw std::runtime_error("mtp_logits.f32 shape");
    double mkl = 0;
    int m_top1 = 0, m_agree = 0;
    double kl_sum = 0, kl_max = 0, nll_ref = 0, nll = 0;  // nll: of the text's own next token
    int top1 = 0;
    auto logp = [&](const float* x, int tok) {
      double mx = -1e30, s = 0;
      for (int64_t i = 0; i < vocab; ++i) mx = std::max(mx, (double)x[i]);
      for (int64_t i = 0; i < vocab; ++i) s += std::exp(x[i] - mx);
      return x[tok] - mx - std::log(s);
    };
    for (int t = 0; t < T; ++t) {
      if (use_mtp && t > 0) {  // h: streams of token t-1; draft for t+1
        const int d = mtp_draft(t - 1, toks[t], true);
        const float* mr = reinterpret_cast<const float*>(mb.data()) + (size_t)(t - 1) * vocab;
        mkl += kld(mr, lgm);
        m_top1 += d == std::max_element(mr, mr + vocab) - mr;
        const float* rt = ref + (size_t)t * vocab;  // main model after token t: its prediction for token t+1
        m_agree += d == std::max_element(rt, rt + vocab) - rt;
      }
      step(toks[t]);
      if (write_ref) std::memcpy(ref + (size_t)t * vocab, lg, vocab * 4);
      const float* r = ref + (size_t)t * vocab;
      if (t + 1 < T) nll_ref -= logp(r, toks[t + 1]), nll -= logp(lg, toks[t + 1]);
      const double k = kld(r, lg);
      kl_sum += k;
      kl_max = std::max(kl_max, k);
      top1 += std::max_element(r, r + vocab) - r == std::max_element(lg, lg + vocab) - lg;
    }
    printf("check: %d tokens, mean KLD %.3e, max KLD %.3e, top-1 %d/%d, expert hit %.1f%%, %llu experts skipped\n", T, kl_sum / T,
           kl_max, top1, T, 100.0 * cache.hits / std::max<uint64_t>(1, cache.hits + cache.misses), (unsigned long long)skipped);
    printf("check: perplexity of the text %.4f (reference %.4f)\n", std::exp(nll / (T - 1)), std::exp(nll_ref / (T - 1)));
    if (write_ref) {
      std::ofstream f(check_dir + "/logits.f32", std::ios::binary);
      f.write(lb.data(), lb.size());
      if (!f) throw std::runtime_error("cannot write " + check_dir + "/logits.f32");
      printf("check: wrote %s/logits.f32\n", check_dir.c_str());
      return 0;
    }
    if (use_mtp)
      printf("check: mtp drafts vs reference MTP: mean KLD %.3e, top-1 %d/%d; agree with main model's next %d/%d\n",
             mkl / (T - 1), m_top1, T - 1, m_agree, T - 1);
    reset();
    prefill(toks, T);
    const float* r = ref + (size_t)(T - 1) * vocab;
    printf("check: batched prefill of %d tokens, last-token KLD %.3e, top-1 %s\n", T, kld(r, lg),
           std::max_element(r, r + vocab) - r == std::max_element(lg, lg + vocab) - lg ? "same" : "DIFFERENT");
    return 0;
  }
  std::istringstream bench_in("G " + std::to_string(bench) + " 0 1 0 8 9707 11 1879 0 358 1079 264 1273\n");
  if (bench) stop.clear();
  std::istream& cmds = bench ? static_cast<std::istream&>(bench_in) : std::cin;
  std::string line;
  while (std::getline(cmds, line)) {
    std::istringstream in(line);
    std::string cmd;
    in >> cmd;
    if (cmd == "R") { reset(); printf("E 0 0 0 0 0\n"); fflush(stdout); continue; }
    if (cmd != "G") { printf("X unknown command\n"); fflush(stdout); continue; }
    int max_new, seed, n;
    float temp, top_p;
    in >> max_new >> temp >> top_p >> seed >> n;
    std::vector<int> feed(n);
    for (auto& t : feed) in >> t;
    if (!in || n < 1) { printf("X bad G line\n"); fflush(stdout); continue; }
    std::mt19937 rng(seed);
    const uint64_t h0_hits = cache.hits, h0_miss = cache.misses, h0_host = cache.host_hits;
    const double r0 = cache.read_ms;
    t_sync = t_ensure = t_pref = t_in = t_head = t_samp = t_mtp = t_mtp_head = t_verify_tail = 0;
    const auto tf = Clock::now();
    if (use_mtp && pos > 0) mtp_draft(pos - 1, feed[0], false);  // h still holds the last fed token's streams
    if (n > 1) prefill(feed.data(), n);
    else step(feed[0]);
    const double feed_ms = ms_since(tf);
    const auto tg = Clock::now();
    int n_new = 0;
    auto sample = [&](const float* lg) {
      const auto ts = Clock::now();
      int tok;
      if (temp <= 0) {
        tok = (int)(std::max_element(lg, lg + vocab) - lg);
      } else {  // temperature + nucleus over the top-k candidates
        std::vector<int> cand(vocab);
        for (int64_t i = 0; i < vocab; ++i) cand[i] = (int)i;
        const int C = 20;  // generation_config.json top_k
        std::partial_sort(cand.begin(), cand.begin() + C, cand.end(), [&](int a, int b) { return lg[a] > lg[b]; });
        std::vector<double> p(C);
        double sum = 0;
        for (int i = 0; i < C; ++i) sum += p[i] = std::exp((lg[cand[i]] - lg[cand[0]]) / temp);
        double acc = 0;
        int keep = C;
        for (int i = 0; i < C; ++i) if ((acc += p[i] / sum) >= top_p) { keep = i + 1; break; }
        std::discrete_distribution<int> dist(p.begin(), p.begin() + keep);
        tok = cand[dist(rng)];
      }
      t_samp += ms_since(ts);
      return tok;
    };
    auto emit = [&](int tok) {  // true: generation ends here (the token is not fed to the model)
      printf("T %d\n", tok);
      fflush(stdout);
      ++n_new;
      return std::find(stop.begin(), stop.end(), tok) != stop.end() || n_new == max_new;
    };
    if (max_new > 0 && !use_mtp) {
      for (int tok; !emit(tok = sample(lg));) step(tok);
    } else if (max_new > 0) {
      // Speculative decoding. Each round feeds [y, d]: y the token just sampled, d the MTP's guess of the one after.
      // The token after y is sampled from the target model's own distribution (lg2) as without MTP, so the output does
      // not depend on the drafts; when it equals d, the logits after d are already there and the round yields two.
      // A round costs ~1.5 plain steps (both tokens' experts and attention), so it pays only above ~55% accepted
      // drafts: below that (an average over recent rounds), run plain steps for a while, keeping the MTP layer's KV
      // current, then try again.
      static const int QBE_PLAIN = std::getenv("QBE_PLAIN") ? std::atoi(std::getenv("QBE_PLAIN")) : 64;
      double ema = 0.75;
      int plain = 0;
      int y = sample(lg);
      for (bool done = emit(y); !done;) {
        if (plain > 0) {
          mtp_draft(pos - 1, y, false);
          step(y);
          --plain;
          done = emit(y = sample(lg));
          continue;
        }
        const int d = mtp_draft(pos - 1, y, true);
        verify2(y, d);
        ++drafts;
        const int z = sample(lg2);
        const bool fin = emit(z), ok = z == d;
        accepted += ok;
        ema = 0.9 * ema + 0.1 * ok;
        if (ok && !fin) {
          done = emit(y = sample(lg2 + vocab));
          // MTP KV for the round's first position (d followed it); then h = d's streams for the next draft
          cuda_check(cudaMemcpyAsync(h, vb.h, HB, cudaMemcpyDeviceToDevice, s), "h = y");
          mtp_draft(pos - 2, d, false);
          cuda_check(cudaMemcpyAsync(h, vb.h + L::S * L::D, HB, cudaMemcpyDeviceToDevice, s), "h = d");
        } else {
          rollback();  // a wrong draft, or the end: the model state is "z not fed yet"
          done = fin;
          y = z;
        }
        if (ema < 0.55) plain = QBE_PLAIN, ema = 0.65;
      }
    }
    const uint64_t dh = cache.hits - h0_hits, dm = cache.misses - h0_miss;
    fprintf(stderr, "stats: %llu VRAM misses (%llu from RAM), %.0f ms waiting for SSD, next-layer prediction %.1f%% right, %llu skipped\n",
            (unsigned long long)(cache.misses - h0_miss), (unsigned long long)(cache.host_hits - h0_host), cache.read_ms - r0,
            pred_total ? 100.0 * pred_hit / pred_total : 0.0, (unsigned long long)skipped);
    fprintf(stderr, "time: %.0f ms waiting for the GPU, %.0f ms in ensure, %.0f ms in prefetch, %.0f ms embed+PLE, %.0f ms "
            "last layer+head, %.0f ms sampling\n", t_sync, t_ensure, t_pref, t_in, t_head, t_samp);
    if (use_mtp)
      fprintf(stderr, "mtp: %llu of %llu drafts accepted (%.1f%%); %.0f ms in MTP (%.0f ms of it its head), %.0f ms "
              "last layer+head of verify rounds\n", (unsigned long long)accepted, (unsigned long long)drafts,
              drafts ? 100.0 * accepted / drafts : 0.0, t_mtp, t_mtp_head, t_verify_tail);
    fflush(stderr);
    if (trace) std::fflush(trace);
    if (!profile.empty() && !bench) cache.save_profile(profile);  // greedy bench text would skew the profile
    printf("E %d %.0f %d %.0f %.1f\n", n, feed_ms, n_new, ms_since(tg), dh + dm ? 100.0 * dh / (dh + dm) : 0.0);
    fflush(stdout);
  }
  return 0;
} catch (const std::exception& e) {
  fprintf(stderr, "error: %s\n", e.what());
  return 1;
}
