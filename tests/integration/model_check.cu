// End-to-end parity: the whole model on a prompt, one layer at a time (weights do not fit in VRAM at once),
// decoding token by token, against tools/reference/model_ref.py. Reports per-layer drift and logits KLD.
// Usage: model_check <model_dir> <ref_dir> [bf16|q6|i8|all]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "model/decoder_layer.h"

using namespace qbe;

#define REQUIRE(c, ...) do { if (!(c)) { fprintf(stderr, "FAIL: " __VA_ARGS__); fprintf(stderr, "\n"); exit(1); } } while (0)

template <class T> static std::vector<T> read_ref(const std::string& path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  REQUIRE(f, "missing reference file %s", path.c_str());
  std::vector<T> v((size_t)f.tellg() / sizeof(T));
  f.seekg(0);
  f.read(reinterpret_cast<char*>(v.data()), v.size() * sizeof(T));
  return v;
}
static double rel_err(const float* a, const float* b, size_t n) {
  double e = 0, r = 0;
  for (size_t i = 0; i < n; ++i) { e += ((double)a[i] - b[i]) * ((double)a[i] - b[i]); r += (double)b[i] * b[i]; }
  return std::sqrt(e / r);
}
// KL(P_ref || P_got) over one row of logits.
static double kld(const float* ref, const float* got, size_t V) {
  auto lse = [V](const float* x) {
    double m = *std::max_element(x, x + V), s = 0;
    for (size_t i = 0; i < V; ++i) s += std::exp((double)x[i] - m);
    return m + std::log(s);
  };
  const double lr = lse(ref), lg = lse(got);
  double k = 0;
  for (size_t i = 0; i < V; ++i) {
    const double pr = (double)ref[i] - lr;
    k += std::exp(pr) * (pr - ((double)got[i] - lg));
  }
  return k;
}

int main(int argc, char** argv) {
  if (argc < 3) { fprintf(stderr, "usage: model_check <model_dir> <ref_dir> [bf16|q6|i8|all]\n"); return 2; }
  const std::string ref = argv[2], which = argc > 3 ? argv[3] : "all";
  const TensorIndex idx = load_safetensors_dir(argv[1]);
  const auto tokens = read_ref<int32_t>(ref + "/tokens.i32");
  const auto ref_logits = read_ref<float>(ref + "/logits.f32");
  const int T = (int)tokens.size(), HD = DecoderLayer::S * DecoderLayer::D, D = DecoderLayer::D;
  const size_t V = ref_logits.size() / T;
  REQUIRE(T > 0 && V * T == ref_logits.size(), "reference logits shape");
  int n_layers = 0;
  while (idx.count("model.language_model.layers." + std::to_string(n_layers) + ".mlp.gate.weight")) ++n_layers;

  // Embeddings, repeated over the residual streams.
  const TensorInfo& et = idx.at("model.language_model.embed_tokens.weight");
  REQUIRE(et.dtype == "BF16" && et.shape.size() == 2 && et.shape[1] == D, "embed_tokens layout");
  std::vector<float> h0((size_t)T * HD);
  std::vector<uint16_t> row(D);
  for (int t = 0; t < T; ++t) {
    read_tensor_range(et, (uint64_t)tokens[t] * D * 2, D * 2, row.data());
    for (int s = 0; s < DecoderLayer::S; ++s)
      for (int d = 0; d < D; ++d) {
        const uint32_t u = (uint32_t)row[d] << 16;
        std::memcpy(&h0[(size_t)t * HD + s * D + d], &u, 4);
      }
  }

  bool all_ok = true;
  for (DenseFormat fmt : {DenseFormat::BF16, DenseFormat::Q6, DenseFormat::I8}) {
    const bool exact = fmt == DenseFormat::BF16;
    const char* name = exact ? "BF16" : fmt == DenseFormat::Q6 ? "Q6" : "I8";
    const char* key = exact ? "bf16" : fmt == DenseFormat::Q6 ? "q6" : "i8";
    if (which != "all" && which != key) continue;
    float* h;
    cuda_check(cudaMalloc(&h, h0.size() * 4), "h");
    cuda_check(cudaMemcpy(h, h0.data(), h0.size() * 4, cudaMemcpyHostToDevice), "h0");
    const auto t_start = std::chrono::steady_clock::now();
    double load_s = 0, step_ms = 0;
    for (int li = 0; li < n_layers; ++li) {
      const auto t0 = std::chrono::steady_clock::now();
      DeviceArena arena(700ull << 20);
      DecoderLayer L = load_layer(idx, li, fmt, arena, 64);
      cuda_check(cudaDeviceSynchronize(), "load");
      const auto t1 = std::chrono::steady_clock::now();
      reset_state(L, 0);
      for (int t = 0; t < T; ++t) layer_step(L, h + (size_t)t * HD, tokens[t], 0);
      cuda_check(cudaDeviceSynchronize(), "layer");
      const auto t2 = std::chrono::steady_clock::now();
      load_s += std::chrono::duration<double>(t1 - t0).count();
      step_ms += std::chrono::duration<double, std::milli>(t2 - t1).count();
      std::vector<float> got(h0.size());
      cuda_check(cudaMemcpy(got.data(), h, got.size() * 4, cudaMemcpyDeviceToHost), "h back");
      const auto want = read_ref<float>(ref + "/h_layer" + std::to_string(li) + ".f32");
      REQUIRE(want.size() == got.size(), "h_layer%d size", li);
      double worst = 0;
      for (int t = 0; t < T; ++t) worst = std::max(worst, rel_err(&got[(size_t)t * HD], &want[(size_t)t * HD], HD));
      printf("[%s] layer %2d%s%s: worst-token h rel err %.2e\n", name, li, L.is_attn ? " attn" : " gdn ",
             L.has_ple ? "+PLE" : "    ", worst);
      fflush(stdout);
    }
    DeviceArena harena(1400ull << 20);
    ModelHead head = load_head(idx, fmt, harena);
    float* lg;
    cuda_check(cudaMalloc(&lg, V * 4), "logits");
    std::vector<float> got(V);
    double kl_sum = 0, kl_max = 0;
    int top1 = 0;
    for (int t = 0; t < T; ++t) {
      head_logits(head, h + (size_t)t * HD, lg, 0);
      cuda_check(cudaMemcpy(got.data(), lg, V * 4, cudaMemcpyDeviceToHost), "logits back");
      const float* r = &ref_logits[(size_t)t * V];
      const double k = kld(r, got.data(), V);
      kl_sum += k;
      kl_max = std::max(kl_max, k);
      top1 += std::max_element(r, r + V) - r == std::max_element(got.begin(), got.end()) - got.begin();
    }
    const double total_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    printf("[%s] logits over %d tokens: mean KLD %.3e, max KLD %.3e, top-1 agreement %d/%d, last-token argmax %lld "
           "(%.0f s total, %.0f s loading, %.1f ms/token in layers)\n",
           name, T, kl_sum / T, kl_max, top1, T, (long long)(std::max_element(got.begin(), got.end()) - got.begin()),
           total_s, load_s, step_ms / T);
    if (exact && !(kl_max < 1e-4 && top1 == T)) all_ok = false;
    cudaFree(lg);
    cudaFree(h);
  }
  printf(all_ok ? "PASS\n" : "FAIL: BF16 path must match the reference\n");
  return all_ok ? 0 : 1;
}
