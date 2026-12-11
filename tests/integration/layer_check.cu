// P2 parity: one full decoder layer decoded token by token against tools/reference/layer_ref.py.
// Usage: layer_check <model_dir> <ref_dir> [layer]   (layer defaults to 0; must match the reference)
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "model/decoder_layer.h"

using namespace qbe;

#define REQUIRE(c, ...) do { if (!(c)) { fprintf(stderr, "FAIL: " __VA_ARGS__); fprintf(stderr, "\n"); exit(1); } } while (0)

template <class T> static std::vector<T> read_ref(const std::string& dir, const std::string& name) {
  std::ifstream f(dir + "/" + name, std::ios::binary | std::ios::ate);
  REQUIRE(f, "missing reference file %s", name.c_str());
  std::vector<T> v((size_t)f.tellg() / sizeof(T));
  f.seekg(0);
  f.read(reinterpret_cast<char*>(v.data()), v.size() * sizeof(T));
  return v;
}
static std::vector<float> to_host(const float* d, size_t n) {
  std::vector<float> v(n);
  cuda_check(cudaMemcpy(v.data(), d, n * 4, cudaMemcpyDeviceToHost), "copy back");
  return v;
}
static double rel_err(const float* a, const float* b, size_t n) {
  double e = 0, r = 0;
  for (size_t i = 0; i < n; ++i) { e += ((double)a[i] - b[i]) * ((double)a[i] - b[i]); r += (double)b[i] * b[i]; }
  return std::sqrt(e / r);
}

int main(int argc, char** argv) {
  if (argc < 3) { fprintf(stderr, "usage: layer_check <model_dir> <ref_dir> [layer]\n"); return 2; }
  const std::string ref = argv[2];
  const int layer = argc > 3 ? std::atoi(argv[3]) : 0;
  const TensorIndex idx = load_safetensors_dir(argv[1]);
  const int HD = DecoderLayer::S * DecoderLayer::D, D = DecoderLayer::D, K = DecoderLayer::TOPK;
  const auto h_in = read_ref<float>(ref, "h_in_seq.f32"), h_out = read_ref<float>(ref, "h_out_seq.f32");
  const auto topk_ref = read_ref<int>(ref, "topk_idx_seq.i32");
  const int T = (int)(h_in.size() / HD);
  REQUIRE(T > 1 && h_out.size() == h_in.size() && topk_ref.size() == (size_t)T * K, "reference sizes inconsistent");
  const char* first_names[] = {"x_attn", "y_attn", "x_mlp", "y_mlp"};

  for (DenseFormat fmt : {DenseFormat::BF16, DenseFormat::Q6}) {
    const bool exact = fmt == DenseFormat::BF16;
    DeviceArena arena(640ull << 20);
    DecoderLayer L = load_layer(idx, layer, fmt, arena);
    float* h;
    cuda_check(cudaMalloc(&h, HD * 4), "h");
    reset_state(L, 0);
    double worst = 0;
    int topk_diff = 0;
    for (int t = 0; t < T; ++t) {
      cuda_check(cudaMemcpy(h, h_in.data() + (size_t)t * HD, HD * 4, cudaMemcpyHostToDevice), "h in");
      layer_step(L, h, -1, 0);
      const auto got = to_host(h, HD);
      const double e = rel_err(got.data(), h_out.data() + (size_t)t * HD, HD);
      worst = std::max(worst, e);
      std::vector<int> ti(K);
      cuda_check(cudaMemcpy(ti.data(), L.topk_idx, K * 4, cudaMemcpyDeviceToHost), "topk");
      std::vector<int> a(ti), b(topk_ref.begin() + t * K, topk_ref.begin() + (t + 1) * K);
      std::sort(a.begin(), a.end());
      std::sort(b.begin(), b.end());
      std::vector<int> common;
      std::set_intersection(a.begin(), a.end(), b.begin(), b.end(), std::back_inserter(common));
      topk_diff += K - (int)common.size();
      if (t == 0) {
        const float* parts[] = {L.x_attn, L.y_attn, L.x_mlp, L.y_mlp};
        printf("[%s] token 0:", exact ? "BF16" : "Q6");
        for (int i = 0; i < 4; ++i)
          printf(" %s %.2e", first_names[i], rel_err(to_host(parts[i], D).data(), read_ref<float>(ref, std::string(first_names[i]) + ".f32").data(), D));
        printf("\n");
      }
      printf("[%s] token %d: h_out rel err %.2e\n", exact ? "BF16" : "Q6", t, e);
    }
    cudaEvent_t t0, t1;
    cudaEventCreate(&t0);
    cudaEventCreate(&t1);
    const int reps = 100;
    cudaEventRecord(t0);
    for (int i = 0; i < reps; ++i) layer_step(L, h, -1, 0);  // state keeps evolving; timing only
    cudaEventRecord(t1);
    cuda_check(cudaEventSynchronize(t1), "timing");
    float ms;
    cudaEventElapsedTime(&ms, t0, t1);
    printf("[%s] worst h_out rel err %.2e, routed experts differing from reference: %d of %d, layer step %.1f us, "
           "arena %.0f MiB\n",
           exact ? "BF16" : "Q6", worst, topk_diff, T * K, ms * 1e3 / reps, arena.used() / 1048576.0);
    if (exact) REQUIRE(worst < 1e-4 && topk_diff == 0, "BF16 path must match the reference");
    // Q6 quality is judged by end-to-end KLD, not here: the layer input is a raw embedding, not what the layer sees in
    // the model. This bound only catches broken kernels (NaN, wrong layout).
    else REQUIRE(worst < 0.25, "Q6 path error far too large: kernel bug?");
    cudaFree(h);
  }
  printf("PASS\n");
  return 0;
}
