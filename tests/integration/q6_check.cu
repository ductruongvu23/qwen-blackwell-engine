// P2 check: safetensors loader + Q6 quantization of every GPU-resident dense matrix.
// Usage: q6_check <model_dir>      (without a dir: self-tests only)
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "core/safetensors.h"
#include "cuda/q6.cuh"

using namespace qbe;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); return 1; } } while (0)
#define REQUIRE(c, msg) do { if (!(c)) { fprintf(stderr, "FAIL: %s\n", msg); return 1; } } while (0)

static const double MAX_REL_RMSE = 0.05;  // sanity bound; model-level KLD is the real quality gate

static int self_test() {
  // Header parser: metadata skipped, offsets made absolute, sizes checked.
  auto idx = parse_safetensors_header(
      R"({"__metadata__":{"format":"pt","x":[1,{"y":"z\"q"}]},"a.w":{"dtype":"BF16","shape":[2,3],"data_offsets":[0,12]},)"
      R"("b":{"dtype":"F32","shape":[],"data_offsets":[12,16]}})", "f", 100, 16);
  REQUIRE(idx.size() == 2 && idx["a.w"].offset == 100 && idx["a.w"].nbytes == 12 && idx["b"].offset == 112, "header parse");
  bool threw = false;
  try { parse_safetensors_header(R"({"a":{"dtype":"BF16","shape":[4],"data_offsets":[0,6]}})", "f", 0, 6); }
  catch (const std::exception&) { threw = true; }
  REQUIRE(threw, "header size mismatch must throw");

  // Q6 round trip: values that are exact multiples of the block scale must come back bit-exact.
  const int R = 64, C = 128;
  std::vector<__nv_bfloat16> h(R * C);
  std::mt19937 rng(7);
  for (int i = 0; i < R * C; ++i) {
    int block_pos = i % Q6_BLOCK;
    int q = block_pos == 0 ? 31 : (int)(rng() % 63) - 31;  // block max is 31 -> scale exactly 1/8
    h[i] = __float2bfloat16(q / 8.f);
  }
  __nv_bfloat16* d;
  CK(cudaMalloc(&d, h.size() * 2));
  CK(cudaMemcpy(d, h.data(), h.size() * 2, cudaMemcpyHostToDevice));
  DeviceArena arena(1 << 20);
  Q6Matrix m = q6_quantize_bf16(d, R, C, arena, 0);
  Q6Error e = q6_error(m, d, 0);
  REQUIRE(e.err2 == 0 && e.nonfinite == 0 && e.ref2 > 0, "Q6 exact round trip");

  // Random Gaussian data: relative RMSE near the theoretical ~2% for 6-bit absmax blocks.
  std::normal_distribution<float> g(0.f, 0.02f);
  for (auto& v : h) v = __float2bfloat16(g(rng));
  CK(cudaMemcpy(d, h.data(), h.size() * 2, cudaMemcpyHostToDevice));
  m = q6_quantize_bf16(d, R, C, arena, 0);
  e = q6_error(m, d, 0);
  const double rel = std::sqrt(e.err2 / e.ref2);
  printf("self-test: header ok, exact round trip ok, gaussian rel RMSE %.4f\n", rel);
  REQUIRE(rel > 0.005 && rel < 0.03, "Q6 gaussian error out of expected range");
  CK(cudaFree(d));
  return 0;
}

static bool gpu_dense(const std::string& name, const TensorInfo& t) {
  return t.dtype == "BF16" && t.shape.size() == 2 && t.numel() >= (1 << 20) && name.rfind("model.visual.", 0) != 0 &&
         name.rfind("mtp.", 0) != 0 && name.find("embed_tokens") == std::string::npos;
}

int main(int argc, char** argv) {
  if (int rc = self_test()) return rc;
  if (argc < 2) return 0;

  auto t0 = std::chrono::steady_clock::now();
  TensorIndex idx = load_safetensors_dir(argv[1]);
  std::vector<std::pair<std::string, const TensorInfo*>> dense;
  size_t q6_total = 0, bf16_total = 0, staging = 0;
  for (const auto& [name, t] : idx)
    if (gpu_dense(name, t)) {
      dense.emplace_back(name, &t);
      q6_total += q6_arena_bytes(t.shape[0], t.shape[1]);
      bf16_total += t.nbytes;
      staging = std::max<size_t>(staging, t.nbytes);
    }
  std::sort(dense.begin(), dense.end());
  printf("index: %zu tensors in %.2f s; %zu dense GPU matrices, BF16 %.2f GiB -> Q6 %.2f GiB\n", idx.size(),
         std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), dense.size(),
         bf16_total / 1073741824.0, q6_total / 1073741824.0);

  DeviceArena arena(q6_total);
  __nv_bfloat16* d_src;
  CK(cudaMalloc(&d_src, staging));
  std::vector<uint8_t> host;
  std::vector<std::pair<double, std::string>> worst;
  double err2 = 0, ref2 = 0;
  t0 = std::chrono::steady_clock::now();
  for (const auto& [name, t] : dense) {
    read_tensor(*t, host);
    CK(cudaMemcpy(d_src, host.data(), t->nbytes, cudaMemcpyHostToDevice));
    Q6Matrix m = q6_quantize_bf16(d_src, t->shape[0], t->shape[1], arena, 0);
    Q6Error e = q6_error(m, d_src, 0);
    REQUIRE(e.nonfinite == 0 && e.ref2 > 0, ("non-finite or all-zero weights in " + name).c_str());
    err2 += e.err2;
    ref2 += e.ref2;
    worst.emplace_back(std::sqrt(e.err2 / e.ref2), name);
  }
  const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::sort(worst.rbegin(), worst.rend());
  size_t free_b, total_b;
  CK(cudaMemGetInfo(&free_b, &total_b));
  printf("quantized %zu matrices in %.1f s (%.2f GB/s from disk); arena used %.2f GiB\n", dense.size(), secs,
         bf16_total / secs / 1e9, arena.used() / 1073741824.0);
  printf("overall rel RMSE %.4f; worst:\n", std::sqrt(err2 / ref2));
  for (size_t i = 0; i < std::min<size_t>(5, worst.size()); ++i) printf("  %.4f  %s\n", worst[i].first, worst[i].second.c_str());
  printf("cudaMemGetInfo free %zu MiB (WDDM: approximate)\n", free_b >> 20);
  REQUIRE(worst.front().first < MAX_REL_RMSE, "a matrix exceeds the Q6 error bound");
  CK(cudaFree(d_src));
  printf("PASS\n");
  return 0;
}
