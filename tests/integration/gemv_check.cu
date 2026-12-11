// P2 parity: Q6 and NVFP4 GEMV kernels against the layer reference from tools/reference/layer_ref.py.
// Usage: gemv_check <model_dir> <ref_dir>   (ref_dir from layer_ref.py for a linear_attention layer)
#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "core/safetensors.h"
#include "cuda/nvfp4.cuh"
#include "cuda/q6.cuh"

using namespace qbe;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)
#define REQUIRE(c, ...) do { if (!(c)) { fprintf(stderr, "FAIL: " __VA_ARGS__); fprintf(stderr, "\n"); exit(1); } } while (0)

template <class T> static std::vector<T> read_ref(const std::string& dir, const std::string& file) {
  std::ifstream f(dir + "/" + file, std::ios::binary | std::ios::ate);
  REQUIRE(f, "missing reference file %s", file.c_str());
  std::vector<T> v((size_t)f.tellg() / sizeof(T));
  f.seekg(0);
  f.read(reinterpret_cast<char*>(v.data()), v.size() * sizeof(T));
  return v;
}

template <class A, class B> static double rel_err(const A& a, const B& b) {
  double e = 0, r = 0;
  for (size_t i = 0; i < a.size(); ++i) { e += ((double)a[i] - b[i]) * ((double)a[i] - b[i]); r += (double)b[i] * b[i]; }
  return std::sqrt(e / r);
}

template <class T> static T* to_device(const T* p, size_t n) {
  T* d;
  CK(cudaMalloc(&d, n * sizeof(T)));
  CK(cudaMemcpy(d, p, n * sizeof(T), cudaMemcpyHostToDevice));
  return d;
}
template <class T> static std::vector<T> to_host(const T* d, size_t n) {
  std::vector<T> v(n);
  CK(cudaMemcpy(v.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
  return v;
}

static float bf16_to_float(uint16_t h) { uint32_t u = (uint32_t)h << 16; float f; memcpy(&f, &u, 4); return f; }

int main(int argc, char** argv) {
  if (argc < 3) { fprintf(stderr, "usage: gemv_check <model_dir> <ref_dir>\n"); return 2; }
  const std::string ref = argv[2];
  TensorIndex idx = load_safetensors_dir(argv[1]);
  auto tensor = [&](const std::string& name) -> const TensorInfo& {
    auto it = idx.find(name);
    REQUIRE(it != idx.end(), "tensor %s not in checkpoint", name.c_str());
    return it->second;
  };
  std::vector<uint8_t> raw;
  const std::string L = "model.language_model.layers.0.";

  // ---- Q6: linear_attn.in_proj_qkv on the reference attention input ----
  const auto x_attn = read_ref<float>(ref, "x_attn.f32");
  const auto qkv_ref = read_ref<float>(ref, "qkv.f32");
  const TensorInfo& wq = tensor(L + "linear_attn.in_proj_qkv.weight");
  const int64_t R = wq.shape[0], C = wq.shape[1];
  REQUIRE((int64_t)x_attn.size() == C && (int64_t)qkv_ref.size() == R, "reference shapes do not match in_proj_qkv");
  read_tensor(wq, raw);
  const uint16_t* wbf = reinterpret_cast<const uint16_t*>(raw.data());

  std::vector<double> y_bf16(R, 0.0);  // exact BF16 weights, double accumulation: checks loader + reference semantics
  for (int64_t r = 0; r < R; ++r)
    for (int64_t c = 0; c < C; ++c) y_bf16[r] += (double)bf16_to_float(wbf[r * C + c]) * x_attn[c];

  DeviceArena arena(q6_arena_bytes(R, C));
  __nv_bfloat16* d_w = to_device(reinterpret_cast<const __nv_bfloat16*>(raw.data()), (size_t)(R * C));
  Q6Matrix q = q6_quantize_bf16(d_w, R, C, arena, 0);
  float* d_x = to_device(x_attn.data(), x_attn.size());
  float* d_y;
  CK(cudaMalloc(&d_y, R * sizeof(float)));
  q6_gemv(q, d_x, d_y, 0);
  const auto y_q6 = to_host(d_y, (size_t)R);

  Q6Matrix hq = q;  // same matrix with host copies, to check the kernel against q6_get on the CPU
  const auto ql = to_host(q.ql, (size_t)q.blocks() * 16), qh = to_host(q.qh, (size_t)q.blocks() * 8);
  const auto sc = to_host(q.scale, (size_t)q.blocks());
  hq.ql = const_cast<uint8_t*>(ql.data());
  hq.qh = const_cast<uint8_t*>(qh.data());
  hq.scale = const_cast<__half*>(sc.data());
  std::vector<double> y_host(R, 0.0);
  for (int64_t r = 0; r < R; ++r)
    for (int64_t j = 0; j < C / Q6_BLOCK; ++j)
      for (int l = 0; l < Q6_BLOCK; ++l) y_host[r] += (double)q6_get(hq, r * (C / Q6_BLOCK) + j, l) * x_attn[j * 32 + l];

  const double e_bf16 = rel_err(y_bf16, qkv_ref), e_kernel = rel_err(y_q6, y_host), e_q6 = rel_err(y_q6, qkv_ref);
  printf("Q6 in_proj_qkv [%lld x %lld]: BF16-on-CPU vs ref %.2e | kernel vs CPU-dequant %.2e | Q6 vs ref %.4f\n",
         (long long)R, (long long)C, e_bf16, e_kernel, e_q6);
  REQUIRE(e_bf16 < 1e-5, "BF16 GEMV disagrees with the reference: loader or reference input is wrong");
  REQUIRE(e_kernel < 1e-5, "Q6 GEMV kernel disagrees with CPU dequantization");
  REQUIRE(e_q6 < 0.05, "Q6 output error too large");

  cudaEvent_t t0, t1;
  CK(cudaEventCreate(&t0));
  CK(cudaEventCreate(&t1));
  const int reps = 200;
  CK(cudaEventRecord(t0));
  for (int i = 0; i < reps; ++i) q6_gemv(q, d_x, d_y, 0);
  CK(cudaEventRecord(t1));
  CK(cudaEventSynchronize(t1));
  float ms;
  CK(cudaEventElapsedTime(&ms, t0, t1));
  const double q6_bytes = (double)q.blocks() * 26;
  printf("Q6 GEMV: %.1f us, %.0f GB/s of weights\n", ms * 1e3 / reps, q6_bytes * reps / (ms * 1e-3) / 1e9);

  // ---- NVFP4: the 8 routed experts the reference chose, on the reference MoE input ----
  const auto x_mlp = read_ref<float>(ref, "x_mlp.f32");
  const auto topk = read_ref<int32_t>(ref, "topk_idx.i32");
  REQUIRE(topk.size() == 8, "expected 8 routed experts");
  float* d_xm = to_device(x_mlp.data(), x_mlp.size());
  float *d_g, *d_u, *d_a, *d_d;
  CK(cudaMalloc(&d_g, 4096 * sizeof(float)));
  CK(cudaMalloc(&d_u, 4096 * sizeof(float)));
  CK(cudaMalloc(&d_a, 4096 * sizeof(float)));
  CK(cudaMalloc(&d_d, 4096 * sizeof(float)));
  double worst = 0;
  float expert_us = 0;
  for (int k = 0; k < 8; ++k) {
    const std::string p = L + "mlp.experts." + std::to_string(topk[k]) + ".";
    std::vector<uint8_t*> owned;
    auto load = [&](const std::string& proj) {
      Nvfp4Matrix m;
      const TensorInfo& w = tensor(p + proj + ".weight");
      m.rows = w.shape[0];
      m.cols = w.shape[1] * 2;
      read_tensor(w, raw);
      owned.push_back(to_device(raw.data(), raw.size()));
      m.w = owned.back();
      read_tensor(tensor(p + proj + ".weight_scale"), raw);
      owned.push_back(to_device(raw.data(), raw.size()));
      m.scale = owned.back();
      read_tensor(tensor(p + proj + ".weight_scale_2"), raw);
      memcpy(&m.scale2, raw.data(), 4);
      return m;
    };
    const Nvfp4Matrix gate = load("gate_proj"), up = load("up_proj"), down = load("down_proj");
    nvfp4_gemv(gate, d_xm, d_g, 0);
    nvfp4_gemv(up, d_xm, d_u, 0);
    const auto g = to_host(d_g, (size_t)gate.rows), u = to_host(d_u, (size_t)up.rows);
    std::vector<float> act(g.size());
    for (size_t i = 0; i < g.size(); ++i) act[i] = g[i] / (1.f + std::exp(-g[i])) * u[i];
    CK(cudaMemcpy(d_a, act.data(), act.size() * sizeof(float), cudaMemcpyHostToDevice));
    nvfp4_gemv(down, d_a, d_d, 0);
    const auto d = to_host(d_d, (size_t)down.rows);
    const std::string e = "expert" + std::to_string(k);
    const double eg = rel_err(g, read_ref<float>(ref, e + "_gate.f32")), eu = rel_err(u, read_ref<float>(ref, e + "_up.f32")),
                 ed = rel_err(d, read_ref<float>(ref, e + "_down.f32"));
    worst = std::max({worst, eg, eu, ed});
    printf("expert %3d: gate %.2e  up %.2e  down %.2e\n", topk[k], eg, eu, ed);

    if (k == 0) {  // per-expert decode cost: gate + up + down, back to back
      CK(cudaEventRecord(t0));
      for (int i = 0; i < reps; ++i) { nvfp4_gemv(gate, d_xm, d_g, 0); nvfp4_gemv(up, d_xm, d_u, 0); nvfp4_gemv(down, d_a, d_d, 0); }
      CK(cudaEventRecord(t1));
      CK(cudaEventSynchronize(t1));
      CK(cudaEventElapsedTime(&ms, t0, t1));
      expert_us = ms * 1e3f / reps;
    }
    for (auto* ptr : owned) CK(cudaFree(ptr));
  }
  printf("NVFP4 expert (3 GEMV launches): %.1f us -> x320 experts/token = %.1f ms if run one by one\n", expert_us,
         expert_us * 320 / 1e3);
  REQUIRE(worst < 1e-4, "NVFP4 GEMV disagrees with the reference (worst %.2e)", worst);
  printf("PASS\n");
  return 0;
}
