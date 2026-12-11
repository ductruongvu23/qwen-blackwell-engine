#include "model/mtp_experts.h"

#include <cuda_fp8.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <stdexcept>
#include <vector>

namespace qbe {
namespace {

constexpr int E = 256, D = 2048, I = 512;
constexpr size_t W = (size_t)I * D / 2, SC = (size_t)I * D / 16, SLOT = 3 * (W + SC);
constexpr uint32_t MAGIC = 0x4D454251u;  // "QBEM"
constexpr uint32_t VERSION = 1;
constexpr size_t HEADER = 16, SCALES = (size_t)E * 3 * 4;  // header, then E slots, then [E][3] scale2 (down, gate, up)

const float kMag[8] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};

// BF16 [rows][cols] -> NVFP4 codes q [rows][cols/2] and FP8 scales sc [rows][cols/16]; returns the per-matrix scale.
float quantize(const uint16_t* w, int rows, int cols, uint8_t* q, uint8_t* sc) {
  auto f = [](uint16_t b) {
    const uint32_t u = (uint32_t)b << 16;
    float v;
    std::memcpy(&v, &u, 4);
    return v;
  };
  float amax = 0.f;
  for (size_t i = 0; i < (size_t)rows * cols; ++i) amax = std::max(amax, std::fabs(f(w[i])));
  const float s2 = amax > 0 ? amax / (6.f * 448.f) : 1.f;  // modelopt: the largest group scale lands at E4M3's max
  for (size_t g = 0; g < (size_t)rows * cols / 16; ++g) {
    const uint16_t* x = w + g * 16;
    float gmax = 0.f;
    for (int k = 0; k < 16; ++k) gmax = std::max(gmax, std::fabs(f(x[k])));
    const __nv_fp8_e4m3 s8(gmax / 6.f / s2);
    sc[g] = s8.__x;
    const float ds = (float)s8 * s2, inv = ds > 0 ? 1.f / ds : 0.f;
    for (int k = 0; k < 16; k += 2)
      q[g * 8 + k / 2] = (uint8_t)(e2m1_encode(f(x[k]) * inv) | (e2m1_encode(f(x[k + 1]) * inv) << 4));
  }
  return s2;
}

void build(const TensorIndex& idx, const std::string& path) {
  for (int c = 0; c < 16; ++c)  // self-check: every code round-trips (negative zero encodes as zero)
    if (e2m1_encode((c & 8 ? -1.f : 1.f) * kMag[c & 7]) != (c == 8 ? 0 : c)) throw std::logic_error("e2m1_encode");
  const TensorInfo& gu = idx.at("mtp.layers.0.mlp.experts.gate_up_proj");
  const TensorInfo& dn = idx.at("mtp.layers.0.mlp.experts.down_proj");
  if (gu.dtype != "BF16" || gu.shape != std::vector<int64_t>{E, 2 * I, D} || dn.dtype != "BF16" ||
      dn.shape != std::vector<int64_t>{E, D, I})
    throw std::runtime_error("mtp experts: unexpected layout");
  std::vector<uint8_t> out(HEADER + E * SLOT + SCALES);
  const uint32_t hdr[4] = {MAGIC, VERSION, E, 0};
  std::memcpy(out.data(), hdr, sizeof(hdr));
  float* scales = reinterpret_cast<float*>(out.data() + HEADER + E * SLOT);
  std::exception_ptr err;
#pragma omp parallel for schedule(dynamic, 1)
  for (int e = 0; e < E; ++e) {
    try {
      std::vector<uint16_t> a((size_t)2 * I * D), b((size_t)D * I);
      read_tensor_range(gu, (uint64_t)e * a.size() * 2, a.size() * 2, a.data());
      read_tensor_range(dn, (uint64_t)e * b.size() * 2, b.size() * 2, b.data());
      uint8_t* slot = out.data() + HEADER + e * SLOT;  // down_w gate_w up_w down_s gate_s up_s
      scales[e * 3 + 0] = quantize(b.data(), D, I, slot, slot + 3 * W);
      scales[e * 3 + 1] = quantize(a.data(), I, D, slot + W, slot + 3 * W + SC);
      scales[e * 3 + 2] = quantize(a.data() + (size_t)I * D, I, D, slot + 2 * W, slot + 3 * W + 2 * SC);
    } catch (...) {
#pragma omp critical
      err = std::current_exception();
    }
  }
  if (err) std::rethrow_exception(err);
  const std::string tmp = path + ".tmp";
  FILE* f = std::fopen(tmp.c_str(), "wb");
  if (!f) throw std::runtime_error("cannot write " + tmp);
  const bool ok = std::fwrite(out.data(), 1, out.size(), f) == out.size();
  if (std::fclose(f) != 0 || !ok) throw std::runtime_error("short write to " + tmp);
  std::filesystem::rename(tmp, path);
}

bool valid(const std::string& path) {
  std::error_code ec;
  if (std::filesystem::file_size(path, ec) != HEADER + E * SLOT + SCALES || ec) return false;
  FILE* f = std::fopen(path.c_str(), "rb");
  uint32_t hdr[4] = {};
  const bool ok = f && std::fread(hdr, 4, 4, f) == 4 && hdr[0] == MAGIC && hdr[1] == VERSION && hdr[2] == (uint32_t)E;
  if (f) std::fclose(f);
  return ok;
}

}  // namespace

int e2m1_encode(float v) {
  const float a = std::fabs(v);
  int m = 0;
  while (m < 7 && a > 0.5f * (kMag[m] + kMag[m + 1])) ++m;
  return m == 0 ? 0 : (v < 0 ? 8 : 0) | m;
}

void add_mtp_experts(TensorIndex& idx, const std::string& path, int as_layer) {
  if (!valid(path)) {
    fprintf(stderr, "quantizing the MTP layer's experts to NVFP4 into %s (once)...\n", path.c_str());
    build(idx, path);
  }
  const std::string base = "model.language_model.layers." + std::to_string(as_layer) + ".mlp.experts.";
  const char* proj[3] = {"down_proj", "gate_proj", "up_proj"};
  for (int e = 0; e < E; ++e)
    for (int j = 0; j < 3; ++j) {
      const int64_t rows = j == 0 ? D : I, cols = j == 0 ? I : D;
      const std::string p = base + std::to_string(e) + "." + proj[j];
      const uint64_t slot = HEADER + (uint64_t)e * SLOT;
      idx[p + ".weight"] = TensorInfo{path, "U8", {rows, cols / 2}, slot + j * W, W};
      idx[p + ".weight_scale"] = TensorInfo{path, "F8_E4M3", {rows, cols / 16}, slot + 3 * W + j * SC, SC};
      idx[p + ".weight_scale_2"] = TensorInfo{path, "F32", {}, HEADER + E * SLOT + (uint64_t)(e * 3 + j) * 4, 4};
    }
}

}  // namespace qbe
