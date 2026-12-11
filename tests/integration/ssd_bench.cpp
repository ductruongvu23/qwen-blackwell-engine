// How fast can routed experts come off the disk? Reads random experts' weights (1.5 MB each) three ways:
// one at a time, 8 at a time, and again once they are in the OS file cache.
// Usage: ssd_bench <model_dir> [n]
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <chrono>
#include <cstdio>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "core/safetensors.h"

using namespace qbe;

static void read_at(const std::string& file, uint64_t off, uint64_t n, void* out) {
  std::wstring w(MultiByteToWideChar(CP_UTF8, 0, file.c_str(), -1, nullptr, 0), L'\0');
  MultiByteToWideChar(CP_UTF8, 0, file.c_str(), -1, w.data(), (int)w.size());
  HANDLE h = CreateFileW(w.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_RANDOM_ACCESS, nullptr);
  OVERLAPPED o{};
  o.Offset = (DWORD)off;
  o.OffsetHigh = (DWORD)(off >> 32);
  DWORD got = 0;
  if (h == INVALID_HANDLE_VALUE || !ReadFile(h, out, (DWORD)n, &got, &o) || got != n) { fprintf(stderr, "read failed\n"); exit(1); }
  CloseHandle(h);
}

int main(int argc, char** argv) {
  if (argc < 2) { fprintf(stderr, "usage: ssd_bench <model_dir> [n]\n"); return 2; }
  const int n = argc > 2 ? std::atoi(argv[2]) : 200;
  const TensorIndex idx = load_safetensors_dir(argv[1]);
  std::mt19937 rng(12345);
  auto pick = [&] {  // n distinct random experts' gate weights (first of the back-to-back weights when laid out so)
    std::vector<const TensorInfo*> v;
    for (int i = 0; i < n; ++i)
      v.push_back(&idx.at("model.language_model.layers." + std::to_string(rng() % 40) + ".mlp.experts." +
                          std::to_string(rng() % 256) + ".down_proj.weight"));
    return v;
  };
  const uint64_t B = 3ull * 512 * 2048 / 2;  // down + gate + up weights
  auto run = [&](const std::vector<const TensorInfo*>& v, int threads) {
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<std::thread> th;
    for (int t = 0; t < threads; ++t)
      th.emplace_back([&, t] {
        std::vector<uint8_t> buf(B);
        for (size_t i = t; i < v.size(); i += threads) read_at(v[i]->file, v[i]->offset, B, buf.data());
      });
    for (auto& x : th) x.join();
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return std::pair<double, double>(s * 1000 / v.size(), v.size() * B / s / 1e9);
  };
  const auto a = pick(), b = pick();
  auto r1 = run(a, 1);
  printf("cold, 1 at a time : %.2f ms/expert, %.2f GB/s\n", r1.first, r1.second);
  auto r2 = run(b, 8);
  printf("cold, 8 at a time : %.2f ms/expert, %.2f GB/s\n", r2.first, r2.second);
  auto r3 = run(a, 1);
  printf("cached, 1 at a time: %.2f ms/expert, %.2f GB/s\n", r3.first, r3.second);
  auto r4 = run(a, 8);
  printf("cached, 8 at a time: %.2f ms/expert, %.2f GB/s\n", r4.first, r4.second);
  return 0;
}
