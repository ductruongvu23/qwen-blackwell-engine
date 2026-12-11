// P1 microbenchmark: host RAM read bandwidth by thread count, and NVMe random reads.
// Usage: host_bench [ssd_test_file] [size_gib]   (test file is created, then deleted)
#define NOMINMAX
#include <windows.h>
#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <thread>
#include <vector>

using clk = std::chrono::steady_clock;
static double secs(clk::time_point a) { return std::chrono::duration<double>(clk::now() - a).count(); }
static void die(const char* what) {
  fprintf(stderr, "error: %s (GetLastError=%lu)\n", what, GetLastError());
  exit(1);
}

static const size_t EXPERT = 1773568;  // ~1.69 MiB NVFP4 expert, 4 KiB multiple

// Logical CPUs ordered: one per P-core, then E-cores, then P-core SMT siblings.
static std::vector<int> cpu_order(int& pcores, int& ecores) {
  DWORD len = 0;
  GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
  std::vector<char> buf(len);
  if (!GetLogicalProcessorInformationEx(RelationProcessorCore, (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)buf.data(), &len))
    die("GetLogicalProcessorInformationEx");
  struct Core { BYTE eff; std::vector<int> cpus; };
  std::vector<Core> cores;
  BYTE maxeff = 0;
  for (DWORD off = 0; off < len;) {
    auto* e = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)(buf.data() + off);
    Core c{e->Processor.EfficiencyClass, {}};
    KAFFINITY m = e->Processor.GroupMask[0].Mask;
    for (int b = 0; b < 64; ++b)
      if (m >> b & 1) c.cpus.push_back(b);
    maxeff = std::max(maxeff, c.eff);
    cores.push_back(c);
    off += e->Size;
  }
  std::vector<int> first, ecpu, sib;
  pcores = ecores = 0;
  for (auto& c : cores) {
    if (c.eff == maxeff) {
      ++pcores;
      first.push_back(c.cpus[0]);
      sib.insert(sib.end(), c.cpus.begin() + 1, c.cpus.end());
    } else {
      ++ecores;
      ecpu.insert(ecpu.end(), c.cpus.begin(), c.cpus.end());
    }
  }
  first.insert(first.end(), ecpu.begin(), ecpu.end());
  first.insert(first.end(), sib.begin(), sib.end());
  return first;
}

static uint64_t sum_range(const uint8_t* p, size_t n) {
  __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0;
  for (size_t i = 0; i + 128 <= n; i += 128) {
    a0 = _mm256_add_epi64(a0, _mm256_load_si256((const __m256i*)(p + i)));
    a1 = _mm256_add_epi64(a1, _mm256_load_si256((const __m256i*)(p + i + 32)));
    a2 = _mm256_add_epi64(a2, _mm256_load_si256((const __m256i*)(p + i + 64)));
    a3 = _mm256_add_epi64(a3, _mm256_load_si256((const __m256i*)(p + i + 96)));
  }
  a0 = _mm256_add_epi64(_mm256_add_epi64(a0, a1), _mm256_add_epi64(a2, a3));
  alignas(32) uint64_t t[4];
  _mm256_store_si256((__m256i*)t, a0);
  return t[0] + t[1] + t[2] + t[3];
}

static void ram_bench(const std::vector<int>& order, int pcores, int ecores) {
  const size_t N = 2ull << 30;
  auto* buf = (uint8_t*)VirtualAlloc(nullptr, N, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
  if (!buf) die("VirtualAlloc 2 GiB");
  for (size_t i = 0; i < N; i += 8) *(uint64_t*)(buf + i) = 1;  // checksum must equal N/8

  printf("RAM read bandwidth, 2 GiB buffer, best of 3 (%d P-core, %d E-core)\n", pcores, ecores);
  for (int t : {1, 2, 4, 6, 8, 10, 12, 16}) {
    if (t > (int)order.size()) break;
    double best = 0;
    for (int rep = 0; rep < 3; ++rep) {
      std::vector<uint64_t> part(t);
      std::vector<std::thread> th;
      std::atomic<int> ready{0};
      std::atomic<bool> go{false};
      const size_t chunk = (N / t) & ~size_t(127);
      for (int k = 0; k < t; ++k)
        th.emplace_back([&, k] {
          SetThreadAffinityMask(GetCurrentThread(), 1ull << order[k]);
          size_t beg = k * chunk, len = (k == t - 1) ? N - beg : chunk;
          ++ready;
          while (!go.load()) _mm_pause();
          part[k] = sum_range(buf + beg, len);
        });
      while (ready.load() < t) _mm_pause();
      auto t0 = clk::now();
      go = true;
      for (auto& x : th) x.join();
      double s = secs(t0);
      uint64_t total = 0;
      for (auto v : part) total += v;
      if (total != N / 8) die("RAM checksum mismatch");
      best = std::max(best, N / s / 1e9);
    }
    const char* mix = t <= pcores ? "P only" : t <= pcores + ecores ? "P+E" : "P+E+SMT";
    printf("  %2d threads (%-7s) %8.2f GB/s\n", t, mix, best);
  }
  VirtualFree(buf, 0, MEM_RELEASE);
}

static void ssd_bench(const std::wstring& path, uint64_t fsize) {
  const size_t W = 64ull << 20;
  auto* wb = (uint8_t*)VirtualAlloc(nullptr, W, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
  if (!wb) die("VirtualAlloc write buffer");
  std::mt19937_64 rng(1);
  for (size_t i = 0; i < W; i += 8) *(uint64_t*)(wb + i) = rng();

  HANDLE h = CreateFileW(path.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_FLAG_NO_BUFFERING, nullptr);
  if (h == INVALID_HANDLE_VALUE) die("create SSD test file");
  printf("\nWriting %llu GiB test file...\n", (unsigned long long)(fsize >> 30));
  auto tw = clk::now();
  for (uint64_t off = 0; off < fsize; off += W) {
    for (size_t pg = 0; pg < W; pg += 4096) *(uint64_t*)(wb + pg) = off + pg;  // stamp every page with its offset
    DWORD wr;
    if (!WriteFile(h, wb, (DWORD)W, &wr, nullptr) || wr != W) die("WriteFile");
  }
  CloseHandle(h);
  printf("  sequential write %.2f GB/s\n", fsize / secs(tw) / 1e9);
  VirtualFree(wb, 0, MEM_RELEASE);

  HANDLE r = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                         FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
  if (r == INVALID_HANDLE_VALUE) die("open SSD test file");
  printf("SSD random read, unbuffered, overlapped\n");
  for (size_t sz : {EXPERT, size_t(64 << 10)}) {
    for (int qd : {1, 4, 16}) {
      const int total = sz >= (1 << 20) ? 600 : 4000;
      std::vector<OVERLAPPED> ov(qd);
      std::vector<uint8_t*> bufs(qd);
      std::vector<uint64_t> offs(qd);
      std::vector<bool> busy(qd, false);
      for (int i = 0; i < qd; ++i) {
        bufs[i] = (uint8_t*)VirtualAlloc(nullptr, sz, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        if (!bufs[i]) die("VirtualAlloc read buffer");
        ov[i].hEvent = CreateEventW(nullptr, TRUE, FALSE, nullptr);
      }
      std::uniform_int_distribution<uint64_t> dist(0, (fsize - sz) / 4096);
      auto issue = [&](int i) {
        uint64_t off = dist(rng) * 4096;
        HANDLE ev = ov[i].hEvent;
        ov[i] = OVERLAPPED{};
        ov[i].hEvent = ev;
        ov[i].Offset = (DWORD)off;
        ov[i].OffsetHigh = (DWORD)(off >> 32);
        offs[i] = off;
        if (!ReadFile(r, bufs[i], (DWORD)sz, nullptr, &ov[i]) && GetLastError() != ERROR_IO_PENDING) die("ReadFile");
        busy[i] = true;
      };
      auto t0 = clk::now();
      int issued = 0, done = 0;
      for (int i = 0; i < qd && issued < total; ++i, ++issued) issue(i);
      while (done < total) {
        for (int i = 0; i < qd; ++i) {
          if (!busy[i]) continue;
          DWORD got;
          if (!GetOverlappedResult(r, &ov[i], &got, TRUE) || got != sz) die("GetOverlappedResult");
          if (*(uint64_t*)bufs[i] != offs[i]) die("SSD read returned wrong data");
          busy[i] = false;
          ++done;
          if (issued < total) { issue(i); ++issued; }
        }
      }
      double s = secs(t0);
      printf("  %8.1f KiB  QD%-2d %8.2f GB/s  %8.0f IOPS  %7.3f ms/req\n", sz / 1024.0, qd, (double)sz * total / s / 1e9,
             total / s, s * 1e3 * qd / total);
      for (int i = 0; i < qd; ++i) {
        VirtualFree(bufs[i], 0, MEM_RELEASE);
        CloseHandle(ov[i].hEvent);
      }
    }
  }
  CloseHandle(r);
  if (!DeleteFileW(path.c_str())) fprintf(stderr, "warning: could not delete %ls\n", path.c_str());
}

int main(int argc, char** argv) {
  int pcores, ecores;
  auto order = cpu_order(pcores, ecores);
  ram_bench(order, pcores, ecores);
  std::wstring path = L"qbe_ssd_test.bin";
  if (argc > 1) {
    int n = MultiByteToWideChar(CP_ACP, 0, argv[1], -1, nullptr, 0);
    path.resize(n - 1);
    MultiByteToWideChar(CP_ACP, 0, argv[1], -1, path.data(), n);
  }
  uint64_t gib = argc > 2 ? strtoull(argv[2], nullptr, 10) : 8;
  ssd_bench(path, gib << 30);
  return 0;
}
