#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include "model/expert_cache.h"

#include <cuda_fp8.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstdio>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace qbe {
namespace {

void check(cudaError_t e, const char* what) {
  if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

// Positioned read through a per-thread handle per file (reads on one synchronous handle are serialized).
void pread(const std::string& file, uint64_t off, uint64_t n, void* out) {
  thread_local std::unordered_map<std::string, HANDLE> handles;
  HANDLE& h = handles[file];
  if (!h) {
    std::wstring w(MultiByteToWideChar(CP_UTF8, 0, file.c_str(), -1, nullptr, 0), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, file.c_str(), -1, w.data(), (int)w.size());
    h = CreateFileW(w.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_RANDOM_ACCESS, nullptr);
    if (h == INVALID_HANDLE_VALUE) { h = nullptr; throw std::runtime_error("cannot open " + file); }
  }
  OVERLAPPED o{};
  o.Offset = (DWORD)off;
  o.OffsetHigh = (DWORD)(off >> 32);
  DWORD got = 0;
  if (!ReadFile(h, out, (DWORD)n, &got, &o) || got != n) throw std::runtime_error("short read from " + file);
}

// Quality study of lower-bit experts (QBE_FAKEQ, off by default): each group of 16 is re-quantized from the
// checkpoint's NVFP4 to a smaller code set, still stored as E2M1 codes + an FP8 scale so the kernels run unchanged.
// QBE_FAKEQ="m,m,...@lo-hi;..." gives the allowed magnitudes (E2M1 values, the largest must be 6) per layer range:
// "2,6" is 2-bit (codes +-1, +-3), "0,2,4,6" 3-bit uniform, "0,6" ternary. The group scale is chosen by search.
// shortcut: simulation only (no smaller storage or speed gain); a real format needs its own file and kernel.
const std::vector<std::vector<float>>& fakeq_levels() {
  static const std::vector<std::vector<float>> lv = [] {
    std::vector<std::vector<float>> r(64);
    const char* env = std::getenv("QBE_FAKEQ");
    if (!env || !*env) return r;
    std::string s(env);
    for (size_t a = 0; a < s.size();) {
      size_t b = s.find(';', a);
      if (b == std::string::npos) b = s.size();
      const std::string part = s.substr(a, b - a);
      const size_t at = part.find('@'), dash = part.find('-', at);
      if (at == std::string::npos || dash == std::string::npos) throw std::runtime_error("QBE_FAKEQ: want m,m@lo-hi");
      std::vector<float> m;
      for (size_t i = 0; i < at;) {
        size_t j = part.find(',', i);
        if (j == std::string::npos || j > at) j = at;
        m.push_back(std::stof(part.substr(i, j - i)));
        i = j + 1;
      }
      std::sort(m.begin(), m.end());
      if (m.empty() || m.back() != 6.f) throw std::runtime_error("QBE_FAKEQ: the largest magnitude must be 6");
      const int lo = std::stoi(part.substr(at + 1, dash - at - 1)), hi = std::stoi(part.substr(dash + 1));
      for (int l = std::max(0, lo); l <= hi && l < 64; ++l) r[l] = m;
      a = b + 1;
    }
    fprintf(stderr, "QBE_FAKEQ=%s (simulated lower-bit experts)\n", env);
    return r;
  }();
  return lv;
}

void fake_quant(int layer, uint8_t* slot, size_t w_bytes, size_t s_bytes) {
  const std::vector<float>& m = fakeq_levels()[layer];
  if (m.empty()) return;
  static const float mag[8] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
  static float fp8[256];
  static const bool init = [] {
    for (int i = 0; i < 256; ++i) {
      __nv_fp8_e4m3 v;
      v.__x = (__nv_fp8_storage_t)i;
      fp8[i] = (float)v;
    }
    return true;
  }();
  (void)init;
  const int nm = (int)m.size();
  int mcode[8];
  for (int i = 0; i < nm; ++i) {
    mcode[i] = (int)(std::find(mag, mag + 8, m[i]) - mag);
    if (mcode[i] == 8) throw std::runtime_error("QBE_FAKEQ: magnitudes must be E2M1 values");
  }
  for (int j = 0; j < 3; ++j) {
    uint8_t* w = slot + j * w_bytes;
    uint8_t* sc = slot + 3 * w_bytes + j * s_bytes;
#pragma omp parallel for schedule(static)  // ~0.15 s per expert on one thread
    for (int64_t g = 0; g < (int64_t)s_bytes; ++g) {
      float x[16], gmax = 0.f;
      const float s0 = fp8[sc[g]];
      for (int k = 0; k < 16; ++k) {
        const int code = (w[g * 8 + k / 2] >> (4 * (k & 1))) & 15;
        x[k] = (code & 8 ? -1.f : 1.f) * mag[code & 7] * s0;
        gmax = std::max(gmax, std::fabs(x[k]));
      }
      if (gmax == 0.f) continue;  // all-zero group: keep as is
      float best = INFINITY;
      uint8_t bs = sc[g], bq[8] = {};
      for (int f = 0; f < 10; ++f) {  // candidate scales: max level at 100%..55% of the group max (clipping)
        const __nv_fp8_e4m3 s8(gmax / 6.f * (1.f - 0.05f * f));
        const float s = (float)s8;
        if (s <= 0.f) continue;
        float err = 0.f;
        uint8_t q[8] = {};
        for (int k = 0; k < 16; ++k) {
          const float a = std::fabs(x[k]) / s;
          int i = 0;
          while (i + 1 < nm && a > 0.5f * (m[i] + m[i + 1])) ++i;
          const float d = std::fabs(x[k]) - m[i] * s;
          err += d * d;
          const int code = mcode[i] == 0 ? 0 : (x[k] < 0 ? 8 : 0) | mcode[i];
          q[k / 2] |= (uint8_t)(code << (4 * (k & 1)));
        }
        if (err < best) best = err, bs = s8.__x, std::memcpy(bq, q, 8);
      }
      sc[g] = bs;
      std::memcpy(w + g * 8, bq, 8);
    }
  }
}

}  // namespace

size_t ExpertCache::default_host_bytes() {
  MEMORYSTATUSEX m{};
  m.dwLength = sizeof(m);
  GlobalMemoryStatusEx(&m);
  const size_t keep = 4ull << 30, cap = 6ull << 30, floor = 512ull << 20;  // 6 GiB measured faster than 4 (2026-12-11)
  const size_t avail = (size_t)m.ullAvailPhys;
  return std::max(floor, std::min(cap, avail > keep ? avail - keep : 0));
}

ExpertCache::ExpertCache(const TensorIndex& idx, int layers, int experts, size_t vram_bytes, size_t host_bytes,
                         int max_k)
    : layers_(layers), experts_(experts), nslots_((int)(vram_bytes / SLOT_BYTES)), max_k_(max_k) {
  if (nslots_ < 2 * max_k) throw std::runtime_error("ExpertCache: too little VRAM for expert slots");
  if (max_k > experts) throw std::runtime_error("ExpertCache: max_k > experts");
  if (nslots_ < max_k + 8) throw std::runtime_error("ExpertCache: fewer VRAM slots than one layer's batch of experts");
  const size_t keys = (size_t)layers * experts;
  src_.resize(keys);
  scale2_.resize(keys * 3);
  for (int l = 0; l < layers; ++l)
    for (int e = 0; e < experts; ++e) {
      const std::string p = "model.language_model.layers." + std::to_string(l) + ".mlp.experts." + std::to_string(e) + ".";
      const char* proj[3] = {"down_proj", "gate_proj", "up_proj"};
      Src& sr = src_[(size_t)l * experts + e];
      for (int j = 0; j < 3; ++j) {
        const TensorInfo& w = idx.at(p + proj[j] + ".weight");
        const TensorInfo& sc = idx.at(p + proj[j] + ".weight_scale");
        if (w.dtype != "U8" || w.nbytes != W_BYTES || sc.dtype != "F8_E4M3" || sc.nbytes != S_BYTES)
          throw std::runtime_error(p + proj[j] + ": unexpected expert tensor layout");
        sr.file[j] = &w.file;
        sr.off[j] = w.offset;
        sr.file[3 + j] = &sc.file;
        sr.off[3 + j] = sc.offset;
        const TensorInfo& s2 = idx.at(p + proj[j] + ".weight_scale_2");
        float v;
        pread(s2.file, s2.offset, 4, &v);
        scale2_[((size_t)l * experts + e) * 3 + (j == 0 ? 2 : j - 1)] = v;
      }
    }

  usage_.assign(keys, 0);
  where_.assign(keys, -1);
  owner_.assign(nslots_, -1);
  vlfu_.resize(nslots_);
  check(cudaMalloc(&d_slots_, (size_t)nslots_ * SLOT_BYTES), "expert slots");
  check(cudaMalloc(&d_table_, (size_t)nslots_ * 3 * sizeof(Nvfp4Matrix)), "expert table");
  check(cudaMallocHost(&h_table_, (size_t)nslots_ * 3 * sizeof(Nvfp4Matrix)), "expert table host");
  for (int i = 0; i < nslots_; ++i) {  // slot: down_w gate_w up_w down_s gate_s up_s
    uint8_t* b = d_slots_ + (size_t)i * SLOT_BYTES;
    uint8_t* sb = b + 3 * W_BYTES;
    h_table_[i * 3 + 0] = {I, D, b + W_BYTES, sb + S_BYTES, 1.f};
    h_table_[i * 3 + 1] = {I, D, b + 2 * W_BYTES, sb + 2 * S_BYTES, 1.f};
    h_table_[i * 3 + 2] = {D, I, b, sb, 1.f};
  }
  check(cudaMemcpy(d_table_, h_table_, (size_t)nslots_ * 3 * sizeof(Nvfp4Matrix), cudaMemcpyHostToDevice), "table");

  int nhost = std::max(max_k + 32, (int)(host_bytes / SLOT_BYTES));  // a whole batch fits without staging
  // Windows pins only part of RAM (7.5 GiB failed on 16 GiB): shrink until it fits rather than fail.
  while (cudaMallocHost(&host_buf_, (size_t)nhost * SLOT_BYTES) != cudaSuccess) {
    cudaGetLastError();
    if (nhost == max_k + 32) throw std::runtime_error("expert RAM tier (pinned): out of memory");
    nhost = std::max(max_k + 32, nhost * 3 / 4);
  }
  host_.resize(nhost);
  host_of_.assign(keys, -1);
  hlfu_.resize(nhost);
  check(cudaMallocHost(&staging_, (size_t)STAGING * SLOT_BYTES), "expert staging");
  for (int t = 0; t < 4; ++t)
    workers_.emplace_back([this] {
      for (;;) {
        int i, key;
        {
          std::unique_lock<std::mutex> lk(mu_);
          cv_.wait(lk, [this] { return quit_ || !jobs_.empty(); });
          if (quit_) return;
          i = jobs_.front();
          jobs_.pop_front();
          host_[i].state = 2;
          key = host_[i].key;
        }
        bool ok = true;
        try {
          read_expert(key / experts_, key % experts_, host_buf_ + (size_t)i * SLOT_BYTES);
          if (fq_cold(key)) fake_quant(key / experts_, host_buf_ + (size_t)i * SLOT_BYTES, W_BYTES, S_BYTES);
        } catch (...) {  // ensure() reads again itself and reports the error
          ok = false;
        }
        {
          std::lock_guard<std::mutex> lk(mu_);
          host_[i].state = ok ? 3 : 4;
        }
        cv_.notify_all();
      }
    });
}

ExpertCache::~ExpertCache() {
  {
    std::lock_guard<std::mutex> lk(mu_);
    quit_ = true;
  }
  cv_.notify_all();
  for (auto& w : workers_) w.join();
  cudaFreeHost(host_buf_);
  cudaFreeHost(staging_);
  cudaFree(d_slots_);
  cudaFree(d_table_);
  cudaFreeHost(h_table_);
}

void ExpertCache::read_expert(int layer, int expert, uint8_t* st, int part, int parts) {
  const Src& sr = src_[(size_t)layer * experts_ + expert];
  auto size = [](int i) { return i < 3 ? W_BYTES : S_BYTES; };
  const uint64_t lo = SLOT_BYTES * part / parts, hi = SLOT_BYTES * (part + 1) / parts;
  uint64_t at = 0;
  for (int i = 0; i < 6;) {  // one read per run of pieces that are back to back in the file
    int j = i;
    uint64_t n = size(i);
    while (j + 1 < 6 && *sr.file[j + 1] == *sr.file[i] && sr.off[j + 1] == sr.off[j] + size(j)) n += size(++j);
    const uint64_t a = std::max(at, lo), b = std::min(at + n, hi);
    if (a < b) pread(*sr.file[i], sr.off[i] + (a - at), b - a, st + a);
    at += n;
    i = j + 1;
  }
}

int ExpertCache::host_victim() {
  int best = -1;
  for (int i = 0; i < (int)host_.size(); ++i) {
    const HostEntry& h = host_[i];
    if (h.state == 1 || h.state == 2 || (h.used == tick_ && h.key >= 0)) continue;
    if (h.state == 0) return i;
    if (best < 0 || hlfu_.score[i] < hlfu_.score[best]) best = i;
  }
  return best;
}

void ExpertCache::host_drop(int i) {
  if (host_[i].key >= 0) host_of_[host_[i].key] = -1;
  host_[i] = HostEntry{};
  hlfu_.score[i] = -INFINITY;
}

void ExpertCache::prefetch(const std::vector<std::pair<int, int>>& want) {
  {
    std::lock_guard<std::mutex> lk(mu_);
    for (int i : jobs_) host_drop(i);  // queued but not started: older hints are stale by now
    jobs_.clear();
    for (auto [layer, e] : want) {
      if (layer < 0 || layer >= layers_ || e < 0 || e >= experts_) continue;
      const int key = layer * experts_ + e;
      if (where_[key] >= 0 || host_of_[key] >= 0) continue;
      const int i = host_victim();
      if (i < 0) break;  // everything is in flight
      host_drop(i);
      host_[i].key = key;
      host_[i].state = 1;
      host_of_[key] = i;
      hlfu_.bump(i, tick_);
      jobs_.push_back(i);
    }
  }
  cv_.notify_all();
}

bool ExpertCache::on_ssd(int layer, int expert) {
  const int key = layer * experts_ + expert;
  if (where_[key] >= 0) return false;
  std::lock_guard<std::mutex> lk(mu_);
  const int i = host_of_[key];
  return i < 0 || host_[i].state == 1 || host_[i].state == 4;
}

void ExpertCache::ensure(int layer, const int* ids, int k, int* slots, cudaStream_t s) {
  if (k > max_k_) throw std::runtime_error("ExpertCache: k > max_k");
  ++tick_;
  std::vector<int> miss_j(k);
  int nm = 0;
  for (int j = 0; j < k; ++j) {
    if (ids[j] < 0 || ids[j] >= experts_) throw std::runtime_error("ExpertCache: expert id out of range");
    const int key = layer * experts_ + ids[j];
    ++usage_[key];
    if (where_[key] >= 0) {
      slots[j] = where_[key];
      vlfu_.bump(slots[j], tick_);
      ++hits;
    } else {
      miss_j[nm++] = j;
      slots[j] = -1;
    }
  }
  if (!nm) return;
  misses += nm;
  for (int m = 0; m < nm; ++m) {  // VRAM victims: lowest decayed score among slots not used by this call
    int best = -1;
    for (int i = 0; i < nslots_; ++i)
      if (vlfu_.last[i] != tick_ && (best < 0 || vlfu_.score[i] < vlfu_.score[best])) best = i;
    vlfu_.score[best] = -INFINITY;
    if (owner_[best] >= 0) where_[owner_[best]] = -1;
    const int key = layer * experts_ + ids[miss_j[m]];
    owner_[best] = key;
    where_[key] = best;
    vlfu_.bump(best, tick_);
    slots[miss_j[m]] = best;
  }

  // Source of each miss: a ready RAM entry, one being read (wait), or an SSD read of our own into a RAM entry.
  const auto t0 = std::chrono::steady_clock::now();
  std::vector<const uint8_t*> src(nm);
  std::vector<int> own(nm), own_entry(nm);
  int n_own = 0, n_staged = 0;
  {
    std::unique_lock<std::mutex> lk(mu_);
    for (int m = 0; m < nm; ++m) {
      const int key = layer * experts_ + ids[miss_j[m]];
      int i = host_of_[key];
      if (i >= 0 && host_[i].state == 1) {  // queued, not started: read it ourselves below
        jobs_.erase(std::find(jobs_.begin(), jobs_.end(), i));
        host_[i].state = 2;
      } else if (i >= 0) {
        cv_.wait(lk, [&] { return host_[i].state >= 3; });
        if (host_[i].state == 3) {
          src[m] = host_buf_ + (size_t)i * SLOT_BYTES;
          host_[i].used = tick_;
          hlfu_.bump(i, tick_);
          ++host_hits;
          continue;
        }
        host_drop(i);
        i = -1;
      }
      if (i < 0 && (i = host_victim()) >= 0) {
        host_drop(i);
        host_[i].key = key;
        host_[i].state = 2;
        host_of_[key] = i;
      }
      if (i >= 0) {
        host_[i].used = tick_;
        hlfu_.bump(i, tick_);
      }
      if (i < 0 && n_staged == STAGING) throw std::runtime_error("ExpertCache: RAM tier entries all busy");
      src[m] = i >= 0 ? host_buf_ + (size_t)i * SLOT_BYTES : staging_ + (size_t)(n_staged++) * SLOT_BYTES;
      own[n_own] = m;
      own_entry[n_own++] = i;
    }
  }
  std::exception_ptr err;
  static const int PARTS = std::max(1, std::getenv("QBE_READ_PARTS") ? std::atoi(std::getenv("QBE_READ_PARTS")) : 16);  // ~105 KiB requests: measured best of 1/8/16/32
#pragma omp parallel for schedule(dynamic, 1)
  for (int p = 0; p < n_own * PARTS; ++p) {
    const int o = p / PARTS;
    try {
      read_expert(layer, ids[miss_j[own[o]]], const_cast<uint8_t*>(src[own[o]]), p % PARTS, PARTS);
    } catch (...) {
#pragma omp critical
      err = std::current_exception();
    }
  }
  {
    std::lock_guard<std::mutex> lk(mu_);
    for (int o = 0; o < n_own; ++o)
      if (own_entry[o] >= 0) {
        if (err) host_drop(own_entry[o]);
        else host_[own_entry[o]].state = 3;
      }
  }
  cv_.notify_all();
  if (err) std::rethrow_exception(err);
  if (!fakeq_levels()[layer].empty()) {  // fake_quant runs its own parallel loop
    for (int o = 0; o < n_own; ++o)
      if (fq_cold(layer * experts_ + ids[miss_j[own[o]]])) fake_quant(layer, const_cast<uint8_t*>(src[own[o]]), W_BYTES, S_BYTES);
  }
  read_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  for (int m = 0; m < nm; ++m) {
    const int slot = slots[miss_j[m]];
    const float* s2 = &scale2_[((size_t)layer * experts_ + ids[miss_j[m]]) * 3];
    for (int j = 0; j < 3; ++j) h_table_[slot * 3 + j].scale2 = s2[j];
    check(cudaMemcpyAsync(d_slots_ + (size_t)slot * SLOT_BYTES, src[m], SLOT_BYTES, cudaMemcpyHostToDevice, s),
          "expert upload");
    check(cudaMemcpyAsync(d_table_ + slot * 3, h_table_ + slot * 3, 3 * sizeof(Nvfp4Matrix), cudaMemcpyHostToDevice, s),
          "expert table upload");
  }
}

void ExpertCache::save_profile(const std::string& path) const {
  const std::string tmp = path + ".tmp";
  FILE* f = std::fopen(tmp.c_str(), "wb");
  if (!f) return;  // a profile is an optimization; never fail the run over it
  const uint32_t hdr[3] = {0x50454251u /* "QBEP" */, (uint32_t)layers_, (uint32_t)experts_};
  const bool ok = std::fwrite(hdr, 4, 3, f) == 3 && std::fwrite(usage_.data(), 4, usage_.size(), f) == usage_.size();
  std::fclose(f);
  if (ok) MoveFileExA(tmp.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING);  // never leave a torn profile
}

bool ExpertCache::load_profile(const std::string& path, cudaStream_t s) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) return false;
  uint32_t hdr[3];
  std::vector<uint32_t> c(usage_.size(), 0);
  // Runs with and without the MTP layer share the file: read the layers both have.
  bool ok = std::fread(hdr, 4, 3, f) == 3 && hdr[0] == 0x50454251u && hdr[2] == (uint32_t)experts_;
  const size_t n = ok ? (size_t)std::min<uint32_t>(hdr[1], (uint32_t)layers_) * experts_ : 0;
  ok = ok && std::fread(c.data(), 4, n, f) == n;
  std::fclose(f);
  if (!ok) return false;
  usage_ = c;
  // QBE_FAKEQ_HOT=f: the fraction f of each layer's experts this profile uses most keep NVFP4 under QBE_FAKEQ.
  if (const char* hot = std::getenv("QBE_FAKEQ_HOT")) {
    const int keep = (int)(std::atof(hot) * experts_);
    fq_hot_.assign(c.size(), 0);
    for (int l = 0; l < layers_; ++l) {
      std::vector<int> e(experts_);
      std::iota(e.begin(), e.end(), 0);
      std::stable_sort(e.begin(), e.end(), [&](int a, int b) { return c[l * experts_ + a] > c[l * experts_ + b]; });
      for (int i = 0; i < keep; ++i) fq_hot_[l * experts_ + e[i]] = 1;
    }
    fprintf(stderr, "QBE_FAKEQ_HOT=%s: %d experts per layer keep NVFP4\n", hot, keep);
  }
  std::vector<int> order(c.size());
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return c[a] > c[b]; });
  const uint32_t top = std::max<uint32_t>(1, c[order[0]]);
  // Starting scores: up to ~8 uses' worth for the most used expert, so live routing soon takes over.
  auto start_score = [&](uint32_t n) { return std::log(8.0 * n / top + 1e-9); };
  const int nv = std::min<int>(nslots_, (int)std::count_if(c.begin(), c.end(), [](uint32_t x) { return x > 0; }));
  const int nh = std::min<int>((int)host_.size(), std::max(0, (int)c.size() - nv));
  std::lock_guard<std::mutex> lk(mu_);
  auto read_all = [&](int n, int first) {  // order[first..first+n) into host_buf_[0..n), in parallel
    std::exception_ptr err;
#pragma omp parallel for schedule(dynamic, 4)
    for (int i = 0; i < n; ++i) {
      try {
        read_expert(order[first + i] / experts_, order[first + i] % experts_, host_buf_ + (size_t)i * SLOT_BYTES);
        if (fq_cold(order[first + i])) fake_quant(order[first + i] / experts_, host_buf_ + (size_t)i * SLOT_BYTES, W_BYTES, S_BYTES);
      } catch (...) {
#pragma omp critical
        err = std::current_exception();
      }
    }
    if (err) std::rethrow_exception(err);
  };
  // VRAM first, bounced through the RAM tier's buffers in chunks of its size; then the RAM tier itself.
  for (int at = 0; at < nv; at += (int)host_.size()) {
    const int n = std::min<int>((int)host_.size(), nv - at);
    read_all(n, at);
    for (int i = 0; i < n; ++i) {
      const int key = order[at + i], slot = at + i;
      where_[key] = slot;
      owner_[slot] = key;
      vlfu_.score[slot] = start_score(c[key]);
      const float* s2 = &scale2_[(size_t)key * 3];
      for (int j = 0; j < 3; ++j) h_table_[slot * 3 + j].scale2 = s2[j];
      check(cudaMemcpyAsync(d_slots_ + (size_t)slot * SLOT_BYTES, host_buf_ + (size_t)i * SLOT_BYTES, SLOT_BYTES,
                            cudaMemcpyHostToDevice, s), "preload upload");
    }
    check(cudaMemcpyAsync(d_table_, h_table_, (size_t)nslots_ * 3 * sizeof(Nvfp4Matrix), cudaMemcpyHostToDevice, s),
          "preload table");
    check(cudaStreamSynchronize(s), "preload");
  }
  int got = 0;
  for (int i = nv; i < nv + nh && c[order[i]] > 0; ++i) ++got;
  read_all(got, nv);
  for (int i = 0; i < (int)host_.size(); ++i) {
    host_[i] = HostEntry{};
    hlfu_.score[i] = -INFINITY;
    if (i < got) {
      const int key = order[nv + i];
      host_[i].key = key;
      host_[i].state = 3;
      host_of_[key] = i;
      hlfu_.score[i] = start_score(c[key]);
    }
  }
  return true;
}

}  // namespace qbe
