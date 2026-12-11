#pragma once
// Routed experts in three tiers: a fixed pool of VRAM slots, a pinned-RAM tier, then the checkpoint files on the SSD.
// Every SSD read lands in the RAM tier (directly DMA-able to the GPU); background threads fill it ahead of time from
// prefetch() hints. Both tiers evict the lowest use count, decayed by 0.85 per token (as Basalt's adapt-decay).
#include <cuda_runtime.h>

#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

#include "core/safetensors.h"
#include "cuda/nvfp4.cuh"

namespace qbe {

class ExpertCache {
 public:
  static constexpr int I = 512, D = 2048;
  static constexpr size_t W_BYTES = (size_t)I * D / 2, S_BYTES = (size_t)I * D / 16;  // per matrix
  static constexpr size_t SLOT_BYTES = 3 * (W_BYTES + S_BYTES);

  // vram_bytes / host_bytes: device and pinned host memory for the two tiers. max_k: most experts one ensure() call
  // asks for (a whole layer's union during batched prefill). Reads every expert's scale2 up front.
  ExpertCache(const TensorIndex& idx, int layers, int experts, size_t vram_bytes, size_t host_bytes, int max_k);
  ~ExpertCache();
  ExpertCache(const ExpertCache&) = delete;
  ExpertCache& operator=(const ExpertCache&) = delete;

  // A RAM tier size that leaves the system room: min(6 GiB, available RAM - 4 GiB), at least 512 MiB.
  static size_t default_host_bytes();

  // Makes experts ids[0..k) of `layer` resident in VRAM: slot numbers go to slots[0..k), copies are queued on s.
  // Slots and RAM entries used by the previous call may be overwritten, so the caller must have synchronized s since
  // then (prefetch() relies on the same).
  void ensure(int layer, const int* ids, int k, int* slots, cudaStream_t s);
  // Hint: (layer, expert) pairs likely needed soon, most urgent first. Background threads read the ones in neither
  // tier into the RAM tier. Never blocks; may be called while the GPU still copies from the last ensure().
  void prefetch(const std::vector<std::pair<int, int>>& want);
  // Usage profile: how often the router picked each expert, accumulated across runs. load_profile() fills VRAM with the
  // most used experts and the RAM tier with the next ones (reads them now, in parallel); save_profile() writes the
  // counts back. A missing or mismatched file just means a cold start.
  bool load_profile(const std::string& path, cudaStream_t s);
  void save_profile(const std::string& path) const;
  // True when ensure() would have to start an SSD read for this expert (in neither tier nor being read into RAM).
  bool on_ssd(int layer, int expert);
  const Nvfp4Matrix* table() const { return d_table_; }  // device [slots][3] = gate, up, down
  int slots() const { return nslots_; }
  int host_slots() const { return (int)host_.size(); }

  uint64_t hits = 0, misses = 0;  // VRAM tier
  uint64_t host_hits = 0;         // VRAM misses already in (or on their way into) the RAM tier
  double read_ms = 0;             // time ensure() spent waiting for or doing SSD reads

 private:
  struct Src {  // slot order: down_w gate_w up_w down_s gate_s up_s
    const std::string* file[6];
    uint64_t off[6];
  };
  static constexpr double DECAY = 0.99594;  // 0.85 per token of 40 layers (one tick per ensure() call)
  // Decayed use count kept as log(count) - tick * log(decay): comparable across entries, so eviction is an argmin.
  struct Lfu {
    std::vector<double> score;
    std::vector<uint64_t> last;
    void resize(size_t n) { score.assign(n, -INFINITY), last.assign(n, 0); }
    void bump(size_t i, uint64_t tick) {
      const double t = (double)tick * std::log(DECAY);
      score[i] = std::log(std::exp(score[i] + t) + 1.0) - t;
      last[i] = tick;
    }
  };
  struct HostEntry {
    int key = -1;        // layer * experts + expert
    int state = 0;       // 0 empty, 1 queued, 2 reading, 3 ready, 4 failed
    uint64_t used = 0;   // tick of the last ensure() that copied from it (its DMA may still be running)
  };

  // Slot layout into dst[SLOT_BYTES]; with parts > 1 only bytes [part, part + 1) * SLOT_BYTES / parts of it, so one
  // expert can be read as several concurrent requests (one request at a time leaves the NVMe mostly idle).
  void read_expert(int layer, int expert, uint8_t* dst, int part = 0, int parts = 1);
  bool fq_cold(int key) const { return fq_hot_.empty() || !fq_hot_[key]; }  // QBE_FAKEQ applies to it
  std::vector<uint8_t> fq_hot_;  // [layer][expert], QBE_FAKEQ_HOT
  int host_victim();  // caller holds mu_: lowest-scored entry not being read or copied from; -1 if none
  void host_drop(int i);                                  // caller holds mu_

  int layers_, experts_, nslots_, max_k_;
  std::vector<Src> src_;          // [layer][expert]
  std::vector<float> scale2_;     // [layer][expert][3] gate, up, down
  std::vector<uint32_t> usage_;   // [layer][expert] router picks, including loaded profile counts
  uint64_t tick_ = 0;
  // VRAM tier
  std::vector<int> where_;        // [layer][expert] -> slot or -1
  std::vector<int> owner_;        // slot -> key or -1
  Lfu vlfu_;
  uint8_t* d_slots_ = nullptr;
  Nvfp4Matrix* d_table_ = nullptr;
  Nvfp4Matrix* h_table_ = nullptr;  // pinned mirror
  // RAM tier (guarded by mu_ together with the job queue)
  std::vector<HostEntry> host_;
  std::vector<int> host_of_;      // [layer][expert] -> host entry or -1
  Lfu hlfu_;
  uint8_t* host_buf_ = nullptr;   // pinned [host entries][SLOT_BYTES]
  static constexpr int STAGING = 8;
  uint8_t* staging_ = nullptr;    // pinned [STAGING][SLOT_BYTES], when every host entry is busy
  std::vector<std::thread> workers_;
  std::deque<int> jobs_;          // host entries in state 1
  std::mutex mu_;
  std::condition_variable cv_;
  bool quit_ = false;
};

}  // namespace qbe
