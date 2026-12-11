#pragma once
#include <cuda_runtime.h>

#include <cstddef>
#include <stdexcept>
#include <string>

namespace qbe {

// One cudaMalloc carved by a bump pointer: many small cudaMallocs waste VRAM to WDDM page rounding.
class DeviceArena {
 public:
  explicit DeviceArena(size_t capacity) : cap_(capacity) {
    if (cudaMalloc(&base_, cap_) != cudaSuccess) throw std::runtime_error("DeviceArena: cudaMalloc " + std::to_string(cap_));
  }
  ~DeviceArena() { cudaFree(base_); }
  DeviceArena(const DeviceArena&) = delete;
  DeviceArena& operator=(const DeviceArena&) = delete;

  void* alloc(size_t bytes, size_t align = 256) {
    size_t at = (used_ + align - 1) / align * align;
    if (at + bytes > cap_) throw std::runtime_error("DeviceArena: out of space");
    used_ = at + bytes;
    return static_cast<char*>(base_) + at;
  }
  size_t used() const { return used_; }
  size_t capacity() const { return cap_; }

 private:
  void* base_ = nullptr;
  size_t cap_ = 0, used_ = 0;
};

}  // namespace qbe
