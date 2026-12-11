// P1 microbenchmark: PCIe H2D/D2H and VRAM bandwidth on the target GPU.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)

static const size_t BIG = 256ull << 20;
static const size_t EXPERT = 1773568;  // ~1.69 MiB NVFP4 expert, rounded up to 4 KiB

static cudaEvent_t ev0, ev1;

template <class F> static double gbps(size_t bytes_per_call, int reps, F f) {
  f();
  CK(cudaDeviceSynchronize());
  CK(cudaEventRecord(ev0));
  for (int i = 0; i < reps; ++i) f();
  CK(cudaEventRecord(ev1));
  CK(cudaEventSynchronize(ev1));
  float ms;
  CK(cudaEventElapsedTime(&ms, ev0, ev1));
  return (double)bytes_per_call * reps / (ms * 1e-3) / 1e9;
}

__global__ void read_kernel(const uint4* p, size_t n, unsigned long long* out) {
  unsigned long long acc = 0;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    uint4 v = p[i];
    acc += v.x ^ v.y ^ v.z ^ v.w;
  }
  if (acc == 0x123456789ull) atomicAdd(out, acc);  // keeps the loads live without a store per thread
}

static void row(const char* name, double v) { printf("%-42s %9.2f GB/s\n", name, v); }

int main() {
  cudaDeviceProp p;
  CK(cudaGetDeviceProperties(&p, 0));
  size_t freeb, totalb;
  CK(cudaMemGetInfo(&freeb, &totalb));
  printf("GPU: %s sm_%d%d, %d SMs, L2 %d MiB, bus %d-bit\n", p.name, p.major, p.minor, p.multiProcessorCount,
         p.l2CacheSize >> 20, p.memoryBusWidth);
  printf("cudaMemGetInfo free %zu / %zu MiB (WDDM: approximate)\n\n", freeb >> 20, totalb >> 20);

  CK(cudaEventCreate(&ev0));
  CK(cudaEventCreate(&ev1));
  char *d0, *d1, *hpin;
  unsigned long long* dout;
  CK(cudaMalloc(&d0, BIG));
  CK(cudaMalloc(&d1, BIG));
  CK(cudaMalloc(&dout, 8));
  CK(cudaMallocHost(&hpin, BIG));
  memset(hpin, 1, BIG);
  char* hpage = (char*)malloc(BIG);
  char* hreg = (char*)malloc(BIG);
  if (!hpage || !hreg) { fprintf(stderr, "malloc failed\n"); return 1; }
  memset(hpage, 2, BIG);
  memset(hreg, 3, BIG);
  CK(cudaHostRegister(hreg, BIG, cudaHostRegisterDefault));

  row("H2D cudaMallocHost 256 MiB", gbps(BIG, 10, [&] { CK(cudaMemcpyAsync(d0, hpin, BIG, cudaMemcpyHostToDevice)); }));
  row("D2H cudaMallocHost 256 MiB", gbps(BIG, 10, [&] { CK(cudaMemcpyAsync(hpin, d0, BIG, cudaMemcpyDeviceToHost)); }));
  row("H2D cudaHostRegister 256 MiB", gbps(BIG, 10, [&] { CK(cudaMemcpyAsync(d0, hreg, BIG, cudaMemcpyHostToDevice)); }));
  row("H2D pageable 256 MiB", gbps(BIG, 5, [&] { CK(cudaMemcpyAsync(d0, hpage, BIG, cudaMemcpyHostToDevice)); }));

  const int n = (int)(BIG / EXPERT);
  double e = gbps(EXPERT * n, 5, [&] {
    for (int i = 0; i < n; ++i) CK(cudaMemcpyAsync(d0 + i * EXPERT, hpin + i * EXPERT, EXPERT, cudaMemcpyHostToDevice));
  });
  row("H2D pinned, 1.69 MiB expert chunks", e);
  printf("%-42s %9.1f us\n", "  -> time per expert", EXPERT / (e * 1e9) * 1e6);

  row("VRAM D2D copy (read+write)", 2 * gbps(BIG, 20, [&] { CK(cudaMemcpyAsync(d1, d0, BIG, cudaMemcpyDeviceToDevice)); }));
  const int blocks = p.multiProcessorCount * 8;
  row("VRAM read kernel", gbps(BIG, 20, [&] { read_kernel<<<blocks, 256>>>((const uint4*)d0, BIG / 16, dout); }));
  CK(cudaGetLastError());

  CK(cudaHostUnregister(hreg));
  free(hreg);
  free(hpage);
  CK(cudaFreeHost(hpin));
  CK(cudaFree(d0));
  CK(cudaFree(d1));
  CK(cudaFree(dout));
  return 0;
}
