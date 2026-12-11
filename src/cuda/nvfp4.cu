#include <stdexcept>
#include <string>

#include "cuda/nvfp4.cuh"

namespace qbe {
namespace {

constexpr int WARPS = 8;

// One warp per output row.
__global__ void gemv_kernel(Nvfp4Matrix m, const float* __restrict__ x, float* __restrict__ y) {
  const int64_t row = (int64_t)blockIdx.x * WARPS + threadIdx.x / 32;
  if (row >= m.rows) return;
  const float acc = nvfp4_row_dot(m, row, x);
  if ((threadIdx.x & 31) == 0) y[row] = acc * m.scale2;
}

}  // namespace

void nvfp4_gemv(const Nvfp4Matrix& m, const float* x, float* y, cudaStream_t s) {
  if (m.rows <= 0 || m.cols <= 0 || m.cols % 16) throw std::runtime_error("nvfp4: cols must be a multiple of 16");
  gemv_kernel<<<(unsigned)((m.rows + WARPS - 1) / WARPS), WARPS * 32, 0, s>>>(m, x, y);
  const cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) throw std::runtime_error(std::string("nvfp4 gemv launch: ") + cudaGetErrorString(e));
}

}  // namespace qbe
