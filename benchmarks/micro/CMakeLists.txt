cmake_minimum_required(VERSION 3.24)
project(qbe_micro LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_ARCHITECTURES 120)

add_executable(pcie_bench pcie_bench.cu)
add_executable(host_bench host_bench.cpp)
target_compile_options(host_bench PRIVATE /O2 /arch:AVX2)
