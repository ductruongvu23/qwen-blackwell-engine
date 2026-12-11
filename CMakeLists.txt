cmake_minimum_required(VERSION 3.24)
project(qwen_blackwell_engine LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_ARCHITECTURES 120f)  # f: sm_120 family features (hardware FP4 convert)

add_library(qbe_core STATIC src/core/safetensors.cpp src/cuda/q6.cu src/cuda/nvfp4.cu src/cuda/ops.cu src/model/decoder_layer.cu
            src/model/expert_cache.cpp src/model/mtp_experts.cpp)
target_include_directories(qbe_core PUBLIC src)
find_package(CUDAToolkit REQUIRED)
target_link_libraries(qbe_core PUBLIC CUDA::cudart)
set_source_files_properties(src/model/expert_cache.cpp src/model/mtp_experts.cpp PROPERTIES COMPILE_OPTIONS "/openmp")

add_executable(q6_check tests/integration/q6_check.cu)
target_link_libraries(q6_check PRIVATE qbe_core)

add_executable(gemv_check tests/integration/gemv_check.cu)
target_link_libraries(gemv_check PRIVATE qbe_core)

add_executable(layer_check tests/integration/layer_check.cu)
target_link_libraries(layer_check PRIVATE qbe_core)

add_executable(model_check tests/integration/model_check.cu)
target_link_libraries(model_check PRIVATE qbe_core)

add_executable(qbe_run tools/run/qbe_run.cu)
target_link_libraries(qbe_run PRIVATE qbe_core)

add_executable(ssd_bench tests/integration/ssd_bench.cpp)
target_link_libraries(ssd_bench PRIVATE qbe_core)
