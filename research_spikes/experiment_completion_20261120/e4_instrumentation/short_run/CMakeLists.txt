# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
cmake_minimum_required(VERSION 3.21)
project(e4_phase_probe LANGUAGES CXX CUDA)
find_package(CUDAToolkit REQUIRED)

set(CCCL_SOURCE_DIR "" CACHE PATH "CCCL checkout for the E4 executors")
set(E4_QR_HEADER_OVERLAY "" CACHE PATH "Optional matching graph header overlay for QR")
if(NOT EXISTS "${CCCL_SOURCE_DIR}/cudax/include/cuda/experimental/stf.cuh")
  message(FATAL_ERROR "Pass -DCCCL_SOURCE_DIR=/path/to/a/CCCL/checkout")
endif()

add_executable(qr_phase_probe ../src/planned_cholesky.cu)
add_executable(gcn_phase_probe ../src_stream/planned_gcn_stf.cu)
foreach(target IN ITEMS qr_phase_probe gcn_phase_probe)
  set_target_properties(${target} PROPERTIES CUDA_ARCHITECTURES 80-real CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
  target_include_directories(${target} PRIVATE
    "${CCCL_SOURCE_DIR}/cudax/include" "${CCCL_SOURCE_DIR}/libcudacxx/include"
    "${CCCL_SOURCE_DIR}/cub" "${CCCL_SOURCE_DIR}/thrust")
  target_compile_options(${target} PRIVATE --expt-relaxed-constexpr --extended-lambda)
  target_link_libraries(${target} PRIVATE CUDA::cuda_driver CUDA::cublas CUDA::cudart CUDA::nvml)
endforeach()
if(E4_QR_HEADER_OVERLAY)
  target_include_directories(qr_phase_probe BEFORE PRIVATE "${E4_QR_HEADER_OVERLAY}")
endif()
target_include_directories(qr_phase_probe PRIVATE "${CCCL_SOURCE_DIR}/research_spikes/cudastf_region_planner/test")
target_link_libraries(qr_phase_probe PRIVATE CUDA::cusolver)
target_link_libraries(gcn_phase_probe PRIVATE CUDA::cusparse)
