# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

cmake_minimum_required(VERSION 3.21 FATAL_ERROR)

project(cudastf_cholesky_phase3b LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

get_filename_component(_default_cccl_source_dir "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE)
set(CCCL_SOURCE_DIR "${_default_cccl_source_dir}" CACHE PATH "Path to the CCCL checkout")

if (NOT EXISTS "${CCCL_SOURCE_DIR}/cudax/include/cuda/experimental/stf.cuh")
  message(FATAL_ERROR "CCCL_SOURCE_DIR does not point to a CCCL checkout: ${CCCL_SOURCE_DIR}")
endif()

set(CCCL_ENABLE_UNSTABLE ON CACHE BOOL "" FORCE)
set(CCCL_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
set(CCCL_ENABLE_EXAMPLES OFF CACHE BOOL "" FORCE)
set(CCCL_ENABLE_BENCHMARKS OFF CACHE BOOL "" FORCE)
set(cudax_ENABLE_HEADER_TESTING OFF CACHE BOOL "" FORCE)
set(cudax_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
set(cudax_ENABLE_EXAMPLES OFF CACHE BOOL "" FORCE)
set(cudax_ENABLE_CUFILE OFF CACHE BOOL "" FORCE)

add_subdirectory("${CCCL_SOURCE_DIR}" "${CMAKE_BINARY_DIR}/cccl" EXCLUDE_FROM_ALL)
find_package(CUDAToolkit REQUIRED)

add_executable(cholesky_graph_capture_smoke test/cholesky_graph_capture_smoke.cu)
target_link_libraries(
  cholesky_graph_capture_smoke
  PRIVATE
    CUDA::cublas
    CUDA::cusolver
    CUDA::cudart
)
target_compile_options(
  cholesky_graph_capture_smoke
  PRIVATE
    $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--std=c++20>
)

add_executable(planned_cholesky src/planned_cholesky.cu)
target_include_directories(
  planned_cholesky
  PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../cudastf_region_planner/test"
)
target_link_libraries(
  planned_cholesky
  PRIVATE
    CCCL::CCCL
    CCCL::cudax
    CUDA::cublas
    CUDA::cuda_driver
    CUDA::cudart
    CUDA::cusolver
    CUDA::nvml
)
target_compile_options(
  planned_cholesky
  PRIVATE
    $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--std=c++20>
    $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--expt-relaxed-constexpr>
    $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--extended-lambda>
)

add_executable(cholesky_task_profiler src/task_profiler.cu)
target_link_libraries(
  cholesky_task_profiler
  PRIVATE
    CUDA::cublas
    CUDA::cudart
    CUDA::cusolver
    CUDA::nvml
)
target_compile_options(
  cholesky_task_profiler
  PRIVATE
    $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--std=c++20>
)

add_executable(cholesky_transfer_profiler src/transfer_profiler.cu)
target_link_libraries(
  cholesky_transfer_profiler
  PRIVATE
    CUDA::cudart
    CUDA::nvml
)
target_compile_options(
  cholesky_transfer_profiler
  PRIVATE
    $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--std=c++20>
)

add_executable(cholesky_p2p_audit src/p2p_audit.cu)
target_link_libraries(
  cholesky_p2p_audit
  PRIVATE
    CUDA::cudart
)
target_compile_options(
  cholesky_p2p_audit
  PRIVATE
    $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--std=c++20>
)

add_library(
  phase3a_plan_oracle_phase3b
  STATIC
    "${CMAKE_CURRENT_LIST_DIR}/../cudastf_region_planner/oracle/plan_oracle.cpp"
)
target_include_directories(
  phase3a_plan_oracle_phase3b
  PUBLIC
    "${CMAKE_CURRENT_LIST_DIR}/../cudastf_region_planner/oracle"
)
target_compile_features(phase3a_plan_oracle_phase3b PUBLIC cxx_std_20)

add_executable(phase3b_plan_evaluator src/phase3b_plan_evaluator.cpp)
target_link_libraries(phase3b_plan_evaluator PRIVATE phase3a_plan_oracle_phase3b)
