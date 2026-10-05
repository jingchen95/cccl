# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

cmake_minimum_required(VERSION 3.21 FATAL_ERROR)

project(lu_qr_dvfs_screening LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(CUDAToolkit REQUIRED)

add_executable(lu_qr_task_profiler src/task_profiler.cu)
target_link_libraries(
  lu_qr_task_profiler
  PRIVATE
    CUDA::cublas
    CUDA::cudart
    CUDA::cusolver
    CUDA::nvml
)
target_compile_options(
  lu_qr_task_profiler
  PRIVATE
    $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--std=c++20>
)

add_executable(lu_qr_graph_capture_smoke test/graph_capture_smoke.cu)
target_link_libraries(
  lu_qr_graph_capture_smoke
  PRIVATE
    CUDA::cublas
    CUDA::cudart
    CUDA::cusolver
)
target_compile_options(
  lu_qr_graph_capture_smoke
  PRIVATE
    $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--std=c++20>
)
