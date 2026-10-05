# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

cmake_minimum_required(VERSION 3.21 FATAL_ERROR)

project(mixed_workload_dvfs_screening LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(CUDAToolkit REQUIRED)

add_executable(mixed_operator_profiler src/mixed_operator_profiler.cu)
target_link_libraries(
  mixed_operator_profiler
  PRIVATE
    CUDA::cublas
    CUDA::cudart
    CUDA::cusparse
    CUDA::nvml
)
target_compile_options(
  mixed_operator_profiler
  PRIVATE
    $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--std=c++20>
)
