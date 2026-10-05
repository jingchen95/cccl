# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

cmake_minimum_required(VERSION 3.21 FATAL_ERROR)

project(cudastf_region_spike LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

get_filename_component(_default_cccl_source_dir "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE)
set(CCCL_SOURCE_DIR "${_default_cccl_source_dir}" CACHE PATH "Path to the audited CCCL checkout")

if (NOT EXISTS "${CCCL_SOURCE_DIR}/cudax/include/cuda/experimental/stf.cuh")
  message(FATAL_ERROR "CCCL_SOURCE_DIR does not point to a CCCL checkout: ${CCCL_SOURCE_DIR}")
endif()

# Configure only the header targets needed by this standalone spike.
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

add_library(cudastf_region_spike_common INTERFACE)
target_include_directories(cudastf_region_spike_common INTERFACE "${CMAKE_CURRENT_LIST_DIR}/include")
target_link_libraries(
  cudastf_region_spike_common
  INTERFACE
    CCCL::CCCL
    CCCL::cudax
    CUDA::cuda_driver
    CUDA::cudart
)
target_compile_options(
  cudastf_region_spike_common
  INTERFACE
    $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--std=c++20>
    $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--expt-relaxed-constexpr>
    $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--extended-lambda>
)

add_executable(system_probe src/system_probe.cpp)
target_link_libraries(system_probe PRIVATE cudastf_region_spike_common)

foreach(spike IN ITEMS
    s1_graph_visibility
    s2_task_graph_mapping
    s3_region_materialization
    s4_placement_variants)
  add_executable(${spike} "src/${spike}.cu")
  target_link_libraries(${spike} PRIVATE cudastf_region_spike_common)
endforeach()
