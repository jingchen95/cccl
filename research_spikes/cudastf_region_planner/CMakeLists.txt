# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

cmake_minimum_required(VERSION 3.21 FATAL_ERROR)

project(cudastf_region_planner LANGUAGES CXX CUDA)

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

add_executable(region_planner_validation test/region_planner_validation.cu)
add_executable(native_multidevice_graph_control test/native_multidevice_graph_control.cu)
add_library(phase3a_plan_oracle STATIC oracle/plan_oracle.cpp)
target_include_directories(phase3a_plan_oracle PUBLIC "${CMAKE_CURRENT_LIST_DIR}/oracle")
target_compile_features(phase3a_plan_oracle PUBLIC cxx_std_20)

add_executable(phase3a_oracle_validation test/phase3a_oracle_validation.cpp)
target_link_libraries(phase3a_oracle_validation PRIVATE phase3a_plan_oracle)

add_executable(phase3a_logical_dag_adapter_validation test/phase3a_logical_dag_adapter_validation.cu)
target_link_libraries(
  phase3a_logical_dag_adapter_validation
  PRIVATE
    phase3a_plan_oracle
    CCCL::CCCL
    CCCL::cudax
    CUDA::cuda_driver
    CUDA::cudart
)
target_link_libraries(
  region_planner_validation
  PRIVATE
    CCCL::CCCL
    CCCL::cudax
    CUDA::cuda_driver
    CUDA::cudart
    CUDA::nvml
)
target_link_libraries(native_multidevice_graph_control PRIVATE CUDA::cudart)
target_compile_options(
  region_planner_validation
  PRIVATE
    $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--std=c++20>
    $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--expt-relaxed-constexpr>
    $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--extended-lambda>
)
target_compile_options(
  phase3a_logical_dag_adapter_validation
  PRIVATE
    $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--std=c++20>
    $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--expt-relaxed-constexpr>
)
