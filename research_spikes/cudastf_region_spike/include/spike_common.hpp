//===----------------------------------------------------------------------===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#pragma once

#include "cuda_check.hpp"

#include <cuda/experimental/stf.cuh>
#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <stdexcept>
#include <string>

namespace cudastf_region_spike
{
namespace stf = cuda::experimental::stf;

inline constexpr std::size_t element_count = 256;

struct host_workload
{
  std::array<int, element_count> x{};
  std::array<int, element_count> y{};
  std::array<int, element_count> z{};
  std::array<int, element_count> output{};
};

static __global__ void t1_kernel(int* x, std::size_t count)
{
  const std::size_t index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < count)
  {
    x[index] = static_cast<int>(index) + 1;
  }
}

static __global__ void t2_kernel(const int* x, int* y, std::size_t count)
{
  const std::size_t index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < count)
  {
    y[index] = 2 * x[index] + 3;
  }
}

static __global__ void t3_kernel(const int* x, int* z, std::size_t count)
{
  const std::size_t index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < count)
  {
    z[index] = x[index] * x[index];
  }
}

static __global__ void t4_kernel(const int* y, const int* z, int* output, std::size_t count)
{
  const std::size_t index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < count)
  {
    output[index] = y[index] + z[index];
  }
}

inline dim3 grid_size(std::size_t count)
{
  constexpr unsigned int block_size = 128;
  return dim3(static_cast<unsigned int>((count + block_size - 1) / block_size));
}

template <typename Context, typename X>
void submit_t1(Context& ctx, stf::exec_place place, X& x, int* construction_device = nullptr)
{
  auto task = ctx.task(place, x.write());
  task.set_symbol("T1");
  task->*[construction_device](cudaStream_t stream, auto x_view) {
    if (construction_device != nullptr)
    {
      CUDA_CHECK(cudaGetDevice(construction_device));
    }
    t1_kernel<<<grid_size(element_count), 128, 0, stream>>>(x_view.data_handle(), element_count);
    CUDA_CHECK(cudaPeekAtLastError());
  };
}

template <typename Context, typename X, typename Y>
void submit_t2(Context& ctx, stf::exec_place place, X& x, Y& y, int* construction_device = nullptr)
{
  auto task = ctx.task(place, x.read(), y.write());
  task.set_symbol("T2");
  task->*[construction_device](cudaStream_t stream, auto x_view, auto y_view) {
    if (construction_device != nullptr)
    {
      CUDA_CHECK(cudaGetDevice(construction_device));
    }
    t2_kernel<<<grid_size(element_count), 128, 0, stream>>>(
      x_view.data_handle(), y_view.data_handle(), element_count);
    CUDA_CHECK(cudaPeekAtLastError());
  };
}

template <typename Context, typename X, typename Z>
void submit_t3(Context& ctx, stf::exec_place place, X& x, Z& z, int* construction_device = nullptr)
{
  auto task = ctx.task(place, x.read(), z.write());
  task.set_symbol("T3");
  task->*[construction_device](cudaStream_t stream, auto x_view, auto z_view) {
    if (construction_device != nullptr)
    {
      CUDA_CHECK(cudaGetDevice(construction_device));
    }
    t3_kernel<<<grid_size(element_count), 128, 0, stream>>>(
      x_view.data_handle(), z_view.data_handle(), element_count);
    CUDA_CHECK(cudaPeekAtLastError());
  };
}

template <typename Context, typename Y, typename Z, typename Output>
void submit_t4(
  Context& ctx,
  stf::exec_place place,
  Y& y,
  Z& z,
  Output& output,
  int* construction_device = nullptr)
{
  auto task = ctx.task(place, y.read(), z.read(), output.write());
  task.set_symbol("T4");
  task->*[construction_device](cudaStream_t stream, auto y_view, auto z_view, auto output_view) {
    if (construction_device != nullptr)
    {
      CUDA_CHECK(cudaGetDevice(construction_device));
    }
    t4_kernel<<<grid_size(element_count), 128, 0, stream>>>(
      y_view.data_handle(), z_view.data_handle(), output_view.data_handle(), element_count);
    CUDA_CHECK(cudaPeekAtLastError());
  };
}

inline void verify_output(const host_workload& workload)
{
  for (std::size_t index = 0; index < element_count; ++index)
  {
    const int x        = static_cast<int>(index) + 1;
    const int expected = x * x + 2 * x + 3;
    if (workload.output[index] != expected)
    {
      throw std::runtime_error(
        "numerical verification failed at index " + std::to_string(index) + ": got "
        + std::to_string(workload.output[index]) + ", expected " + std::to_string(expected));
    }
  }
}

} // namespace cudastf_region_spike
