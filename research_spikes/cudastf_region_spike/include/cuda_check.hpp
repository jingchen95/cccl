//===----------------------------------------------------------------------===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#pragma once

#include <cuda_runtime_api.h>

#include <sstream>
#include <stdexcept>
#include <string>

namespace cudastf_region_spike
{
inline void cuda_check(cudaError_t status, const char* expression, const char* file, int line)
{
  if (status == cudaSuccess)
  {
    return;
  }

  std::ostringstream message;
  message << file << ':' << line << ": " << expression << " failed: " << cudaGetErrorName(status) << " ("
          << cudaGetErrorString(status) << ')';
  throw std::runtime_error(message.str());
}
} // namespace cudastf_region_spike

#define CUDA_CHECK(expression) ::cudastf_region_spike::cuda_check((expression), #expression, __FILE__, __LINE__)
