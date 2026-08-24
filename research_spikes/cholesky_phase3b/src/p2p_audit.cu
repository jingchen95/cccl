//===----------------------------------------------------------------------===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
void check_cuda(const cudaError_t status, const char* const expression)
{
  if (status != cudaSuccess)
  {
    throw std::runtime_error(std::string(expression) + ": " + cudaGetErrorString(status));
  }
}

#define PHASE3B_P2P_CUDA_CHECK(call) check_cuda((call), #call)

struct options
{
  std::filesystem::path output;
  std::size_t bytes = 8 * 1024 * 1024;
};

options parse_options(const int argc, char** argv)
{
  options result;
  for (int index = 1; index < argc; ++index)
  {
    const std::string argument = argv[index];
    if (argument == "--output" && index + 1 < argc)
    {
      result.output = argv[++index];
    }
    else if (argument == "--bytes" && index + 1 < argc)
    {
      result.bytes = std::stoull(argv[++index]);
    }
    else
    {
      throw std::invalid_argument("unknown or incomplete argument: " + argument);
    }
  }
  if (result.output.empty() || result.bytes == 0 || result.bytes % sizeof(std::uint32_t) != 0)
  {
    throw std::invalid_argument("--output is required and --bytes must be a positive multiple of four");
  }
  return result;
}

std::string cuda_uuid(const cudaUUID_t& uuid)
{
  std::ostringstream result;
  result << std::hex << std::setfill('0');
  for (const char byte : uuid.bytes)
  {
    result << std::setw(2) << static_cast<unsigned int>(static_cast<unsigned char>(byte));
  }
  return result.str();
}

std::uint32_t source_pattern(const std::size_t index, const int source, const int destination)
{
  return static_cast<std::uint32_t>(
    0x9e3779b9U ^ static_cast<std::uint32_t>(index * 2654435761ULL)
    ^ static_cast<std::uint32_t>((source + 1) * 0x1020304U)
    ^ static_cast<std::uint32_t>((destination + 1) * 0x01020408U));
}

std::uint32_t destination_pattern(const std::size_t index)
{
  return static_cast<std::uint32_t>(0xa5a5a5a5U ^ static_cast<std::uint32_t>(index * 2246822519ULL));
}

struct device_allocation
{
  int device = -1;
  void* pointer = nullptr;

  ~device_allocation()
  {
    if (pointer != nullptr)
    {
      static_cast<void>(cudaSetDevice(device));
      static_cast<void>(cudaFree(pointer));
    }
  }
};

struct stream_owner
{
  int device = -1;
  cudaStream_t stream = nullptr;

  ~stream_owner()
  {
    if (stream != nullptr)
    {
      static_cast<void>(cudaSetDevice(device));
      static_cast<void>(cudaStreamDestroy(stream));
    }
  }
};

struct pair_result
{
  int source = -1;
  int destination = -1;
  int can_access = 0;
  cudaError_t enable_status = cudaSuccess;
  cudaError_t copy_status = cudaSuccess;
  cudaError_t synchronize_status = cudaSuccess;
  std::size_t mismatch_count = 0;
  std::size_t first_mismatch = 0;
};

pair_result verify_pair(
  const int source,
  const int destination,
  const std::size_t bytes,
  const std::vector<std::uint32_t>& destination_initial)
{
  pair_result result;
  result.source      = source;
  result.destination = destination;
  PHASE3B_P2P_CUDA_CHECK(cudaDeviceCanAccessPeer(&result.can_access, destination, source));

  const std::size_t elements = bytes / sizeof(std::uint32_t);
  std::vector<std::uint32_t> source_values(elements);
  std::vector<std::uint32_t> observed(elements);
  for (std::size_t index = 0; index < elements; ++index)
  {
    source_values[index] = source_pattern(index, source, destination);
  }

  device_allocation source_allocation{source};
  device_allocation destination_allocation{destination};
  PHASE3B_P2P_CUDA_CHECK(cudaSetDevice(source));
  PHASE3B_P2P_CUDA_CHECK(cudaMalloc(&source_allocation.pointer, bytes));
  PHASE3B_P2P_CUDA_CHECK(cudaMemcpy(source_allocation.pointer, source_values.data(), bytes, cudaMemcpyHostToDevice));

  PHASE3B_P2P_CUDA_CHECK(cudaSetDevice(destination));
  PHASE3B_P2P_CUDA_CHECK(cudaMalloc(&destination_allocation.pointer, bytes));
  PHASE3B_P2P_CUDA_CHECK(
    cudaMemcpy(destination_allocation.pointer, destination_initial.data(), bytes, cudaMemcpyHostToDevice));
  result.enable_status = cudaDeviceEnablePeerAccess(source, 0);
  if (result.enable_status == cudaErrorPeerAccessAlreadyEnabled)
  {
    static_cast<void>(cudaGetLastError());
    result.enable_status = cudaSuccess;
  }

  stream_owner stream{destination};
  PHASE3B_P2P_CUDA_CHECK(cudaStreamCreateWithFlags(&stream.stream, cudaStreamNonBlocking));
  result.copy_status = cudaMemcpyPeerAsync(
    destination_allocation.pointer,
    destination,
    source_allocation.pointer,
    source,
    bytes,
    stream.stream);
  if (result.copy_status == cudaSuccess)
  {
    result.synchronize_status = cudaStreamSynchronize(stream.stream);
  }
  if (result.copy_status == cudaSuccess && result.synchronize_status == cudaSuccess)
  {
    PHASE3B_P2P_CUDA_CHECK(
      cudaMemcpy(observed.data(), destination_allocation.pointer, bytes, cudaMemcpyDeviceToHost));
    for (std::size_t index = 0; index < elements; ++index)
    {
      if (observed[index] != source_values[index])
      {
        if (result.mismatch_count == 0)
        {
          result.first_mismatch = index;
        }
        ++result.mismatch_count;
      }
    }
  }
  else
  {
    result.mismatch_count = elements;
  }
  return result;
}
} // namespace

int main(int argc, char** argv)
{
  try
  {
    const options parsed = parse_options(argc, argv);
    int device_count = 0;
    PHASE3B_P2P_CUDA_CHECK(cudaGetDeviceCount(&device_count));
    if (device_count < 2)
    {
      throw std::runtime_error("at least two visible CUDA devices are required");
    }

    std::filesystem::create_directories(parsed.output.parent_path());
    std::ofstream output(parsed.output);
    output << "source_cuda_id,destination_cuda_id,source_pci_bus_id,destination_pci_bus_id,source_cuda_uuid,"
              "destination_cuda_uuid,bytes,cuda_device_can_access_peer,enable_status,copy_status,synchronize_status,"
              "mismatch_count,first_mismatch,status\n";

    const std::size_t elements = parsed.bytes / sizeof(std::uint32_t);
    std::vector<std::uint32_t> destination_initial(elements);
    for (std::size_t index = 0; index < elements; ++index)
    {
      destination_initial[index] = destination_pattern(index);
    }

    bool all_passed = true;
    for (int source = 0; source < device_count; ++source)
    {
      for (int destination = 0; destination < device_count; ++destination)
      {
        if (source == destination)
        {
          continue;
        }
        std::vector<char> source_pci(32);
        std::vector<char> destination_pci(32);
        cudaDeviceProp source_properties{};
        cudaDeviceProp destination_properties{};
        PHASE3B_P2P_CUDA_CHECK(cudaDeviceGetPCIBusId(source_pci.data(), source_pci.size(), source));
        PHASE3B_P2P_CUDA_CHECK(
          cudaDeviceGetPCIBusId(destination_pci.data(), destination_pci.size(), destination));
        PHASE3B_P2P_CUDA_CHECK(cudaGetDeviceProperties(&source_properties, source));
        PHASE3B_P2P_CUDA_CHECK(cudaGetDeviceProperties(&destination_properties, destination));
        const pair_result result = verify_pair(source, destination, parsed.bytes, destination_initial);
        const bool passed = result.can_access != 0 && result.enable_status == cudaSuccess
                         && result.copy_status == cudaSuccess && result.synchronize_status == cudaSuccess
                         && result.mismatch_count == 0;
        all_passed = all_passed && passed;
        output << source << ',' << destination << ',' << source_pci.data() << ',' << destination_pci.data() << ','
               << cuda_uuid(source_properties.uuid) << ',' << cuda_uuid(destination_properties.uuid) << ','
               << parsed.bytes << ','
               << result.can_access << ',' << cudaGetErrorName(result.enable_status) << ','
               << cudaGetErrorName(result.copy_status) << ',' << cudaGetErrorName(result.synchronize_status) << ','
               << result.mismatch_count << ',' << result.first_mismatch << ',' << (passed ? "PASS" : "FAIL") << '\n';
        std::cout << "P2P_CONTENT " << source << "->" << destination << ' ' << (passed ? "PASS" : "FAIL")
                  << " mismatches=" << result.mismatch_count << '\n';
      }
    }
    std::cout << "P2P_AUDIT_STATUS=" << (all_passed ? "PASS" : "FAIL") << '\n';
    return all_passed ? 0 : 1;
  }
  catch (const std::exception& error)
  {
    std::cerr << "P2P_AUDIT_ERROR=" << error.what() << '\n';
    return 2;
  }
}
