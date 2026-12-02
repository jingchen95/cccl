// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Identity/capability queries only. No kernels, buffers, clock changes or jobs.
#include <cuda_runtime_api.h>
#include <nvml.h>

#include <array>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace
{
void check_cuda(const cudaError_t status)
{
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

void check_nvml(const nvmlReturn_t status)
{
  if (status != NVML_SUCCESS) throw std::runtime_error(nvmlErrorString(status));
}

std::string quoted(const std::string& value)
{
  std::string result = "\"";
  for (const char ch : value)
  {
    if (ch == '\\' || ch == '"') result += '\\';
    if (static_cast<unsigned char>(ch) < 32) throw std::runtime_error("control character in device identity");
    result += ch;
  }
  return result + '"';
}

struct nvml_session
{
  nvml_session() { check_nvml(nvmlInit_v2()); }
  ~nvml_session() { static_cast<void>(nvmlShutdown()); }
};

std::pair<unsigned, std::vector<unsigned>> graphics_clocks(const nvmlDevice_t device)
{
  unsigned memory_count = 0;
  const auto first = nvmlDeviceGetSupportedMemoryClocks(device, &memory_count, nullptr);
  if (first != NVML_ERROR_INSUFFICIENT_SIZE && first != NVML_SUCCESS) check_nvml(first);
  std::vector<unsigned> memory(memory_count);
  check_nvml(nvmlDeviceGetSupportedMemoryClocks(device, &memory_count, memory.data()));
  if (memory.empty()) throw std::runtime_error("no supported memory clock");
  unsigned max_memory = 0;
  for (const auto clock : memory) if (clock > max_memory) max_memory = clock;
  unsigned count = 0;
  const auto result = nvmlDeviceGetSupportedGraphicsClocks(device, max_memory, &count, nullptr);
  if (result != NVML_ERROR_INSUFFICIENT_SIZE && result != NVML_SUCCESS) check_nvml(result);
  std::vector<unsigned> clocks(count);
  check_nvml(nvmlDeviceGetSupportedGraphicsClocks(device, max_memory, &count, clocks.data()));
  return {max_memory, clocks};
}
} // namespace

int main()
{
  try
  {
    const nvml_session nvml;
    int count = 0, runtime_version = 0, driver_version = 0;
    check_cuda(cudaGetDeviceCount(&count));
    check_cuda(cudaRuntimeGetVersion(&runtime_version));
    check_cuda(cudaDriverGetVersion(&driver_version));
    std::cout << "{\"query_status\":\"GPU_IDENTITIES_OBSERVED\",\"schema_version\":1,\"cuda_runtime_version\":"
              << runtime_version << ",\"cuda_driver_version\":" << driver_version << ",\"devices\":[";
    for (int index = 0; index < count; ++index)
    {
      cudaDeviceProp property{};
      check_cuda(cudaGetDeviceProperties(&property, index));
      check_cuda(cudaSetDevice(index));
      std::size_t free = 0, total = 0;
      check_cuda(cudaMemGetInfo(&free, &total));
      std::array<char, 32> pci{};
      check_cuda(cudaDeviceGetPCIBusId(pci.data(), static_cast<int>(pci.size()), index));
      nvmlDevice_t device = nullptr;
      check_nvml(nvmlDeviceGetHandleByPciBusId_v2(pci.data(), &device));
      std::array<char, NVML_DEVICE_UUID_BUFFER_SIZE> uuid{};
      check_nvml(nvmlDeviceGetUUID(device, uuid.data(), static_cast<unsigned>(uuid.size())));
      nvmlMemory_t memory{};
      check_nvml(nvmlDeviceGetMemoryInfo(device, &memory));
      unsigned nvml_index = 0, limit = 0;
      check_nvml(nvmlDeviceGetIndex(device, &nvml_index));
      check_nvml(nvmlDeviceGetPowerManagementLimit(device, &limit));
      const auto supported = graphics_clocks(device);
      const auto& clocks = supported.second;
      unsigned memory_clock = 0, graphics_clock = 0;
      check_nvml(nvmlDeviceGetClockInfo(device, NVML_CLOCK_MEM, &memory_clock));
      check_nvml(nvmlDeviceGetClockInfo(device, NVML_CLOCK_GRAPHICS, &graphics_clock));
      if (index) std::cout << ',';
      std::cout << "{\"cuda_index\":" << index << ",\"nvml_index\":" << nvml_index
                << ",\"uuid\":" << quoted(uuid.data()) << ",\"pci_bus_id\":" << quoted(pci.data())
                << ",\"name\":" << quoted(property.name) << ",\"memory_total_bytes\":" << memory.total
                << ",\"cuda_memory_total_bytes\":" << total << ",\"memory_free_bytes\":" << free
                << ",\"compute_major\":" << property.major << ",\"compute_minor\":" << property.minor
                << ",\"sm_count\":" << property.multiProcessorCount << ",\"power_limit_mw\":" << limit
                << ",\"supported_clocks_memory_mhz\":" << supported.first
                << ",\"observed_memory_mhz\":" << memory_clock << ",\"observed_graphics_mhz\":" << graphics_clock
                << ",\"supported_graphics_clocks_mhz\":[";
      for (std::size_t i = 0; i < clocks.size(); ++i)
      {
        if (i) std::cout << ',';
        std::cout << clocks[i];
      }
      std::cout << "]}";
    }
    std::cout << "],\"peer_access\":[";
    bool first = true;
    for (int source = 0; source < count; ++source)
      for (int destination = 0; destination < count; ++destination)
        if (source != destination)
        {
          int access = 0;
          check_cuda(cudaDeviceCanAccessPeer(&access, source, destination));
          if (!first) std::cout << ',';
          first = false;
          std::cout << "{\"src\":" << source << ",\"dst\":" << destination << ",\"can_access\":" << access << '}';
        }
    std::cout << "]}\n";
    return 0;
  }
  catch (const std::exception& error)
  {
    std::cerr << "NODE_QUERY_FAILED: " << error.what() << '\n';
    return 2;
  }
}
