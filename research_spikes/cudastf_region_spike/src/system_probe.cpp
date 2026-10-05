//===----------------------------------------------------------------------===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "cuda_check.hpp"
#include "result_writer.hpp"

#include <cuda_runtime_api.h>

#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iostream>
#include <sstream>
#include <string>

#if defined(_WIN32)
#  include <Winsock2.h>
#else
#  include <sys/utsname.h>
#  include <unistd.h>
#endif

namespace spike = cudastf_region_spike;

namespace
{
std::string hostname()
{
  char buffer[256]{};
  if (::gethostname(buffer, sizeof(buffer)) != 0)
  {
    return "unknown";
  }
  return buffer;
}

std::string operating_system()
{
#if defined(_WIN32)
  return "Windows";
#else
  struct utsname value {};
  if (::uname(&value) != 0)
  {
    return "unknown";
  }
  return std::string(value.sysname) + " " + value.release + " " + value.machine;
#endif
}
} // namespace

int main(int argc, char** argv)
{
  const std::filesystem::path results_dir = spike::parse_results_dir(argc, argv, "results/system");
  try
  {
    spike::ensure_directory(results_dir);

    int driver_version  = 0;
    int runtime_version = 0;
    int device_count    = 0;
    CUDA_CHECK(cudaDriverGetVersion(&driver_version));
    CUDA_CHECK(cudaRuntimeGetVersion(&runtime_version));
    CUDA_CHECK(cudaGetDeviceCount(&device_count));

    std::ostringstream json;
    json << "{\n"
         << "  \"hostname\": \"" << spike::json_escape(hostname()) << "\",\n"
         << "  \"os\": \"" << spike::json_escape(operating_system()) << "\",\n"
         << "  \"cuda_driver_version\": " << driver_version << ",\n"
         << "  \"cuda_runtime_version\": " << runtime_version << ",\n"
         << "  \"cuda_visible_devices\": \""
         << spike::json_escape(
              std::getenv("CUDA_VISIBLE_DEVICES") == nullptr ? "<unset>" : std::getenv("CUDA_VISIBLE_DEVICES"))
         << "\",\n"
         << "  \"device_count\": " << device_count << ",\n"
         << "  \"devices\": [\n";

    for (int device = 0; device < device_count; ++device)
    {
      cudaDeviceProp properties{};
      CUDA_CHECK(cudaGetDeviceProperties(&properties, device));
      char pci_bus_id[32]{};
      CUDA_CHECK(cudaDeviceGetPCIBusId(pci_bus_id, sizeof(pci_bus_id), device));
      json << "    {\"ordinal\": " << device << ", \"name\": \"" << spike::json_escape(properties.name)
           << "\", \"compute_capability\": \"" << properties.major << '.' << properties.minor
           << "\", \"pci_bus_id\": \"" << spike::json_escape(pci_bus_id) << "\"}"
           << (device + 1 == device_count ? "\n" : ",\n");
    }
    json << "  ],\n"
         << "  \"peer_access\": [\n";

    bool first_peer = true;
    for (int source = 0; source < device_count; ++source)
    {
      for (int destination = 0; destination < device_count; ++destination)
      {
        if (source == destination)
        {
          continue;
        }
        int can_access = 0;
        CUDA_CHECK(cudaDeviceCanAccessPeer(&can_access, source, destination));
        json << (first_peer ? "" : ",\n") << "    {\"source\": " << source << ", \"destination\": "
             << destination << ", \"can_access\": " << (can_access != 0 ? "true" : "false") << '}';
        first_peer = false;
      }
    }
    json << (first_peer ? "" : "\n") << "  ]\n}\n";

    spike::write_text(results_dir / "system_probe.json", json.str());
    spike::write_text(results_dir / "gpu_count.txt", std::to_string(device_count) + "\n");
    spike::append_json_summary(results_dir, "system_probe", "PASS", "CUDA runtime and visible devices queried");
    std::cout << "SPIKE_STATUS=PASS\nGPU_COUNT=" << device_count << '\n';
    return 0;
  }
  catch (const std::exception& error)
  {
    spike::append_json_summary(results_dir, "system_probe", "FAIL", error.what());
    std::cerr << error.what() << '\n';
    std::cout << "SPIKE_STATUS=FAIL\n";
    return 1;
  }
}
