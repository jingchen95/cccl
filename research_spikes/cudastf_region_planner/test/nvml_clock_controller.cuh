//===----------------------------------------------------------------------===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef CUDASTF_REGION_PLANNER_TEST_NVML_CLOCK_CONTROLLER_CUH
#define CUDASTF_REGION_PLANNER_TEST_NVML_CLOCK_CONTROLLER_CUH

#include <cuda/experimental/stf.cuh>
#include <cuda_runtime.h>
#include <nvml.h>

#include <array>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace region_validation
{
class nvml_clock_unavailable : public std::runtime_error
{
public:
  using std::runtime_error::runtime_error;
};

struct nvml_device_mapping
{
  int cuda_device = -1;
  std::string pci_bus_id;
  std::string nvml_uuid;
  std::string nvml_name;
};

class nvml_clock_controller final : public cuda::experimental::stf::region_clock_controller
{
  struct device_state
  {
    nvmlDevice_t handle = nullptr;
    nvml_device_mapping mapping;
  };

public:
  nvml_clock_controller()
  {
    const nvmlReturn_t status = nvmlInit_v2();
    if (is_unavailable(status))
    {
      throw nvml_clock_unavailable(error_message("nvmlInit_v2", status));
    }
    check("nvmlInit_v2", status);
    initialized_ = true;
  }

  ~nvml_clock_controller() override
  {
    for (const int cuda_device : locked_devices_)
    {
      const auto found = devices_.find(cuda_device);
      if (found != devices_.end())
      {
        static_cast<void>(nvmlDeviceResetGpuLockedClocks(found->second.handle));
      }
    }
    if (initialized_)
    {
      static_cast<void>(nvmlShutdown());
    }
  }

  nvml_clock_controller(const nvml_clock_controller&)            = delete;
  nvml_clock_controller& operator=(const nvml_clock_controller&) = delete;

  std::optional<unsigned int> observed_core_clock_mhz(int cuda_device) override
  {
    unsigned int frequency_mhz = 0;
    const nvmlReturn_t status =
      nvmlDeviceGetClockInfo(device(cuda_device).handle, NVML_CLOCK_SM, &frequency_mhz);
    if (status == NVML_ERROR_NOT_SUPPORTED)
    {
      return std::nullopt;
    }
    check("nvmlDeviceGetClockInfo", status);
    return frequency_mhz;
  }

  void set_core_clock_mhz(int cuda_device, unsigned int frequency_mhz) override
  {
    const nvmlReturn_t status =
      nvmlDeviceSetGpuLockedClocks(device(cuda_device).handle, frequency_mhz, frequency_mhz);
    if (is_unavailable(status))
    {
      throw nvml_clock_unavailable(error_message("nvmlDeviceSetGpuLockedClocks", status));
    }
    check("nvmlDeviceSetGpuLockedClocks", status);
    locked_devices_.insert(cuda_device);
  }

  void reset_core_clock(int cuda_device) override
  {
    if (locked_devices_.find(cuda_device) == locked_devices_.end())
    {
      return;
    }
    const nvmlReturn_t status = nvmlDeviceResetGpuLockedClocks(device(cuda_device).handle);
    if (is_unavailable(status))
    {
      throw nvml_clock_unavailable(error_message("nvmlDeviceResetGpuLockedClocks", status));
    }
    check("nvmlDeviceResetGpuLockedClocks", status);
    locked_devices_.erase(cuda_device);
  }

  std::vector<nvml_device_mapping> mappings() const
  {
    std::vector<nvml_device_mapping> result;
    result.reserve(devices_.size());
    for (const auto& entry : devices_)
    {
      result.push_back(entry.second.mapping);
    }
    return result;
  }

  bool all_clocks_reset() const noexcept
  {
    return locked_devices_.empty();
  }

private:
  static bool is_unavailable(const nvmlReturn_t status) noexcept
  {
    return status == NVML_ERROR_NO_PERMISSION || status == NVML_ERROR_NOT_SUPPORTED
        || status == NVML_ERROR_DRIVER_NOT_LOADED;
  }

  static std::string error_message(const char* operation, const nvmlReturn_t status)
  {
    return std::string(operation) + ": " + nvmlErrorString(status);
  }

  static void check(const char* operation, const nvmlReturn_t status)
  {
    if (status != NVML_SUCCESS)
    {
      throw std::runtime_error(error_message(operation, status));
    }
  }

  device_state& device(const int cuda_device)
  {
    const auto known = devices_.find(cuda_device);
    if (known != devices_.end())
    {
      return known->second;
    }

    std::array<char, 32> pci_bus_id{};
    const cudaError_t cuda_status = cudaDeviceGetPCIBusId(pci_bus_id.data(), pci_bus_id.size(), cuda_device);
    if (cuda_status != cudaSuccess)
    {
      throw std::runtime_error(
        std::string("cudaDeviceGetPCIBusId: ") + cudaGetErrorString(cuda_status));
    }

    device_state state;
    state.mapping.cuda_device = cuda_device;
    state.mapping.pci_bus_id  = pci_bus_id.data();
    const nvmlReturn_t mapping_status =
      nvmlDeviceGetHandleByPciBusId_v2(state.mapping.pci_bus_id.c_str(), &state.handle);
    if (is_unavailable(mapping_status))
    {
      throw nvml_clock_unavailable(error_message("nvmlDeviceGetHandleByPciBusId_v2", mapping_status));
    }
    check("nvmlDeviceGetHandleByPciBusId_v2", mapping_status);

    std::array<char, NVML_DEVICE_UUID_BUFFER_SIZE> uuid{};
    check("nvmlDeviceGetUUID", nvmlDeviceGetUUID(state.handle, uuid.data(), uuid.size()));
    state.mapping.nvml_uuid = uuid.data();
    std::array<char, NVML_DEVICE_NAME_BUFFER_SIZE> name{};
    check("nvmlDeviceGetName", nvmlDeviceGetName(state.handle, name.data(), name.size()));
    state.mapping.nvml_name = name.data();

    return devices_.emplace(cuda_device, std::move(state)).first->second;
  }

  std::map<int, device_state> devices_;
  std::set<int> locked_devices_;
  bool initialized_ = false;
};
} // namespace region_validation

#endif // CUDASTF_REGION_PLANNER_TEST_NVML_CLOCK_CONTROLLER_CUH
