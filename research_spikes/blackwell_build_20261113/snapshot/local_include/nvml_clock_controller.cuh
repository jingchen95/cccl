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
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <map>
#include <mutex>
#include <thread>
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

struct clock_request_record
{
  int cuda_device = -1;
  unsigned int frequency_mhz = 0;
  std::uint64_t posted_ns = 0; // host function ran (stream reached the switch)
  std::uint64_t applied_start_ns = 0; // NVML call began on the daemon thread
  std::uint64_t applied_end_ns = 0; // NVML call returned: the clock is in force
  std::optional<unsigned int> observed_after_mhz;
};

class nvml_clock_controller final : public cuda::experimental::stf::region_clock_controller
{
  struct device_state
  {
    nvmlDevice_t handle = nullptr;
    nvml_device_mapping mapping;
  };
  struct pending_request
  {
    int cuda_device;
    unsigned int frequency_mhz;
    std::uint64_t posted_ns;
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
    stop_daemon();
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

  //! Daemon mode (planned_cholesky --switch-mode daemon): request_core_clock_mhz queues the request and
  //! a CPU thread applies it, so the stream's host function returns in microseconds.
  void enable_asynchronous_requests(bool per_device = false)
  {
    std::lock_guard<std::mutex> lock(queue_mutex_);
    if (daemon_.joinable() || !device_daemons_.empty())
    {
      return;
    }
    stopping_   = false;
    per_device_ = per_device;
    if (!per_device)
    {
      daemon_ = std::thread([this] { run_daemon(); });
    }
    // per-device threads are created on first request for that device (run_daemon with a device filter)
  }

  //! hold(): queued requests are not applied until release(); lets the caller enqueue a whole replay
  //! before the first NVML call can block its CUDA calls.
  void hold()
  {
    std::lock_guard<std::mutex> lock(queue_mutex_);
    held_ = true;
  }
  void release()
  {
    {
      std::lock_guard<std::mutex> lock(queue_mutex_);
      held_ = false;
    }
    queue_cv_.notify_all();
  }

  void request_core_clock_mhz(int cuda_device, unsigned int frequency_mhz) override
  {
    const std::uint64_t now = now_ns();
    bool have_daemon        = false;
    {
      std::lock_guard<std::mutex> lock(queue_mutex_);
      queue_.push_back({cuda_device, frequency_mhz, now});
      ++outstanding_;
      if (per_device_ && device_daemons_.find(cuda_device) == device_daemons_.end())
      {
        device_daemons_[cuda_device] = std::thread([this, cuda_device] { run_daemon(cuda_device); });
      }
      have_daemon = daemon_.joinable() || per_device_;
    }
    queue_cv_.notify_all();
    if (!have_daemon)
    {
      drain_queue_here(); // no daemon: apply synchronously, in the calling (host function) thread
    }
  }

  void wait_for_requests() override
  {
    std::unique_lock<std::mutex> lock(queue_mutex_);
    done_cv_.wait(lock, [&] { return outstanding_ == 0; });
  }

  const std::vector<clock_request_record>& requests() const noexcept
  {
    return requests_;
  }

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
    std::lock_guard<std::mutex> lock(locked_mutex_);
    locked_devices_.insert(cuda_device);
  }

  void reset_core_clock(int cuda_device) override
  {
    {
      std::lock_guard<std::mutex> lock(locked_mutex_);
      if (locked_devices_.find(cuda_device) == locked_devices_.end())
      {
        return;
      }
    }
    const nvmlReturn_t status = nvmlDeviceResetGpuLockedClocks(device(cuda_device).handle);
    if (is_unavailable(status))
    {
      throw nvml_clock_unavailable(error_message("nvmlDeviceResetGpuLockedClocks", status));
    }
    check("nvmlDeviceResetGpuLockedClocks", status);
    std::lock_guard<std::mutex> lock(locked_mutex_);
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

  static std::uint64_t now_ns()
  {
    return static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
  }
  void apply(const pending_request& request)
  {
    clock_request_record record;
    record.cuda_device      = request.cuda_device;
    record.frequency_mhz    = request.frequency_mhz;
    record.posted_ns        = request.posted_ns;
    record.applied_start_ns = now_ns();
    set_core_clock_mhz(request.cuda_device, request.frequency_mhz);
    record.applied_end_ns     = now_ns();
    record.observed_after_mhz = observed_core_clock_mhz(request.cuda_device);
    std::lock_guard<std::mutex> lock(queue_mutex_);
    requests_.push_back(record);
    --outstanding_;
    if (outstanding_ == 0)
    {
      done_cv_.notify_all();
    }
  }
  void drain_queue_here()
  {
    for (;;)
    {
      pending_request request{};
      {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        if (queue_.empty())
        {
          return;
        }
        request = queue_.front();
        queue_.pop_front();
      }
      apply(request);
    }
  }
  // device < 0: serve every device (single daemon); otherwise only that device's requests
  void run_daemon(int device = -1)
  {
    for (;;)
    {
      pending_request request{};
      {
        std::unique_lock<std::mutex> lock(queue_mutex_);
        auto mine = [&] {
          for (auto it = queue_.begin(); it != queue_.end(); ++it)
          {
            if (device < 0 || it->cuda_device == device)
            {
              return it;
            }
          }
          return queue_.end();
        };
        queue_cv_.wait(lock, [&] { return stopping_ || (!held_ && mine() != queue_.end()); });
        auto it = mine();
        if (it == queue_.end())
        {
          if (stopping_)
          {
            return;
          }
          continue;
        }
        request = *it;
        queue_.erase(it);
      }
      apply(request);
    }
  }
  void stop_daemon()
  {
    {
      std::lock_guard<std::mutex> lock(queue_mutex_);
      stopping_ = true;
      held_     = false;
    }
    queue_cv_.notify_all();
    if (daemon_.joinable())
    {
      daemon_.join();
    }
    for (auto& entry : device_daemons_)
    {
      if (entry.second.joinable())
      {
        entry.second.join();
      }
    }
    device_daemons_.clear();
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
  std::mutex locked_mutex_;
  std::mutex queue_mutex_;
  std::condition_variable queue_cv_;
  std::condition_variable done_cv_;
  std::deque<pending_request> queue_;
  std::vector<clock_request_record> requests_;
  std::size_t outstanding_ = 0;
  bool stopping_ = false;
  std::thread daemon_;
  std::map<int, std::thread> device_daemons_;
  bool per_device_ = false;
  bool held_       = false;
  bool initialized_ = false;
};
} // namespace region_validation

#endif // CUDASTF_REGION_PLANNER_TEST_NVML_CLOCK_CONTROLLER_CUH
