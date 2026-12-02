//===----------------------------------------------------------------------===//
//
// Part of CUDASTF in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2022-2024 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

/**
 * @file
 *
 * @brief Implements automatic task scheduling
 *
 * CUDASTF_SCHEDULE
 * CUDASTF_SCHEDULE_FILE
 */

#pragma once

#include <cuda/__cccl_config>

#if defined(_CCCL_IMPLICIT_SYSTEM_HEADER_GCC)
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/experimental/__stf/internal/task.cuh> // scheduler uses task
#include <cuda/experimental/__stf/internal/task_statistics.cuh> // heft_scheduler uses statistics_t
#include <cuda/experimental/__stf/internal/debug_log.cuh> // shared debug logging
#include <cuda/experimental/__stf/frequency/GpuFrequencyTuner.cuh> //energy aware scheduler

#include <chrono> // std::chrono for timing
#include <cmath> // std::pow
#include <cstdlib> // rand()
#include <filesystem> // ::std::filesystem::exists
#include <fstream> // ::std::ifstream
#include <iostream>
#include <limits> // ::std::numeric_limits<double>::max()
#include <random> // random_scheduler uses rng
#include <sstream> // ::std::stringstream
#include <string>
#include <unordered_map>
#include <vector>
#include <regex>
#include <set>
#include <algorithm> // std::max_element
#include <cuda/experimental/__stf/internal/deft_r_contention.cuh> // DEFT-R (2026-11-28, our adaptation)

namespace cuda::experimental::stf::reserved
{

/**
 * @brief Base class for GPU-specific DVFS transition time estimation
 */
class dvfs_transition_estimator
{
public:
  virtual ~dvfs_transition_estimator() = default;
  
  /**
   * @brief Estimate the time required to transition between two frequency states
   * @param from_mhz Source GPU frequency in MHz
   * @param to_mhz Target GPU frequency in MHz
   * @return Estimated transition time in milliseconds
   */
  virtual double estimate_transition_time(int from_mhz, int to_mhz) const = 0;
  
  /**
   * @brief Get a human-readable name for this GPU model
   */
  virtual const char* get_gpu_model() const = 0;
};

/**
 * @brief DVFS transition estimator for NVIDIA L4 GPUs
 */
class l4_transition_estimator : public dvfs_transition_estimator
{
public:
  double estimate_transition_time(int from_mhz, int to_mhz) const override
  {
    if (from_mhz == to_mhz) {
      return 0.0;
    }

    int delta_mhz = std::abs(from_mhz - to_mhz);
    if (from_mhz > to_mhz) {
      // --- RAMP DOWN MODEL (Multi-Tiered, Predictable) ---
      // L4 DOWNSCALING FORMULA:
      // 1. Rise (Delta <= 555):     0.93 * Delta + 168.02
      // 2. Plateau (555 < D <= 1208): 682.91
      // 3. Tail (Delta > 1208):      3.29 * Delta - 3296.40
     
      if (delta_mhz <= 555) {
          return 0.93 * delta_mhz + 168.02;
      }
      else if (delta_mhz <= 1208) {
          return 682.91;
      }
      else {
          return 3.29 * delta_mhz - 3296.40;
      }
    } else {
        // --- RAMP UP MODEL (Noisy, Median-based) ---
        // The ramp-up time is not well-correlated with DELTA. The data shows
        // multiple bands of values (220s, 320s, 440s). Using a single, robust
        // value representing the typical case is the best approach.
        return 315.0;
    }
  }
  
  const char* get_gpu_model() const override { return "NVIDIA L4"; }
};

/**
 * @brief DVFS transition estimator for NVIDIA L40S GPUs
 */
class l40s_transition_estimator : public dvfs_transition_estimator
{
public:
  double estimate_transition_time(int from_mhz, int to_mhz) const override
  {
    if (from_mhz == to_mhz) {
      return 0.0;
    }

    int delta_mhz = std::abs(from_mhz - to_mhz);
    if (from_mhz > to_mhz) {
      // RAMP DOWN based purely on delta
      // Observed data shows high variance, not strongly correlated with delta alone
      // Use conservative median-based approach
      if (delta_mhz < 550) {
          return 3.06 * delta_mhz + 89.14;  // Small changes
      }
      else if (delta_mhz < 2076) {
          // Medium changes show high variance
          return 1783.19; // Use the average value
      }
      else {
          // Very large changes (2076+ MHz)
          return 9.59 * (delta_mhz-2076) + 1783.19;  // Linear extrapolation
      }
    } else {
      // Ramp up for L40S
      if (delta_mhz < 570) {
          return 0.60 * delta_mhz + 267.94;  // Small changes 
      }
      else if (delta_mhz < 1055) {
          return 610.58;  // Medium changes: ~610.58 us
      }
      else {
          return 610.58 + 0.97 * (delta_mhz - 1055);  // linear extrapolation for large changes
      }
    }
  }
  
  const char* get_gpu_model() const override { return "NVIDIA L40S"; }
};

/**
 * @brief Default/fallback DVFS transition estimator for unknown GPUs
 */
class default_transition_estimator : public dvfs_transition_estimator
{
public:
  double estimate_transition_time(int from_mhz, int to_mhz) const override
  {
    if (from_mhz == to_mhz) {
      return 0.0;
    }
    // Conservative default estimate
    return 15000.0; // 15ms default transition cost
  }
  
  const char* get_gpu_model() const override { return "Generic GPU"; }
};

/**
 * @brief Factory function to create appropriate DVFS estimator based on GPU model
 */
inline ::std::unique_ptr<dvfs_transition_estimator> create_dvfs_estimator(int device_id)
{
  cudaDeviceProp prop;
  cuda_safe_call(cudaGetDeviceProperties(&prop, device_id));
  
  ::std::string gpu_name(prop.name);
  
  // Detect GPU model and return appropriate estimator
  if (gpu_name.find("L40S") != ::std::string::npos) {
      STF_DEBUG("DEBUG_DVFS: Device %d (%s) - using L40S transition estimator\n", device_id, gpu_name.c_str());
      return ::std::make_unique<l40s_transition_estimator>();
  } 
  // Only check for "L4" if it wasn't an L40S
  else if (gpu_name.find("L4") != ::std::string::npos) {
      STF_DEBUG("DEBUG_DVFS: Device %d (%s) - using L4 transition estimator\n", device_id, gpu_name.c_str());
      return ::std::make_unique<l4_transition_estimator>();
  } 
  else {
      STF_DEBUG("DEBUG_DVFS: Device %d (%s) - using default transition estimator\n", device_id, gpu_name.c_str());
      return ::std::make_unique<default_transition_estimator>();
  }
}

/**
 * @brief The scheduler class defines the interface that all schedulers must follow to assign tasks to devices
 */
class scheduler
{
public:
  scheduler()
  {
    cuda_safe_call(cudaGetDeviceCount(&num_devices));
    assert(num_devices > 0);
  }

  /**
   * @brief Assign a task to a device
   *
   * @param mapping_id The mapping ID of the task
   * @return The device ID of the assigned device and a boolean whether this task still needs calibration
   */
  virtual ::std::pair<exec_place, bool> schedule_task(const task& t) = 0;

  /// @brief Destructor for the scheduler
  virtual ~scheduler() = default;

  static ::std::unique_ptr<scheduler> make(const char* schedule_type);

protected:
  int num_devices = 0;

  // Map from task id to device
  using schedule_t = ::std::unordered_map<mapping_id_t, int, hash<mapping_id_t>>;
};

class random_scheduler : public scheduler
{
public:
  ::std::pair<exec_place, bool> schedule_task(const task&) override
  {
    return {exec_place::device(dist(gen)), false};
  }

private:
  ::std::mt19937 gen                     = ::std::mt19937(::std::random_device()());
  ::std::uniform_int_distribution<> dist = ::std::uniform_int_distribution<>(0, num_devices - 1);
};

class round_robin_scheduler : public scheduler
{
public:
  round_robin_scheduler() = default;

  ::std::pair<exec_place, bool> schedule_task(const task& t) override
  {
    // return {exec_place::device(current_device++ % num_devices), false};
    int device_id = current_device++ % num_devices;
    // fprintf(stdout, "STF_SCHEDULER_LOG: task_mapping_id=%u, mapped_to_gpu=%d\n", t.get_mapping_id(), device_id);
    // fflush(stdout);
    return {exec_place::device(device_id), false};
  }

private:
  int current_device = 0;
};

class post_mortem_scheduler : public scheduler
{
public:
  post_mortem_scheduler(const char* schedule_file)
  {
    read_schedule_file(schedule_file);
  }

  ::std::pair<exec_place, bool> schedule_task(const task& t) override
  {
    return {exec_place::device(schedule[t.get_mapping_id()]), false};
  }

private:
  schedule_t schedule;

  /* Read the csv schedule file mapping tasks to devices */
  void read_schedule_file(const char* filename)
  {
    ::std::ifstream file(filename);
    EXPECT(file, "Failed to open schedule file: '", filename, "'.");

    int current_line = 0;
    for (::std::string line; ::std::getline(file, line); ++current_line)
    {
      ::std::stringstream ss(line);

      int mapping_id = -1;
      int dev_id     = -1;

      int column = 0;
      for (::std::string cell; ::std::getline(ss, cell, ','); ++column)
      {
        if (column == 0)
        {
          dev_id = ::std::stoi(cell);
        }
        else if (column == 1)
        {
          mapping_id = ::std::stoi(cell);
        }
      }

      EXPECT(dev_id >= 0, "Invalid device id value '", dev_id, "' provided on line '", current_line, "'.");
      EXPECT(mapping_id >= 0, "Invalid mapping id value '", mapping_id, "' provided on line '", current_line, "'.");

      schedule[mapping_id] = dev_id;
    }
  }
};

class heft_scheduler : public scheduler
{
public:
  heft_scheduler()
      : gpu_loads(num_devices, 0.0)
      , msi(num_devices)
  {
    const char* filename = getenv("CUDASTF_TASK_STATISTICS");

    if (filename)
    {
      statistics.read_statistics_file(filename);
    }
    else
    {
      statistics.enable_calibration();
    }
  }

  ::std::pair<exec_place, bool> schedule_task(const task& t) override
  {
    auto [task_cost, num_calls] = statistics.get_task_stats(t);

    if (num_calls == 0)
    {
      task_cost = default_cost;
    }

    double best_end = ::std::numeric_limits<double>::max();
    int best_device = -1;

    for (int i = 0; i < num_devices; i++)
    {
      int current_device = i;

      double total_cost = cost_on_device<task>(t, current_device, task_cost, gpu_loads[current_device]);
      if (total_cost < best_end)
      {
        best_device = current_device;
        best_end    = total_cost;
      }
    }
    fprintf(stdout, "========== TASK '%s' ID: %d SELECTED: Dev %d END: %.3f ms ==========\n",
              t.get_symbol().c_str(), t.get_mapping_id(), best_device, best_end);
    // fflush(stdout);

    gpu_loads[best_device]       = best_end;
    schedule[t.get_mapping_id()] = best_device;

    auto& deps = t.get_task_deps();
    for (const auto& dep : deps)
    {
      // msi.update_msi_for_dep(best_device, dep, best_end);
      
      // Re-calculate the availability time for the chosen device
      double dep_available_time = 0.0;
      if (dep.get_access_mode() != access_mode::none)
      {
          // This call to when_available is what calculates the correct transfer time
          dep_available_time = msi.when_available(best_device, dep);
      }
      
      // Pass the calculated time to update_msi_for_dep
      msi.update_msi_for_dep(best_device, dep, best_end, dep_available_time);
    }

    bool needs_calibration = num_calls < num_samples;

    return {exec_place::device(best_device), needs_calibration};
  }

  ~heft_scheduler()
  {
    const char* schedule_file = getenv("CUDASTF_HEFT_SCHEDULE");
    if (schedule_file)
    {
      write_schedule_file(schedule_file);
    }
  }

private:
  class msi_protocol
  {
  public:
    msi_protocol(int num_devices)
        : num_devices(num_devices)
    {}

    double when_available(int device_id, const task_dep_untyped& dep)
    {
      auto& info = get_symbol_info(dep.get_symbol());
      const ::std::pair<msi_state, double>& device_info = info[device_id];

      msi_state device_state = device_info.first;
      switch (device_state)
      {
        case msi_state::modified:
        case msi_state::shared:
          return device_info.second;
        default:
          break;
      }

      double earliest = get_earliest(dep);
      return earliest;
    }
    
    // // Check if data needs to be transferred to this device
    // bool needs_transfer(int device_id, const task_dep_untyped& dep) const
    // {
    //   const auto& info = get_symbol_info(dep.get_symbol());
    //   if (info.empty()) return true; // Data not yet initialized
      
    //   const auto& device_info = info[device_id];
    //   return device_info.first == msi_state::invalid;
    // }

    void update_msi_for_dep(int device_id, const task_dep_untyped& dep, double task_end, double dep_available_time)
    {
      const ::std::string& symbol = dep.get_symbol();
      const access_mode mode      = dep.get_access_mode();

      auto& info                                  = get_symbol_info(symbol);
      ::std::pair<msi_state, double>& device_info = info[device_id];

      STF_DEBUG("DEBUG_HEFT_DATA: device_info: state=%s, ready_time=%.3f ms\n",
                (device_info.first == msi_state::modified ? "MODIFIED" :
                 device_info.first == msi_state::shared ? "SHARED" : "INVALID"),
                device_info.second);
      STF_DEBUG("DEBUG_HEFT_DATA:   - Updating dep '%s' on Device %d (mode: %s)\n",
                symbol.c_str(), device_id,
                (mode == access_mode::read ? "READ" :
                 mode == access_mode::rw ? "RW" : "UNKNOWN"));

      // Update local state first
      switch (device_info.first)
      {
        case msi_state::modified:
          device_info.second = task_end;
          break;
        case msi_state::shared:
          if (mode != access_mode::read)
          {
            device_info.first  = msi_state::modified;
            device_info.second = task_end;
          }
          break;
        case msi_state::invalid:
          if (mode == access_mode::read)
          {
            device_info.first  = msi_state::shared;
            // device_info.second = get_earliest(dep);
            // FIX: Use the calculated time instead of calling get_earliest() recursively.
            device_info.second = dep_available_time;
          }
          else
          {
            device_info.first  = msi_state::modified;
            device_info.second = task_end;            
          }
          break;
      }
      STF_DEBUG("DEBUG_HEFT_DATA:     - Dep '%s' set to %s on Device %d, ready at %.3f ms\n",
                symbol.c_str(), 
                (device_info.first == msi_state::modified ? "MODIFIED" :
                 device_info.first == msi_state::shared ? "SHARED" : "INVALID"),
                device_id, device_info.second);

      for (int i = 0; i < num_devices; i++)
      {
        if (i == device_id) // already updated
        {
          continue;
        }

        ::std::pair<msi_state, double>& i_info = info[i];

        msi_state state = i_info.first;
        switch (state)
        {
          case msi_state::modified:
            if (mode == access_mode::read)
            {
              i_info.first = msi_state::shared;
            }
            else
            {
              i_info.first  = msi_state::invalid;
              i_info.second = -1.0;
            }
            break;
          case msi_state::shared:
            if (mode != access_mode::read)
            {
              i_info.first  = msi_state::invalid;
              i_info.second = -1.0;
            }
            break;
          default:
            assert(state == msi_state::invalid);
            break;
        }
      }
    }

  private:
    enum class msi_state : unsigned int
    {
      modified = 0,
      shared   = 1,
      invalid  = 2
    };

    int num_devices;
    // TODO
    // GPU - L4: Unidirectional P2P=Enabled Bandwidth (P2P Writes) Matrix (GB/s)
    const double bandwidth = 208 * 1e5; // Hardcoded Bytes/ms, Obtained by running
                                        // cuda-samples/Samples/5_Domain_Specific/p2pBandwidthLatencyTest
    using cache_state = ::std::vector<::std::pair<msi_state, double>>;
    ::std::unordered_map<::std::string, cache_state> cache;
    // ::std::unordered_map<::std::string, double> dep_availability_times;

    cache_state& get_symbol_info(const ::std::string& symbol)
    {
      auto it = cache.find(symbol);
      if (it == cache.end())
      {
        cache_state state(num_devices, ::std::make_pair(msi_state::invalid, -1.0));
        cache.emplace(symbol, mv(state));
        it = cache.find(symbol);
      }

      return it->second;
    }

    double get_earliest(const task_dep_untyped& dep) const
    {
      const ::std::string& symbol = dep.get_symbol();
      const auto& info            = cache.at(symbol); // need to use at() to keep method const
      double earliest             = ::std::numeric_limits<double>::max();

      bool found_one = false;

      double comm_cost = dep.get_data_footprint() / bandwidth;

      for (int i = 0; i < num_devices; i++)
      {
        const ::std::pair<msi_state, double>& device_info = info[i];
        // STF_DEBUG("DEBUG_HEFT_DATA:   - Checking Device %d: state=%s, ready_time=%.3f ms\n",
        //           i,
        //           (device_info.first == msi_state::modified ? "MODIFIED" :
        //            device_info.first == msi_state::shared ? "SHARED" : "INVALID"),
        //           device_info.second);
        if (device_info.first != msi_state::invalid)
        {
          found_one = true;
          earliest  = ::std::min(earliest, device_info.second + comm_cost);
          STF_DEBUG("DEBUG_HEFT_DATA:   - Dep '%s' found on Device %d, available at %.3f ms, comm_cost: %.3f ms\n",
                    dep.get_symbol().c_str(), i, device_info.second, comm_cost);
        }
      }

      if (!found_one) // If the data is not on any device
      {
        earliest = comm_cost;
        STF_DEBUG("DEBUG_HEFT_DATA:   - Dep '%s' not found on any device, comm_cost: %.3f ms\n",
                  dep.get_symbol().c_str(), comm_cost);
      }
      STF_DEBUG("DEBUG_HEFT_DATA:   - Dep '%s' earliest availability: %.3f ms\n",
                dep.get_symbol().c_str(), earliest);
      return earliest;
    }
  };

  template <typename task_type>
  double cost_on_device(const task_type& t, int device_id, double task_cost, double when_can_start)
  {
    double data_available = 0.0;

    const auto& deps = t.get_task_deps();
    STF_DEBUG("DEBUG_HEFT_DATA: Task '%s' on Device %d:\n", t.get_symbol().c_str(), device_id);
    for (const auto& dep : deps)
    {
      access_mode mode = dep.get_access_mode();
      STF_DEBUG("DEBUG_HEFT_DATA:   - Dep '%s' (mode: %s)\n", 
                dep.get_symbol().c_str(),
                (mode == access_mode::read ? "READ" : 
                 mode == access_mode::rw ? "RW" : "UNKNOWN"));
      switch (mode)
      {
        case access_mode::read:
        case access_mode::rw:
          {
            double dep_available = msi.when_available(device_id, dep);
            STF_DEBUG("DEBUG_HEFT_DATA:   - Dep '%s': available at %.3f ms\n", 
                      dep.get_symbol().c_str(), dep_available);
            data_available = ::std::max(data_available, dep_available);
          }
          break;
        default:
          break;
      }
    }
    
    STF_DEBUG("DEBUG_HEFT_DATA:   - Max data_available: %.3f ms, gpu_load: %.3f ms\n", 
              data_available, when_can_start);

    double possible_start = ::std::max(when_can_start, data_available);
    double end            = possible_start + task_cost;
    
    STF_DEBUG("DEBUG_HEFT_DATA:   - Start: %.3f ms, End: %.3f ms (cost: %.3f ms)\n",
              possible_start, end, task_cost);

    return end;
  }

  void write_schedule_file(const char* schedule_file) const
  {
    ::std::ofstream file(schedule_file);
    if (!file)
    {
      ::std::cerr << "Failed to write to heft schedule file '" << schedule_file << "'.\n";
      return;
    }

    for (const auto& [device_id, mapping_id] : schedule)
    {
      file << mapping_id << "," << device_id << '\n';
    }
  }

  ::std::vector<double> gpu_loads; // TODO: is it better to use a ::std::array<double, 8>?
  task_statistics& statistics = task_statistics::instance();
  msi_protocol msi;
  schedule_t schedule;
  const int num_samples     = 5;
  const double default_cost = 0.5;
};

/**
 * @brief Holds idle power consumption data for different GPU frequencies.
 *
 * This class is a singleton and reads a CSV file with the format:
 * frequency_mhz,idle_power_w
 */
class gpu_idle_power_profile
{
public:
  // Get the singleton instance
  static gpu_idle_power_profile& instance()
  {
    static gpu_idle_power_profile inst;
    return inst;
  }

  // Delete copy and move constructors
  gpu_idle_power_profile(const gpu_idle_power_profile&) = delete;
  void operator=(const gpu_idle_power_profile&) = delete;

  // Read the idle power profile from a file
  void read_profile_file(const char* filename)
  {
    ::std::ifstream file(filename);
    EXPECT(file, "Failed to open idle power profile file: '", filename, "'.");

    ::std::string line;
    // Skip header line
    ::std::getline(file, line);
    
    int line_num = 1;
    while (::std::getline(file, line))
    {
      if (line.empty() || line[0] == '#') { continue; }
      ::std::stringstream ss(line);
      ::std::string cell;
      int freq_mhz;
      double idle_power;

      ::std::getline(ss, cell, ','); 
      freq_mhz = ::std::stoi(cell);
      ::std::getline(ss, cell, ','); 
      idle_power = ::std::stod(cell);

      freq_to_idle_power[freq_mhz] = idle_power;
      line_num++;
    }
    
    file_read = true;
    STF_DEBUG("DEBUG_IDLE_POWER: Loaded %zu idle power entries from '%s'\n", 
              freq_to_idle_power.size(), filename);
  }

  // Get idle power for a specific frequency
  // If exact frequency not found, returns linear interpolation between nearest frequencies
  double get_idle_power(int freq_mhz) const
  {
    if (!file_read)
    {
      return 27.0; // Default fallback
    }

    auto it = freq_to_idle_power.find(freq_mhz);
    if (it != freq_to_idle_power.end())
    {
      return it->second;
    }

    // Frequency not found - interpolate between nearest values
    if (freq_to_idle_power.empty())
    {
      return 27.0; // Fallback
    }

    // Find closest lower and higher frequencies
    int lower_freq = -1;
    int upper_freq = -1;
    double lower_power = 0.0;
    double upper_power = 0.0;

    for (const auto& [f, p] : freq_to_idle_power)
    {
      if (f < freq_mhz && (lower_freq == -1 || f > lower_freq))
      {
        lower_freq = f;
        lower_power = p;
      }
      if (f > freq_mhz && (upper_freq == -1 || f < upper_freq))
      {
        upper_freq = f;
        upper_power = p;
      }
    }

    // Interpolate if we have both bounds
    if (lower_freq != -1 && upper_freq != -1)
    {
      double ratio = static_cast<double>(freq_mhz - lower_freq) / (upper_freq - lower_freq);
      return lower_power + ratio * (upper_power - lower_power);
    }

    // Use nearest value if only one bound exists
    if (lower_freq != -1) return lower_power;
    if (upper_freq != -1) return upper_power;

    return 27.0; // Final fallback
  }

  bool is_ready() const { return file_read; }

private:
  gpu_idle_power_profile() : file_read(false) {}

  ::std::unordered_map<int, double> freq_to_idle_power;
  bool file_read = false;
};

/**
 * @brief Holds profiling data for task execution time and power at various GPU and Memory frequencies.
 *
 * This class is a singleton and reads a CSV file with the format:
 * mapping_id,device_id,gpu_freq_mhz,mem_freq_mhz,execution_time_ms,average_power_watts
 */
class task_energy_statistics
{
public:
  // Data point for a specific frequency pair
  struct ProfiledPoint
  {
    int gpu_frequency_mhz;
    int mem_frequency_mhz;
    double execution_time_ms;
    double average_power_watts;
  };

  // Get the singleton instance
  static task_energy_statistics& instance()
  {
    static task_energy_statistics inst;
    return inst;
  }

  // Delete copy and move constructors
  task_energy_statistics(const task_energy_statistics&) = delete;
  void operator=(const task_energy_statistics&)       = delete;

  // Read the profiling data from a file
  void read_statistics_file(const char* filename)
  {
    ::std::ifstream file(filename);
    EXPECT(file, "Failed to open energy statistics file: '", filename, "'.");

    int line_num = 0;
    for (::std::string line; ::std::getline(file, line); ++line_num)
    {
      if (line.empty() || line[0] == '#') { continue; }
      ::std::stringstream ss(line);
      ::std::string cell;
      ::std::string symbol;
      int dev_id, gpu_freq, mem_freq;
      double time, power;

      ::std::getline(ss, cell, ','); symbol = cell;
      ::std::getline(ss, cell, ','); dev_id     = ::std::stoi(cell);
      ::std::getline(ss, cell, ','); gpu_freq   = ::std::stoi(cell);
      ::std::getline(ss, cell, ','); mem_freq   = ::std::stoi(cell);
      ::std::getline(ss, cell, ','); time       = ::std::stod(cell);
      ::std::getline(ss, cell, ','); power      = ::std::stod(cell);

      profiles[symbol][dev_id].push_back({gpu_freq, mem_freq, time, power});
    }
    file_read = true;
  }

  // Get the vector of profile points for a given task and device
  const ::std::vector<ProfiledPoint>& get_task_profiles(const task& t, int device_id) const
  {
    static const ::std::vector<ProfiledPoint> empty_vector; // Return this if not found
    
    // auto task_it = profiles.find(t.get_mapping_id());
    auto task_it = profiles.find(t.get_symbol());
    if (task_it == profiles.end())
    {
      return empty_vector;
    }

    auto device_it = task_it->second.find(device_id);
    if (device_it == task_it->second.end())
    {
      return empty_vector;
    }

    return device_it->second;
  }
  
  // Get profiles by symbol string (for rank calculation without task object)
  const ::std::vector<ProfiledPoint>& get_profiles_by_symbol(const ::std::string& symbol, int device_id) const
  {
    static const ::std::vector<ProfiledPoint> empty_vector;
    
    auto task_it = profiles.find(symbol);
    if (task_it == profiles.end())
    {
      return empty_vector;
    }

    auto device_it = task_it->second.find(device_id);
    if (device_it == task_it->second.end())
    {
      return empty_vector;
    }

    return device_it->second;
  }

  bool is_ready() const { return file_read; }

private:
  // task_energy_statistics() = default;
  task_energy_statistics() : file_read(false) {}

  // mapping_id -> device_id -> vector of (gpu_freq, mem_freq, time, power) points
  // using ProfileData = ::std::unordered_map<
  //     mapping_id_t,
  //     ::std::unordered_map<int, ::std::vector<ProfiledPoint>>,
  //     hash<mapping_id_t> 
  // >;
  using ProfileData = ::std::unordered_map<
      ::std::string,
      ::std::unordered_map<int, ::std::vector<ProfiledPoint>>
  >;
  ProfileData profiles{};
  bool file_read = false;
};

  class energy_aware_scheduler : public scheduler
  {
private:
  // Use HEFT's proven MSI protocol (identical implementation)
  class energy_msi_protocol {
  public:
    struct data_timing {
      double ready_time;    // Total arrival time at destination
      double transfer_time; // Duration of the transfer on the bus
    };
    
    energy_msi_protocol(int num_devices, ::std::vector<unsigned int>* = nullptr)
        : num_devices(num_devices)
    {}  

    data_timing when_available(int device_id, const task_dep_untyped& dep)
    {
      auto& info = get_symbol_info(dep.get_symbol());
      const ::std::pair<msi_state, double>& device_info = info[device_id];

      msi_state device_state = device_info.first;
      switch (device_state)
      {
        case msi_state::modified:
        case msi_state::shared:
          // return device_info.second;
          return {device_info.second, 0.0};
        default:
          break;
      }

      // double earliest = get_earliest(dep);
      // return earliest;
      return get_earliest(dep);
    }

    void update_msi_for_dep(int device_id, const task_dep_untyped& dep, double task_end, double dep_available_time)
    {
      const ::std::string& symbol = dep.get_symbol();
      const access_mode mode      = dep.get_access_mode();

      auto& info                                  = get_symbol_info(symbol);
      ::std::pair<msi_state, double>& device_info = info[device_id];

      STF_DEBUG("DEBUG_HEFT_DATA: device_info: state=%s, ready_time=%.3f ms\n",
                (device_info.first == msi_state::modified ? "MODIFIED" :
                 device_info.first == msi_state::shared ? "SHARED" : "INVALID"),
                device_info.second);
      STF_DEBUG("DEBUG_HEFT_DATA:   - Updating dep '%s' on Device %d (mode: %s)\n",
                symbol.c_str(), device_id,
                (mode == access_mode::read ? "READ" :
                 mode == access_mode::rw ? "RW" : "UNKNOWN"));

      // Update local state first
      switch (device_info.first)
      {
        case msi_state::modified:
          device_info.second = task_end;
          break;
        case msi_state::shared:
          if (mode != access_mode::read)
          {
            device_info.first  = msi_state::modified;
            device_info.second = task_end;
          }
          break;
        case msi_state::invalid:
          if (mode == access_mode::read)
          {
            device_info.first  = msi_state::shared;
            // device_info.second = get_earliest(dep);
            // FIX: Use the calculated time instead of calling get_earliest() recursively.
            device_info.second = dep_available_time;
          }
          else
          {
            device_info.first  = msi_state::modified;
            device_info.second = task_end;            
          }
          break;
      }
      STF_DEBUG("DEBUG_HEFT_DATA:     - Dep '%s' set to %s on Device %d, ready at %.3f ms\n",
                symbol.c_str(), 
                (device_info.first == msi_state::modified ? "MODIFIED" :
                 device_info.first == msi_state::shared ? "SHARED" : "INVALID"),
                device_id, device_info.second);

      for (int i = 0; i < num_devices; i++)
      {
        if (i == device_id) // already updated
        {
          continue;
        }

        ::std::pair<msi_state, double>& i_info = info[i];

        msi_state state = i_info.first;
        switch (state)
        {
          case msi_state::modified:
            if (mode == access_mode::read)
            {
              i_info.first = msi_state::shared;
            }
            else
            {
              i_info.first  = msi_state::invalid;
              i_info.second = -1.0;
            }
            break;
          case msi_state::shared:
            if (mode != access_mode::read)
            {
              i_info.first  = msi_state::invalid;
              i_info.second = -1.0;
            }
            break;
          default:
            assert(state == msi_state::invalid);
            break;
        }
      }
    }

  private:
    enum class msi_state : unsigned int
    {
      modified = 0,
      shared = 1,
      invalid = 2
    };

    int num_devices;
    const double bandwidth = 208 * 1e5; // Hardcoded Bytes/ms
    using cache_state = ::std::vector<::std::pair<msi_state, double>>;
    ::std::unordered_map<::std::string, cache_state> cache;

    cache_state& get_symbol_info(const ::std::string& symbol)
    {
      auto it = cache.find(symbol);
      if (it == cache.end())
      {
        cache_state state(num_devices, ::std::make_pair(msi_state::invalid, -1.0));
        cache.emplace(symbol, mv(state));
        it = cache.find(symbol);
      }

      return it->second;
    }

    data_timing get_earliest(const task_dep_untyped& dep) const
    {
      const ::std::string& symbol = dep.get_symbol();
      const auto& info = cache.at(symbol);
      double earliest = ::std::numeric_limits<double>::max();

      bool found_one = false;

      double comm_cost = dep.get_data_footprint() / bandwidth;

      for (int i = 0; i < num_devices; i++)
      {
        const ::std::pair<msi_state, double>& device_info = info[i];
        if (device_info.first != msi_state::invalid)
        {
          found_one = true;
          // earliest = ::std::min(earliest, device_info.second + comm_cost);
          // The time data is ready at source + the transfer time
          double arrival = device_info.second + comm_cost;
          if (arrival < earliest) {
              earliest = arrival;
          }
        }
      }

      if (!found_one)
      {
        // earliest = comm_cost;
        return{comm_cost, comm_cost};
      }

      // return earliest;
      return {earliest, comm_cost};
    }
  };

public:
  energy_aware_scheduler()
      : gpu_loads(num_devices, 0.0)
      , max_mem_freq_mhz(num_devices, 0)
      , msi(num_devices, &max_mem_freq_mhz)
  {
    STF_DEBUG("DEBUG_SCHEDULER: Starting constructor for energy_aware_scheduler.\n");

    last_gpu_freq_mhz.resize(num_devices, -1);
    last_mem_freq_mhz.resize(num_devices, -1);
    last_power_watts.resize(num_devices, -1.0);
    max_mem_freq_mhz.resize(num_devices, 0);
    dvfs_estimators.resize(num_devices);
    STF_DEBUG("DEBUG_SCHEDULER: State vectors resized for %d devices.\n", num_devices);

    STF_DEBUG("DEBUG_SCHEDULER: Initializing DVFS estimators and frequency tuners...\n");
    for (int i = 0; i < num_devices; ++i)
    {
      // Create GPU-specific DVFS transition estimator
      dvfs_estimators[i] = create_dvfs_estimator(i);
      STF_DEBUG("DEBUG_SCHEDULER:   - Device %d: Using %s DVFS estimator\n", 
                i, dvfs_estimators[i]->get_gpu_model());
      
      auto* tuner = GpuFrequencyTuner::get_global_tuner(i);
      if (!tuner) {
        STF_DEBUG("DEBUG_SCHEDULER:   - ERROR: Failed to get global tuner for device %d.\n", i);
        // max_mem_freq_mhz[i] = 1215; // Fallback
        continue;
      }
      STF_DEBUG("DEBUG_SCHEDULER:   - Got global tuner for device %d.\n", i);
      
      // // Query the maximum memory frequency for this device
      // auto supported_mem_freqs = tuner->getSupportedMemFrequencies();
      // if (!supported_mem_freqs.empty()) {
      //   max_mem_freq_mhz[i] = *::std::max_element(supported_mem_freqs.begin(), supported_mem_freqs.end());
      //   STF_DEBUG("DEBUG_SCHEDULER:   - Max memory frequency for device %d: %u MHz\n", i, max_mem_freq_mhz[i]);
      // } else {
      //   // Fallback to a conservative default if we can't query
      //   max_mem_freq_mhz[i] = 1215;
      //   STF_DEBUG("DEBUG_SCHEDULER:   - WARNING: Could not query max memory frequency for device %d, using default %u MHz\n", i, max_mem_freq_mhz[i]);
      // }
    }
    STF_DEBUG("DEBUG_SCHEDULER: DVFS estimators and frequency tuners initialized successfully.\n");

    STF_DEBUG("DEBUG_SCHEDULER: Reading environment variables...\n");
    const char* filename = getenv("CUDASTF_ENERGY_STATISTICS");
    EXPECT(filename, "CUDASTF_SCHEDULE set to 'energy_aware' but CUDASTF_ENERGY_STATISTICS is unset.");
    STF_DEBUG("DEBUG_SCHEDULER:   - CUDASTF_ENERGY_STATISTICS = %s\n", filename);

    statistics.read_statistics_file(filename);
    STF_DEBUG("DEBUG_SCHEDULER: Energy statistics file parsed successfully.\n");

    const char* energy_weight_str = getenv("CUDASTF_ENERGY_WEIGHT");
    if (energy_weight_str)
    {
      weight_energy = ::std::stod(energy_weight_str);
    }
    
    const char* time_weight_str = getenv("CUDASTF_TIME_WEIGHT");
    if (time_weight_str)
    {
      weight_time = ::std::stod(time_weight_str);
    }
    
    const char* slack_tolerance_str = getenv("CUDASTF_SLACK_TOLERANCE");
    if (slack_tolerance_str)
    {
      slack_tolerance = ::std::stod(slack_tolerance_str);
      STF_DEBUG("DEBUG_SCHEDULER:   - Using CUDASTF_SLACK_TOLERANCE = %.2f\n", slack_tolerance);
    }
    
    // const char* idle_power_str = getenv("CUDASTF_IDLE_POWER_WATTS");
    // if (idle_power_str)
    // {
    //   idle_power_watts = ::std::stod(idle_power_str);
    //   STF_DEBUG("DEBUG_SCHEDULER:   - Using CUDASTF_IDLE_POWER_WATTS = %.1f W\n", idle_power_watts);
    // }
    
    // Load idle power profile if provided
    const char* idle_power_profile = getenv("CUDASTF_IDLE_POWER_PROFILE");
    if (idle_power_profile)
    {
      gpu_idle_power_profile::instance().read_profile_file(idle_power_profile);
      STF_DEBUG("DEBUG_SCHEDULER:   - Loaded idle power profile from '%s'\n", idle_power_profile);
    }

    // Load task DAG from DOT file for rank-based scheduling
    const char* dag_file = getenv("CUDASTF_TASK_DAG");
    if (dag_file)
    {
      STF_DEBUG("DEBUG_SCHEDULER: Loading task DAG from '%s'...\n", dag_file);
      parse_dot_file(dag_file);
      initialize_ranks_from_dot();
      deft_r_build_state();
    }
    else
    {
      STF_DEBUG("DEBUG_SCHEDULER: No CUDASTF_TASK_DAG specified, rank-based scheduling disabled\n");
    }

    // Note: Frequency tuner workers will be activated on first task scheduling
    // to avoid false idle detection during data initialization

    STF_DEBUG("DEBUG_SCHEDULER: Constructor finished successfully.\n");
  }

  ::std::pair<exec_place, bool> schedule_task(const task& t) override
  {
    // Activate frequency tuners on first task scheduling (lazy activation)
    if (!frequency_tuners_activated)
    {
      STF_DEBUG("DEBUG_SCHEDULER: First task detected - activating frequency tuner workers for %d devices...\n", num_devices);
      for (int i = 0; i < num_devices; ++i)
      {
        auto* tuner = GpuFrequencyTuner::get_global_tuner(i);
        if (tuner) {
          tuner->activate();
          STF_DEBUG("DEBUG_SCHEDULER: Activated tuner for device %d\n", i);
        } else {
          STF_DEBUG("DEBUG_SCHEDULER: WARNING - No tuner for device %d\n", i);
        }
      }
      frequency_tuners_activated = true;
    }

    // Mark all devices alive during scheduling to prevent false idle detection
    // This is needed because tasks may still be executing asynchronously on GPUs
    // while the scheduler is computing the next task assignment
    // for (int i = 0; i < num_devices; ++i)
    // {
    //   auto* tuner = GpuFrequencyTuner::get_global_tuner(i);
    //   if (tuner) {
    //     tuner->markAlive();
    //   }
    // }

    auto sched_start_time = ::std::chrono::high_resolution_clock::now();

    STF_DEBUG("\n========== SCHEDULING TASK '%s' (ID: %u) ==========\n",
              t.get_symbol().c_str(), t.get_mapping_id());
    STF_DEBUG("Accumulated exec energy: %.3f mJ, idle energy: %.3f mJ\n",
              total_accumulated_energy, total_accumulated_idle_energy);
    
    // Calculate task urgency from critical path analysis
    double task_slack = get_task_slack(t);
    STF_DEBUG("Task slack: %.3f (0.0=most critical)\n", task_slack);
    double effective_slack = task_slack;
    // if (task_slack > 0 && slack_tolerance > 0) {
    //   task_slack += slack_tolerance * critical_path_length;
    // }
    
    // Calculate current system state
    double current_sys_finish = *::std::max_element(gpu_loads.begin(), gpu_loads.end());
    STF_DEBUG("Current system finish time: %.3f ms\n", current_sys_finish);
    
    // Track best configuration found
    double best_cost = ::std::numeric_limits<double>::max();
    int best_device = -1;
    int best_gpu_frequency = -1;
    int best_mem_frequency = -1;
    double best_finish_time = ::std::numeric_limits<double>::max();
    double best_start_time = 0.0;
    double best_total_energy = 0.0;
    double best_power_watts = 0.0;
    double best_future_idle = 0.0;
    double best_idle_deduction = 0.0;
    double exec_time_baseline = 0.0;
    bool best_slack_feasible = false;
    double best_earliest_start_time = 0.0;
    double best_transition_cost = 0.0;
    const double epsilon = 1e-6; // Tolerance for "identical" metrics
    const double time_epsilon = 1e-3; // Tolerance for time comparisons
    const double CP_PENALTY = 1e6; // Large penalty for critical path tasks

    // ========== OPTIMIZED TWO-PHASE SCHEDULING ==========
    // Phase 1: Select best device based on earliest_start_time (frequency-independent)
    // Phase 2: Select best frequency for the chosen device

    // Store per-device earliest start times and transfer energies
    struct DeviceInfo {
      double earliest_start_time;
      double data_available;
      double transfer_energy;
      double exec_time_baseline;
      bool has_profiles;
    };
    ::std::vector<DeviceInfo> device_info(num_devices);

    // Phase 1: Collect frequency-independent information for each device
    for (int current_device = 0; current_device < num_devices; current_device++)
    {
      STF_DEBUG("DEBUG_SCHEDULE_TASK: [Phase 1] Evaluating Device %d...\n", current_device);
      const auto& profiles = statistics.get_task_profiles(t, current_device);
      if (profiles.empty())
      {
        fprintf(stderr, "WARNING: No profiles for task '%s' on device %d\n",
            t.get_symbol().c_str(), current_device);
        device_info[current_device].has_profiles = false;
        continue;
      }
      device_info[current_device].has_profiles = true;
      
      if (last_gpu_freq_mhz[current_device] == -1 || last_mem_freq_mhz[current_device] == -1)
      {
        STF_DEBUG("DEBUG_SCHEDULE_TASK:   - First time seeing device %d. Querying its current state...\n", current_device);
        // Use the global tuner to query current state
        auto* tuner = GpuFrequencyTuner::get_global_tuner(current_device);
        if (tuner) {
          FreqPair initial_freqs = tuner->getCurrentFrequencies();
          last_gpu_freq_mhz[current_device] = initial_freqs.gpu_mhz;
          last_mem_freq_mhz[current_device] = initial_freqs.mem_mhz;
          STF_DEBUG("DEBUG_SCHEDULE_TASK:   - Initial state for device %d: GPU=%u MHz, MEM=%u MHz\n",
                  current_device, last_gpu_freq_mhz[current_device], last_mem_freq_mhz[current_device]);
        } else {
          STF_DEBUG("DEBUG_SCHEDULE_TASK:   - WARNING: Could not get global tuner for device %d\n", current_device);
        }
      }

      // First pass: Find the maximum GPU frequency and its execution time (baseline)
      int max_gpu_freq = 0;
      for (const auto& profile : profiles) {
        if (profile.gpu_frequency_mhz > max_gpu_freq) {
          max_gpu_freq = profile.gpu_frequency_mhz;
          exec_time_baseline = profile.execution_time_ms;
        }
      }
      STF_DEBUG("DEBUG_SCHEDULE_TASK:   - Baseline: max GPU freq = %d MHz, exec time = %.3f ms\n",
                max_gpu_freq, exec_time_baseline);
      
      // DEFT-R: the working tree's static entry-node trigger (evaluated here, per device) is removed; the Eq. (8)
      // cap is applied after device selection with T_baseline of the selected device d*
      
      double data_available = 0.0;
      // size_t total_data_footprint = 0;     
      // Calculate when data will be available and accumulate total data footprint
      // Note: Data transfers happen at CURRENT memory frequency (before frequency change)
      // for (const auto& dep : t.get_task_deps())
      // {
      //   if (dep.get_access_mode() == access_mode::read || dep.get_access_mode() == access_mode::rw)
      //   {
      //     STF_DEBUG("DEBUG_FOOTPRINT: Dependency %s: footprint = %zu bytes\n",
      //       dep.get_symbol().c_str(), dep.get_data_footprint());
      //     data_available = ::std::max(data_available, 
      //       msi.when_available(current_device, dep));
      //     total_data_footprint += dep.get_data_footprint();
      //   }
      // }

      double transfer_energy = 0.0;
      const auto& deps = t.get_task_deps();
      // STF_DEBUG("DEBUG_SCHEDULE_TASK: Task '%s' on Device %d:\n", t.get_symbol().c_str(), current_device);
      for (const auto& dep : deps)
      {
        access_mode mode = dep.get_access_mode();
        // STF_DEBUG("DEBUG_SCHEDULE_TASK:   - Dep '%s' (mode: %s)\n", 
        //           dep.get_symbol().c_str(),
        //           (mode == access_mode::read ? "READ" : 
        //           mode == access_mode::rw ? "RW" : "UNKNOWN"));
        switch (mode)
        {
          case access_mode::read:
          case access_mode::rw:
            {
              auto dep_available = msi.when_available(current_device, dep);
              STF_DEBUG("DEBUG_SCHEDULE_TASK:   - Dep '%s': available at %.3f ms, transfer time = %.3f ms\n", 
                        dep.get_symbol().c_str(), dep_available.ready_time, dep_available.transfer_time);
              data_available = ::std::max(data_available, dep_available.ready_time);
              if( gpu_loads[current_device] > dep_available.ready_time){
                  // GPU busy when data arrives
                  STF_DEBUG("DEBUG_SCHEDULE_TASK:   - GPU busy when data arrives, no idle energy for transfer. gpu_load = %.3f ms, dep_available = %.3f ms\n", gpu_loads[current_device], dep_available.ready_time);
              }
              else{
                  // GPU idle during transfer
                  STF_DEBUG("DEBUG_SCHEDULE_TASK:   - GPU idle during transfer, adding idle energy for transfer. gpu_load = %.3f ms, dep_available = %.3f ms\n", gpu_loads[current_device], dep_available.ready_time);
                  double transfer_time = ::std::min(dep_available.ready_time - gpu_loads[current_device], dep_available.transfer_time);
                  transfer_energy += transfer_time * gpu_idle_power_profile::instance().get_idle_power(last_gpu_freq_mhz[current_device]);
                  STF_DEBUG("DEBUG_SCHEDULE_TASK:   - Transfer time contributing to idle energy: %.3f ms, transfer energy so far: %.3f mJ\n", 
                            transfer_time, transfer_energy);
              }
            }
            break;
          default:
            break;
        }
      }
      STF_DEBUG("DEBUG_SCHEDULE_TASK:   - Data available at: %.3f ms, Total transfer energy: %.3f mJ\n", data_available, transfer_energy);

      // Store device info for Phase 2
      double earliest_start_time = ::std::max(gpu_loads[current_device], data_available);
      device_info[current_device].earliest_start_time = earliest_start_time;
      device_info[current_device].data_available = data_available;
      device_info[current_device].transfer_energy = transfer_energy;
      device_info[current_device].exec_time_baseline = exec_time_baseline;

      STF_DEBUG("DEBUG_SCHEDULE_TASK: [Phase 1] Device %d: earliest_start_time = %.3f ms\n",
                current_device, earliest_start_time);
    } // End Phase 1 device loop

    // Phase 2: Select best device based on earliest_start_time
    int selected_device = -1;
    double best_device_earliest_start = ::std::numeric_limits<double>::max();

    for (int d = 0; d < num_devices; d++) {
      if (!device_info[d].has_profiles) continue;

      if (device_info[d].earliest_start_time < best_device_earliest_start - time_epsilon) {
        best_device_earliest_start = device_info[d].earliest_start_time;
        selected_device = d;
      }
    }

    EXPECT(selected_device >= 0, "No valid device found for task ", t.get_symbol());
    STF_DEBUG("DEBUG_SCHEDULE_TASK: [Phase 2] Selected Device %d with earliest_start_time = %.3f ms\n",
              selected_device, best_device_earliest_start);

    // Phase 3: Select best frequency for the selected device
    const auto& selected_profiles = statistics.get_task_profiles(t, selected_device);
    exec_time_baseline = device_info[selected_device].exec_time_baseline;
    double data_available = device_info[selected_device].data_available;
    double transfer_energy = device_info[selected_device].transfer_energy;

    // DEFT-R: Eq. (8) at the decision point = earliest start of this task on d* (model time)
    deft_r_decision deft_r_rec{};
    deft_r_rec.id = static_cast<unsigned int>(t.get_mapping_id());
    deft_r_rec.symbol = t.get_symbol();
    deft_r_rec.device = selected_device;
    deft_r_rec.decision_ms = device_info[selected_device].earliest_start_time;
    deft_r_rec.ready = deft_r::ready_count(deft_r_state, static_cast<int>(deft_r_rec.id), deft_r_rec.decision_ms);
    deft_r_rec.cap = deft_r::cap_active(deft_r_rec.ready, num_devices);
    deft_r_rec.slack_ms = task_slack;
    deft_r_rec.baseline_ms = exec_time_baseline;
    effective_slack = deft_r::effective_slack(task_slack, exec_time_baseline, deft_r_rec.cap, deft_r_kappa);
    deft_r_rec.effective_slack_ms = effective_slack;
    deft_r_rec.previous_mhz = last_gpu_freq_mhz[selected_device];

    for (const auto& profile : selected_profiles)
      {
        STF_DEBUG("DEBUG_SCHEDULE_TASK: [Phase 3]   - Evaluating Freqs (GPU: %d MHz, MEM: %d MHz)...\n",
                    profile.gpu_frequency_mhz, profile.mem_frequency_mhz);

        double current_transition_cost = 0.0;
        double transition_energy = 0.0;

        double exec_time = profile.execution_time_ms;
        double power     = profile.average_power_watts;

        // Only apply a penalty if a frequency has been set before (i.e., not the very first task on this GPU)
        // and the candidate frequency is different from the last-used frequency.
        STF_DEBUG("DEBUG_SCHEDULE_TASK:       - Last GPU freq on device %d: %d MHz, Last MEM freq: %d MHz\n",
                selected_device, last_gpu_freq_mhz[selected_device], last_mem_freq_mhz[selected_device]);
        bool needs_transition = profile.gpu_frequency_mhz != last_gpu_freq_mhz[selected_device] ||
             profile.mem_frequency_mhz != last_mem_freq_mhz[selected_device];
        if (needs_transition)
        {
          // Use GPU-specific DVFS estimator to calculate transition cost
          current_transition_cost = (dvfs_estimators[selected_device]->estimate_transition_time(
            last_gpu_freq_mhz[selected_device],
            profile.gpu_frequency_mhz
          ) ) / 1000.0; // Convert microseconds to milliseconds

          // Estimate power during transition as average of old and new states
          // Use cached power from last scheduled configuration
          double transition_power = 0.0;
          // if(last_gpu_freq_mhz[selected_device] != -1){
          double idle_power_old = gpu_idle_power_profile::instance().get_idle_power(last_gpu_freq_mhz[selected_device]);
          double idle_power_target = gpu_idle_power_profile::instance().get_idle_power(profile.gpu_frequency_mhz);
          transition_power = (idle_power_old + idle_power_target) / 2.0;
          // }
          // else{
          //   transition_power = gpu_idle_power_profile::instance().get_idle_power(profile.gpu_frequency_mhz);
          // }
          transition_energy = current_transition_cost * transition_power;
          STF_DEBUG("DEBUG_SCHEDULE_TASK:       - Transition cost: %.3f ms (from %d to %d MHz), transition power: %.3f W\n",
                    current_transition_cost, last_gpu_freq_mhz[selected_device], profile.gpu_frequency_mhz, transition_power);
        }
        else
        {
          STF_DEBUG("DEBUG_SCHEDULE_TASK:       - No frequency transition needed.\n");
        }

        double current_earliest_start_time = ::std::max((gpu_loads[selected_device]), data_available);
        // Note: transfer_wait is the time the task has to wait for data transfer to complete if GPU is busy
        // double transfer_wait = ::std::max(0.0, data_available - gpu_loads[selected_device]);
        // transfer_energy = transfer_wait * gpu_idle_power_profile::instance().get_idle_power(last_gpu_freq_mhz[selected_device]);
        // Incorporate the transition cost into the start time calculation.
        // The transition can begin once the GPU is free. The task itself can start only after the transition is complete AND its data is available.
        double frequency_stable_at = gpu_loads[selected_device] + current_transition_cost;
        // Note the fact that the CPU will issue the "tuner.setfrequency" and "data transfer" commands sequentially in stream_task.cuh, but the GPU will execute them in parallel, and the true start time of the kernel will be determined by the "critical path"—whichever of the two prerequisite operations finishes last. The two things are happening simultaneously on different pieces of silicon:
        // The Power Management Hardware is still busy physically changing the clock frequencies (the slow process).
        // The Copy Engine is independently and concurrently moving data from one place to another.
        double start_time          = ::std::max(frequency_stable_at, data_available);
        double finish_time = start_time + exec_time;
        STF_DEBUG("DEBUG_SCHEDULE_TASK:       - Task start time: %.3f ms, finish time: %.3f ms\n",
                    start_time, finish_time);
        
        // Calculate total energy: execution + transition + data transfer
        double exec_energy = exec_time * power;
        double total_energy = exec_energy + transition_energy + transfer_energy;
        STF_DEBUG("DEBUG_SCHEDULE_TASK:       - ExecEnergy: %.3f mJ (time: %.3f ms, power: %.3f W), TransitionEnergy: %.3f mJ,  TransferEnergy: %.3f mJ, total Energy: %.3f mJ\n",
                    exec_energy, exec_time, power, transition_energy, transfer_energy, total_energy);
        
        // Project what system state would be if we choose this configuration
        double current_sys_finish = *::std::max_element(gpu_loads.begin(), gpu_loads.end());
        ::std::vector<double> projected_loads(num_devices);
        for (int d = 0; d < num_devices; d++) {
          projected_loads[d] = (d == selected_device) ? finish_time : gpu_loads[d];
        }
        double new_sys_finish = *::std::max_element(projected_loads.begin(), projected_loads.end());
        STF_DEBUG("DEBUG_SCHEDULE_TASK:         - Projected New Critical Path: %.3f ms (from %.3f ms)\n",
                  new_sys_finish, current_sys_finish);
/*
        // Calculate future idle energy from current_sys_finish to new_sys_finish
        double future_idle = 0.0;
        double tail_correction = 0.0;
        if (new_sys_finish > current_sys_finish) {
          for (int d = 0; d < num_devices; d++) {
            if (projected_loads[d] < new_sys_finish) {
              double future_idle_time = new_sys_finish - ::std::max(projected_loads[d], current_sys_finish);
              future_idle += future_idle_time * gpu_idle_power_profile::instance().get_idle_power(
                (d == selected_device) ? profile.gpu_frequency_mhz : last_gpu_freq_mhz[d]);
              // STF_DEBUG("DEBUG_SCHEDULE_TASK:         - Dev %d: projected_load=%.3f ms, future_idle_time=%.3f ms, energy=%.3f mJ\n",
              //           d, projected_loads[d], future_idle_time, future_idle_time * gpu_idle_power_profile::instance().get_idle_power((d == current_device) ? profile.gpu_frequency_mhz : last_gpu_freq_mhz[d]));
            }
          }
        }
        else{
          double tail_duration = current_sys_finish - finish_time;
          tail_correction = tail_duration * (gpu_idle_power_profile::instance().get_idle_power(profile.gpu_frequency_mhz) -
                            gpu_idle_power_profile::instance().get_idle_power(last_gpu_freq_mhz[selected_device]));
          // STF_DEBUG("DEBUG_SCHEDULE_TASK:         - No future idle added. Tail correction: %.3f mJ (tail duration: %.3f ms, old idle power: %.3f W, new idle power: %.3f W)\n",
          //           tail_correction, tail_duration,
          //           gpu_idle_power_profile::instance().get_idle_power(last_gpu_freq_mhz[selected_device]),
          //           gpu_idle_power_profile::instance().get_idle_power(profile.gpu_frequency_mhz));
        }
        // STF_DEBUG("DEBUG_SCHEDULE_TASK:         - Future idle energy: %.3f mJ\n", future_idle);

        // Calculate how much of this task's duration was already "pre-paid"
        // as idle energy in total_accumulated_idle_energy.
        double overlap_start = start_time;
        double overlap_end   = ::std::min(current_sys_finish, finish_time);
        double overlap_duration = ::std::max(0.0, overlap_end - overlap_start);

        // The energy displacement
        double idle_energy_to_subtract = overlap_duration * gpu_idle_power_profile::instance().get_idle_power(last_gpu_freq_mhz[selected_device]);
        
        //Total system energy = past exec + past idle + this task exec + future idle
        double total_system_energy = total_accumulated_energy + total_accumulated_idle_energy + total_energy - idle_energy_to_subtract +
                                     tail_correction +
                                     future_idle; 
        
        STF_DEBUG("DEBUG_SCHEDULE_TASK:         - Total system energy breakdown:\n");
        STF_DEBUG("DEBUG_SCHEDULE_TASK:           Past exec: %.3f mJ\n", total_accumulated_energy);
        STF_DEBUG("DEBUG_SCHEDULE_TASK:           Past idle: %.3f mJ\n", total_accumulated_idle_energy);
        STF_DEBUG("DEBUG_SCHEDULE_TASK:           This task exec: %.3f mJ\n", total_energy);
        STF_DEBUG("DEBUG_SCHEDULE_TASK:           Idle energy subtracted due to overlap: %.3f mJ (overlap duration: %.3f ms, idle power: %.3f W)\n", idle_energy_to_subtract, overlap_duration, gpu_idle_power_profile::instance().get_idle_power(last_gpu_freq_mhz[selected_device]));
        STF_DEBUG("DEBUG_SCHEDULE_TASK:           Tail correction: %.3f mJ\n", tail_correction);
        STF_DEBUG("DEBUG_SCHEDULE_TASK:           Future idle: %.3f mJ\n", future_idle);
        STF_DEBUG("DEBUG_SCHEDULE_TASK:           TOTAL: %.3f mJ\n", total_system_energy);
*/
        double base_cost = 0.0;
        double delta_t_ms = ::std::max(0.0, exec_time - exec_time_baseline);

        // Adjust slack based on GPU contention: if avg_parallelism > num_gpus, reduce effective slack
        // This prevents slowdown when GPUs are the bottleneck
        // double throughput_factor = ::std::min(1.0, double(num_devices) / avg_dag_parallelism);
        // double effective_slack = task_slack * throughput_factor;

        bool slack_feasible = (delta_t_ms <= effective_slack);
        ++deft_r_rec.candidates;
        switch (deft_r::classify(delta_t_ms, task_slack, effective_slack))
        {
          case deft_r::rejection::none: ++deft_r_rec.feasible; break;
          case deft_r::rejection::slack: ++deft_r_rec.rejected_slack; break;
          case deft_r::rejection::cap: ++deft_r_rec.rejected_cap; break;
        }

        if(slack_feasible){
          base_cost = total_energy;
        }else{
          base_cost = total_energy + CP_PENALTY * (delta_t_ms - effective_slack);
        }
        STF_DEBUG("DEBUG_SCHEDULE_TASK:         - slack_feasible %d Task %u freq %d: ΔT=%.3f slack=%.3f energy=%.3f mJ\n",
                  slack_feasible, t.get_mapping_id(), profile.gpu_frequency_mhz, delta_t_ms, task_slack, base_cost);
        
        // Cost function (energy-time tradeoff)
        double current_cost = ::std::pow(base_cost, weight_energy) * ::std::pow(exec_time, weight_time);     
        STF_DEBUG("DEBUG_SCHEDULE_TASK:         - Cost breakdown: energy=%.3f, weight_energy=%.2f, exec time=%.3f, weight_time=%.2f, cost=%.3f\n",
                  base_cost, weight_energy, exec_time, weight_time, current_cost);       
         
        // // Calculate system idle power (sum of idle power from all OTHER GPUs)
        // double system_idle_power = 0.0;
        // for (int d = 0; d < num_devices; d++) {
        //   if (d != current_device) {
        //     // Use the frequency that will be active during this task's execution
        //     int freq = last_gpu_freq_mhz[d];
        //     if (freq > 0) {
        //       system_idle_power += gpu_idle_power_profile::instance().get_idle_power(freq);
        //     }
        //   }
        // }
        
        // // Urgency-based idle power penalty
        // // P(f) = Urgency × SystemIdlePower × Time_exec
        // double urgency_penalty = task_urgency * system_idle_power * exec_time;
        // STF_DEBUG("DEBUG_SCHEDULE_TASK:         - Urgency penalty calculation:\n");
        // STF_DEBUG("DEBUG_SCHEDULE_TASK:           System idle power (other GPUs): %.3f W\n", system_idle_power);
        // STF_DEBUG("DEBUG_SCHEDULE_TASK:           Urgency × IdlePower × ExecTime = %.3f × %.3f × %.3f = %.3f mJ\n",
        //           task_urgency, system_idle_power, exec_time, urgency_penalty);

        // double urgency_penalty = task_urgency * 26.8 * 4 * delta_t_ms; // 26.8 W idle power at 2040 MHz, 4 GPUs
        // STF_DEBUG("DEBUG_SCHEDULE_TASK:       - TEST Urgency penalty for slowdown over baseline: %.3f mJ (delta_t: %.3f ms)\n",
        //           urgency_penalty, delta_t_ms);
        
        // Combined cost with urgency penalty
        // double current_cost = base_cost + (urgency_penalty_weight * urgency_penalty);
        // STF_DEBUG("DEBUG_SCHEDULE_TASK:         - Cost = BaseCost + UrgencyWeight × Penalty\n");
        // STF_DEBUG("DEBUG_SCHEDULE_TASK:         - Cost = %.6f + %.2f × %.3f = %.6f\n",
        //           base_cost, urgency_penalty_weight, urgency_penalty, current_cost);


        bool better = false;
        bool current_delay_is_only_dvfs = (start_time - current_earliest_start_time <= current_transition_cost + time_epsilon);
        // Note: All candidates are on the same device (selected_device) in Phase 3

        // (1) Slack feasibility first
        if (slack_feasible != best_slack_feasible){
          better = slack_feasible;
        }
        // (2) Both slack-feasible OR both slack-infeasible
        else{
          // Since all candidates are on the same device, use energy-first logic for DVFS-only delays
          if (slack_feasible && best_slack_feasible) {
            STF_DEBUG("Same device, both slack-feasible\n");
            if (current_delay_is_only_dvfs) {
                better = (current_cost < best_cost - epsilon);
            } else {
                better = (start_time < best_start_time - time_epsilon) ||
                        (::std::abs(start_time - best_start_time) < time_epsilon &&
                          current_cost < best_cost - epsilon);
            }
          }
          // (3) Both slack-infeasible: fallback to cost
          else {
            better = (current_cost < best_cost - epsilon);
          }
        }

        // // Decision Logic with Tie-Breaker  
        // bool is_better_metric = (current_cost < best_cost - epsilon);
        // bool is_equivalent_metric = (::std::abs(current_cost - best_cost) < epsilon);
        // bool finishes_earlier = (finish_time < best_finish_time);

        // // Update best configuration if this one has lower cost
        // if (is_better_metric || (is_equivalent_metric && finishes_earlier)) {
        if(better){
            best_slack_feasible = slack_feasible;

            best_cost = current_cost;
            best_device = selected_device;
            best_gpu_frequency = profile.gpu_frequency_mhz;
            best_mem_frequency = profile.mem_frequency_mhz;

            best_earliest_start_time = current_earliest_start_time;
            best_transition_cost = current_transition_cost;
            best_start_time = start_time;
            best_finish_time = finish_time;

            STF_DEBUG("DEBUG_SCHEDULE_TASK: [Phase 3] - New BEST configuration found for Task %u: Device %d @ GPU %d MHz, MEM %d MHz\n",
                      t.get_mapping_id(), best_device, best_gpu_frequency, best_mem_frequency);
            STF_DEBUG("DEBUG_SCHEDULE_TASK: [Phase 3] - Start time: %.3f ms, Finish time: %.3f ms, Cost: %.6f\n",
                      best_start_time, best_finish_time, best_cost);

            best_total_energy = total_energy;
            best_power_watts = power;
            // best_future_idle = future_idle;
            // best_idle_deduction = idle_energy_to_subtract - tail_correction;
        }
      } // End Phase 3 frequency loop

    // ========== END OF OPTIMIZED TWO-PHASE SCHEDULING ==========
    //
    // OPTIMIZATION SUMMARY:
    // - Complexity reduced from O(num_devices × num_frequencies) to O(num_devices + num_frequencies)
    // - Phase 1: Find best device based on earliest_start_time (frequency-independent)
    // - Phase 2: Find best frequency for the selected device
    // - This is mathematically equivalent because:
    //   1. earliest_start_time = max(gpu_loads[d], data_available) is independent of frequency
    //   2. Cross-device comparisons use earliest_start_time (not frequency-dependent start_time)
    //   3. Within same device, all original energy/slack logic is preserved

    /*
    ========== ORIGINAL NESTED LOOP CODE (COMMENTED OUT FOR REFERENCE) ==========

    // Outer loop: Iterate over every possible GPU
    for (int current_device = 0; current_device < num_devices; current_device++)
    {
      // ... compute data_available, transfer_energy, exec_time_baseline ...

      // Inner loop: Iterate over every frequency pair option for this GPU
      for (const auto& profile : profiles)
      {
        // ... evaluate each (device, frequency) combination ...

        // Comparison logic included cross-device comparisons:
        // - Different devices: compare start_time (frequency-dependent)
        // - Same device: energy-first for DVFS delays, time-first otherwise

        if (better) {
          best_device = current_device;
          best_gpu_frequency = profile.gpu_frequency_mhz;
          // ...
        }
      }
    }

    ========== END OF ORIGINAL CODE ==========
    */

    // Validate that we found a valid configuration
    EXPECT(best_device >= 0, "No valid configuration found for task ", t.get_symbol());
    EXPECT(best_gpu_frequency > 0, "Invalid GPU frequencies selected");
    EXPECT(best_mem_frequency > 0, "Invalid MEM frequencies selected");
    
    // STF_DEBUG
    STF_DEBUG("========== TASK '%s' ID: %d SELECTED: Dev %d @ GPU %d MHz, MEM %d MHz, start %.3f ms, end %.3f ms ==========\n",
              t.get_symbol().c_str(), t.get_mapping_id(), best_device, best_gpu_frequency, best_mem_frequency, best_start_time, best_finish_time);
    
    // Store selected frequencies in task for later application during execution
    // if(best_gpu_frequency != last_gpu_freq_mhz[best_device] || best_mem_frequency != last_mem_freq_mhz[best_device]){
    //     STF_DEBUG("DEBUG_SCHEDULE_TASK:   - Scheduling task %u with GPU frequency change: %d MHz -> %d MHz\n",
    //               t.get_mapping_id(), last_gpu_freq_mhz[best_device], best_gpu_frequency);
    const_cast<task&>(t).set_scheduled_frequencies(best_gpu_frequency, best_mem_frequency);
    // }
    
    
    // Update accumulated execution energy
    total_accumulated_energy += best_total_energy;

    // Update accumulated idle energy
    total_accumulated_idle_energy += (best_future_idle - best_idle_deduction);
    
    // Calculate old_sys_finish BEFORE updating gpu_loads
    // double old_sys_finish = *::std::max_element(gpu_loads.begin(), gpu_loads.end());
    
    // Update scheduler state with selected configuration
    last_gpu_freq_mhz[best_device] = best_gpu_frequency;
    last_mem_freq_mhz[best_device] = best_mem_frequency;
    last_power_watts[best_device] = best_power_watts;
    gpu_loads[best_device] = best_finish_time;  // Update gpu_loads AFTER getting old_sys_finish
    deft_r_state.start_ms[static_cast<int>(t.get_mapping_id())] = best_start_time;
    deft_r_state.finish_ms[static_cast<int>(t.get_mapping_id())] = best_finish_time;
    deft_r_rec.chosen_mhz = best_gpu_frequency;
    deft_r_rec.chosen_feasible = best_slack_feasible;
    deft_r_rec.start_ms = best_start_time;
    deft_r_rec.finish_ms = best_finish_time;
    deft_r_log.push_back(::std::move(deft_r_rec));
    schedule[t.get_mapping_id()] = best_device;
    
    // Calculate new_sys_finish AFTER updating gpu_loads
    double new_sys_finish = *::std::max_element(gpu_loads.begin(), gpu_loads.end());
    last_system_finish_time = new_sys_finish;
    
    // Update MSI protocol state for data dependencies
    // Each dependency has its own ready time - don't use a global max!
    for (const auto& dep : t.get_task_deps()) {
      // msi.update_msi_for_dep(best_device, dep, best_finish_time);
      
      // Re-calculate the availability time for the chosen device
      double dep_available_time = 0.0;
      if (dep.get_access_mode() != access_mode::none)
      {
          // This call to when_available is what calculates the correct transfer time
          // dep_available_time = msi.when_available(best_device, dep);
          // Use auto to get the struct, then extract the ready_time
          auto timing = msi.when_available(best_device, dep);
          dep_available_time = timing.ready_time;
      }
      
      // Pass the calculated time to update_msi_for_dep
      msi.update_msi_for_dep(best_device, dep, best_finish_time, dep_available_time);
    }
    
    // Report scheduling overhead
    auto sched_end_time = ::std::chrono::high_resolution_clock::now();
    double sched_time_ms = ::std::chrono::duration_cast<::std::chrono::microseconds>(
                            sched_end_time - sched_start_time).count() / 1000.0;
    total_scheduling_time_ms += sched_time_ms;
    num_tasks_scheduled++;

    // Mark the selected device as alive to prevent false idle detection
    auto* tuner = GpuFrequencyTuner::get_global_tuner(best_device);
    if (tuner) {
      tuner->markAlive();
    }

    STF_DEBUG("Scheduling complete (%.3f ms overhead)\n\n", sched_time_ms);
    return {exec_place::device(best_device), false};
  }

  ~energy_aware_scheduler()
  {
    // Deactivate frequency tuners if not already done (safety fallback)
    if (frequency_tuners_activated)
    {
      bool any_active = false;
      for (int i = 0; i < num_devices; ++i)
      {
        auto* tuner = GpuFrequencyTuner::get_global_tuner(i);
        if (tuner && tuner->is_active()) {
          any_active = true;
          break;
        }
      }

      if (any_active) {
        STF_DEBUG("DEBUG_SCHEDULER: Deactivating frequency tuner workers before finalization...\n");
        for (int i = 0; i < num_devices; ++i)
        {
          auto* tuner = GpuFrequencyTuner::get_global_tuner(i);
          if (tuner) {
            tuner->deactivate();
          }
        }
      }
    }

    fprintf(stderr, "\n=== ENERGY-AWARE SCHEDULER STATISTICS ===\n");
    fprintf(stderr, "Tasks scheduled: %d\n", num_tasks_scheduled);
    fprintf(stderr, "Total scheduling time: %.3f ms\n", total_scheduling_time_ms);
    if (num_tasks_scheduled > 0) {
      fprintf(stderr, "Average per task: %.3f ms\n", total_scheduling_time_ms / num_tasks_scheduled);
    }
    fprintf(stderr, "Final exec energy: %.3f mJ\n", total_accumulated_energy);
    fprintf(stderr, "Final idle energy: %.3f mJ\n", total_accumulated_idle_energy);
    fprintf(stderr, "Total system energy: %.3f mJ\n", total_accumulated_energy + total_accumulated_idle_energy);
    fprintf(stderr, "Final makespan: %.3f ms\n", last_system_finish_time);
    deft_r_write_log();
    fprintf(stderr, "=========================================\n\n");
    
    const char* schedule_file = getenv("CUDASTF_ENERGY_SCHEDULE");
    if (schedule_file) {
      write_schedule_file(schedule_file);
    }
  }

private:
  using msi_protocol = energy_msi_protocol;
  
  void write_schedule_file(const char* schedule_file) const {
    ::std::ofstream file(schedule_file);
    if (!file) {
      ::std::cerr << "Failed to write schedule file '" << schedule_file << "'.\n";
      return;
    }
    for (const auto& [mapping_id, device_id] : schedule) {
      file << mapping_id << "," << device_id << '\n';
    }
  }
  
  // // Rank calculation methods for critical path analysis
  // double get_baseline_exec_time(const task& t) const
  // {
  //   // Get execution time at MAX frequency (optimistic estimate)
  //   // This provides the reference cost for critical path calculation
  //   const auto& profiles = statistics.get_task_profiles(t, 0); // Use device 0 as reference
  //   if (profiles.empty()) {
  //     return 10.0; // Fallback default
  //   }
    
  //   // Find the profile with maximum GPU frequency
  //   double min_time = ::std::numeric_limits<double>::max();
  //   for (const auto& profile : profiles) {
  //     if (profile.execution_time_ms < min_time) {
  //       min_time = profile.execution_time_ms;
  //     }
  //   }
    
  //   return min_time;
  // }
  
  // double compute_rank_down(const task& t)
  // {
  //   int task_id = t.get_mapping_id();
    
  //   // 1. Check memoization
  //   auto it = rank_memo.find(task_id);
  //   if (it != rank_memo.end()) {
  //     return it->second;
  //   }
    
  //   // 2. Get execution cost at max frequency (optimistic)
  //   double w_i = get_baseline_exec_time(t);
    
  //   // 3. Find maximum rank among all successors
  //   // Note: In CUDASTF, we don't have direct access to successor tasks
  //   // So we'll use a simpler approach: rank = exec_time
  //   // This can be enhanced if successor information becomes available
  //   double max_successor_rank = 0.0;
    
  //   // If you have access to successors through task deps, calculate:
  //   // for (auto& successor : t.get_successors()) {
  //   //   double successor_rank = compute_rank_down(successor);
  //   //   max_successor_rank = ::std::max(max_successor_rank, successor_rank);
  //   // }
    
  //   // 4. Rank = execution cost + max successor rank
  //   double my_rank = w_i + max_successor_rank;
    
  //   // 5. Store and return
  //   rank_memo[task_id] = my_rank;
    
  //   STF_DEBUG("DEBUG_RANK: Task '%s' (ID: %d) rank = %.3f ms (exec: %.3f, max_succ: %.3f)\n",
  //             t.get_symbol().c_str(), task_id, my_rank, w_i, max_successor_rank);
    
  //   return my_rank;
  // }
  
  // double get_task_rank(const task& t)
  // {
  //   return compute_rank_down(t);
  // }

  // Member variables
  ::std::vector<double> gpu_loads;
  task_energy_statistics& statistics = task_energy_statistics::instance();
  msi_protocol msi;
  schedule_t schedule;

  // Scheduler parameters
  double weight_energy = 1.0;
  double weight_time = 1.0;
  double slack_tolerance = 0.01; 
  // double idle_power_watts = 27.0;
  
  // Energy tracking
  double total_accumulated_energy = 0.0;
  double total_accumulated_idle_energy = 0.0;
  double last_system_finish_time = 0.0;
  
  // Performance tracking
  double total_scheduling_time_ms = 0.0;
  int num_tasks_scheduled = 0;
  
  // Device state tracking
  ::std::vector<int> last_gpu_freq_mhz;
  ::std::vector<int> last_mem_freq_mhz;
  ::std::vector<double> last_power_watts;
  ::std::vector<unsigned int> max_mem_freq_mhz;
  ::std::vector<::std::unique_ptr<dvfs_transition_estimator>> dvfs_estimators;
  bool frequency_tuners_activated = false;  // Track if tuners have been activated
  
  // Critical path analysis
  ::std::unordered_map<unsigned int, double> rank_memo_by_mapping_id; // mapping_id (as uint) -> rank
  double critical_path_length = 0.0;
  double avg_dag_parallelism = 1.0;  // Average DAG parallelism = total_work / critical_path
  // DEFT-R (2026-11-28, our adaptation of DEFT Eq. (8)): ready-task-count trigger, decision log
  double deft_r_kappa = 0.02;
  deft_r::contention_state deft_r_state;
  struct deft_r_decision
  {
    unsigned int id = 0;
    ::std::string symbol;
    int device = -1;
    double decision_ms = 0.0; // earliest start of the task on the selected device (model time)
    int ready = 0;
    bool cap = false;
    double slack_ms = 0.0, baseline_ms = 0.0, effective_slack_ms = 0.0;
    int candidates = 0, feasible = 0, rejected_slack = 0, rejected_cap = 0;
    int previous_mhz = -1, chosen_mhz = -1;
    bool chosen_feasible = false;
    double start_ms = 0.0, finish_ms = 0.0;
  };
  ::std::vector<deft_r_decision> deft_r_log;
  mutable ::std::map<::std::string, int> deft_r_rank_fallback_hits; // task type -> rank fallback uses

  bool deft_r_has_profile(const ::std::string& symbol) const
  {
    const auto& stats = task_energy_statistics::instance();
    if (!stats.is_ready()) return false;
    if (!stats.get_profiles_by_symbol(symbol, 0).empty()) return true;
    ::std::string task_type = symbol;
    const size_t underscore = symbol.find('_');
    if (underscore != ::std::string::npos)
    {
      const ::std::string suffix = symbol.substr(underscore + 1);
      if (!suffix.empty() && ::std::isdigit(static_cast<unsigned char>(suffix[0]))) task_type = symbol.substr(0, underscore);
    }
    return !stats.get_profiles_by_symbol(task_type, 0).empty();
  }

  void deft_r_build_state()
  {
    for (const auto& [node, symbol] : task_id_to_symbol)
    {
      if (deft_r_has_profile(symbol)) deft_r_state.schedulable.insert(node);
    }
    for (const auto& [node, preds] : predecessor_map) deft_r_state.predecessors[node] = preds;
    fprintf(stderr, "DEFT-R: Eq. (8) trigger = model-time ready-task count > %d GPUs, kappa = %.3f; %zu schedulable of %zu DAG nodes\n",
            num_devices, deft_r_kappa, deft_r_state.schedulable.size(), task_id_to_symbol.size());
  }

  void deft_r_write_log() const
  {
    int cap_on = 0;
    ::std::map<int, int> chosen;
    for (const auto& r : deft_r_log) { cap_on += r.cap ? 1 : 0; ++chosen[r.chosen_mhz]; }
    fprintf(stderr, "DEFT-R: %zu decisions, cap active in %d; chosen MHz:", deft_r_log.size(), cap_on);
    for (const auto& [f, n] : chosen) fprintf(stderr, " %d x%d", f, n);
    fprintf(stderr, "\nDEFT-R: rank fallback uses:");
    for (const auto& [s, n] : deft_r_rank_fallback_hits) fprintf(stderr, " %s x%d", s.c_str(), n);
    fprintf(stderr, "\n");
    const char* path = getenv("CUDASTF_DEFT_R_DECISION_LOG");
    if (!path) return;
    ::std::ofstream out(path);
    out << "id,symbol,device,decision_ms,ready,cap,slack_ms,baseline_ms,effective_slack_ms,candidates,feasible,"
           "rejected_slack,rejected_cap,previous_mhz,chosen_mhz,chosen_feasible,start_ms,finish_ms\n";
    for (const auto& r : deft_r_log)
    {
      out << r.id << ',' << r.symbol << ',' << r.device << ',' << r.decision_ms << ',' << r.ready << ',' << r.cap << ','
          << r.slack_ms << ',' << r.baseline_ms << ',' << r.effective_slack_ms << ',' << r.candidates << ',' << r.feasible << ','
          << r.rejected_slack << ',' << r.rejected_cap << ',' << r.previous_mhz << ',' << r.chosen_mhz << ','
          << r.chosen_feasible << ',' << r.start_ms << ',' << r.finish_ms << '\n';
    }
    ::std::ofstream fallback(::std::string(path) + ".rank_fallback.csv");
    fallback << "task_type,uses\n";
    for (const auto& [s, n] : deft_r_rank_fallback_hits) fallback << s << ',' << n << '\n';
  }
  ::std::unordered_map<int, ::std::vector<int>> successor_map; // Task DAG: ID -> successor IDs
  ::std::unordered_map<int, unsigned int> task_id_to_mapping_id; // Map DOT node ID to mapping_id (as uint)
  ::std::unordered_map<int, ::std::string> task_id_to_symbol; // Map DOT node ID to symbol (for exec time lookup)
  // NEW maps for the forward pass
  ::std::unordered_map<int, ::std::vector<int>> predecessor_map;      // Inverse DAG
  ::std::unordered_map<int, double> rank_up_memo;                     // Rank Up (Earliest Start Time)
  ::std::unordered_map<unsigned int, double> rank_up_memo_by_mapping_id; // Mapping ID -> Rank Up
  
  // Parse DOT file to build task DAG
  void parse_dot_file(const char* filename)
  {
    ::std::ifstream file(filename);
    if (!file) {
      fprintf(stderr, "WARNING: Could not open DOT file '%s', rank calculation disabled\n", filename);
      return;
    }
    
    STF_DEBUG("DEBUG_RANK: Parsing DOT file '%s'...\n", filename);
    
    int edge_count = 0;
    int node_count = 0;
    ::std::string line;
    
    // Regex patterns for actual DOT format:
    // 1. Node: "NODE_123" [style="..." label="DGEMM\nA_6_3(read)..."]
    // 2. Edge: "NODE_123" -> "NODE_456"
    ::std::regex node_pattern(
        R"regex("NODE_(\d+)"\s*.*?label="([^"\\]+))regex"
    );

    ::std::regex edge_pattern(
        R"regex("NODE_(\d+)"\s*->\s*"NODE_(\d+)")regex"
    );
    
    while (::std::getline(file, line)) {
      ::std::smatch match;
      
      // Try to match node definition first
      if (::std::regex_search(line, match, node_pattern)) {
        int node_id = ::std::stoi(match[1]);
        ::std::string label = match[2];
        
        // Extract task symbol (first part before \n in label)
        // Labels look like: "DGEMM\nA_6_3(read)..."
        ::std::string task_symbol = label;
        size_t newline_pos = label.find("\\n");
        if (newline_pos != ::std::string::npos) {
          task_symbol = label.substr(0, newline_pos);
        }
        
        // NODE_X corresponds to task with mapping_id = X (stored as unsigned int)
        task_id_to_mapping_id[node_id] = static_cast<unsigned int>(node_id);
        task_id_to_symbol[node_id] = task_symbol;
        node_count++;
        
        if (node_count <= 10) {
          STF_DEBUG("DEBUG_RANK:   Node: %d -> mapping_id: %u, symbol: '%s'\n", 
                    node_id, node_id, task_symbol.c_str());
        }
      }
      // Try to match edge
      else if (::std::regex_search(line, match, edge_pattern)) {
        int from_id = ::std::stoi(match[1]);
        int to_id = ::std::stoi(match[2]);
        
        successor_map[from_id].push_back(to_id);
        edge_count++;
        
        if (edge_count <= 10) {
          STF_DEBUG("DEBUG_RANK:   Edge: %d -> %d\n", from_id, to_id);
        }
      }
    }
    
    if (node_count > 10) {
      STF_DEBUG("DEBUG_RANK:   ... (%d more nodes)\n", node_count - 10);
    }
    if (edge_count > 10) {
      STF_DEBUG("DEBUG_RANK:   ... (%d more edges)\n", edge_count - 10);
    }
    
    STF_DEBUG("DEBUG_RANK: Parsed %d nodes and %d edges from DOT file\n", node_count, edge_count);
  }
  
  // Get execution time for a task by symbol from energy statistics profile
  double get_exec_time_by_symbol(const ::std::string& symbol) const
  {
    // Access the loaded energy statistics
    const auto& stats = task_energy_statistics::instance();

    // 1. Determine a sensible global fallback by averaging all known profiles
    // auto get_global_average = [&]() {
    //     double total_time = 0.0;
    //     int count = 0;
    //     // Assuming your stats object can iterate or provide an overall average
    //     // If not available, use the average of the most common kernels (GEMM/POTRF)
    //     return stats.get_global_average_execution_time(); 
    // };

    if (!stats.is_ready()) return 10.0;

    // 2. First try to match the full symbol directly (handles names like "SCALE_AXPY")
    const auto& full_profiles = stats.get_profiles_by_symbol(symbol, 0);
    if (!full_profiles.empty()) {
        // Found profiles with exact symbol match
        double min_exec_time = ::std::numeric_limits<double>::max();
        for (const auto& profile : full_profiles) {
            if (profile.execution_time_ms < min_exec_time) {
                min_exec_time = profile.execution_time_ms;
            }
        }
        return min_exec_time;
    }
    
    // 3. Extract Task Type by removing numeric suffix (DPOTRF_0_0 -> DPOTRF)
    // This handles Cholesky-style names where underscore separates kernel name from indices
    ::std::string task_type = symbol;
    size_t underscore_pos = symbol.find('_');
    if (underscore_pos != ::std::string::npos) {
        // Check if what follows is a number (e.g., "DPOTRF_0_0" -> "DPOTRF")
        // If not a number, keep the full name (e.g., "SCALE_AXPY" stays as is)
        ::std::string suffix = symbol.substr(underscore_pos + 1);
        if (!suffix.empty() && ::std::isdigit(static_cast<unsigned char>(suffix[0]))) {
            task_type = symbol.substr(0, underscore_pos);
        }
    }

    // 4. Lookup Specific Profile with extracted task type
    const auto& profiles = stats.get_profiles_by_symbol(task_type, 0);
    
    if (profiles.empty()) {
        static double global_avg = 0; //get_global_average();
        ++deft_r_rank_fallback_hits[task_type]; // DEFT-R: record that the rank fallback is used
        STF_DEBUG("DEBUG_RANK: Missing profile for '%s', using global avg: %.3f ms\n", 
                  task_type.c_str(), global_avg);
        return global_avg;
    }

    // 4. Return the "Max Performance" time (min time)
    double min_exec_time = ::std::numeric_limits<double>::max();
    for (const auto& profile : profiles) {
        if (profile.execution_time_ms < min_exec_time) {
            min_exec_time = profile.execution_time_ms;
        }
    }
    return min_exec_time;
  }
  
  // Recursive rank calculation using DAG
  double compute_rank_down_from_dag(int task_id, ::std::unordered_map<int, double>& rank_memo_by_id)
  {
    // 1. Check memoization (by ID for DAG traversal)
    auto it = rank_memo_by_id.find(task_id);
    if (it != rank_memo_by_id.end()) {
      return it->second;
    }
    
    // 2. Get execution cost at max frequency using symbol
    double w_i = 1.0; // Default fallback
    ::std::string task_symbol = "";
    
    auto symbol_it = task_id_to_symbol.find(task_id);
    if (symbol_it != task_id_to_symbol.end()) {
      task_symbol = symbol_it->second;
      w_i = get_exec_time_by_symbol(task_symbol);
    } else {
      STF_DEBUG("DEBUG_RANK: WARNING: No symbol found for task %d, using default %.3f ms\n", 
                task_id, w_i);
    }
    
    // 3. Find maximum rank among all successors
    double max_successor_rank = 0.0;
    
    auto succ_it = successor_map.find(task_id);
    if (succ_it != successor_map.end()) {
      for (int successor_id : succ_it->second) {
        double succ_rank = compute_rank_down_from_dag(successor_id, rank_memo_by_id);
        max_successor_rank = ::std::max(max_successor_rank, succ_rank);
      }
    }
    
    // 4. Rank = execution cost + max successor rank
    double my_rank = w_i + max_successor_rank;
    
    // 5. Store in temporary ID-based memo for recursion
    rank_memo_by_id[task_id] = my_rank;
    
    // 6. ALSO store in mapping_id-based memo for lookup during scheduling
    auto mapping_it = task_id_to_mapping_id.find(task_id);
    if (mapping_it != task_id_to_mapping_id.end()) {
      rank_memo_by_mapping_id[mapping_it->second] = my_rank;
    }
    
    return my_rank;
  }
  
  // ---------------------------------------------------------
  // 1. Recursive Rank Up (Forward Pass / Earliest Start Time)
  // ---------------------------------------------------------
  double compute_rank_up(int task_id) {
      // Check memoization (using DOT ID)
      if (rank_up_memo.count(task_id)) return rank_up_memo[task_id];

      double max_pred_finish_time = 0.0;

      // Iterate over predecessors to find who finishes last
      if (predecessor_map.count(task_id)) {
          for (int pred_id : predecessor_map[task_id]) {
              // 1. Get Predecessor's Start Time (Recursive)
              double pred_start = compute_rank_up(pred_id); 
              
              // 2. Get Predecessor's Execution Duration
              double pred_exec = 10.0; // Fallback
              auto sym_it = task_id_to_symbol.find(pred_id);
              if (sym_it != task_id_to_symbol.end()) {
                  pred_exec = get_exec_time_by_symbol(sym_it->second);
              }

              // 3. Predecessor Finish Time
              double pred_finish = pred_start + pred_exec;
              if (pred_finish > max_pred_finish_time) {
                  max_pred_finish_time = pred_finish;
              }
          }
      }

      // Store in internal memo
      rank_up_memo[task_id] = max_pred_finish_time;

      // KEY STEP: Store in mapping_id map for Runtime Lookup
      auto mapping_it = task_id_to_mapping_id.find(task_id);
      if (mapping_it != task_id_to_mapping_id.end()) {
          rank_up_memo_by_mapping_id[mapping_it->second] = max_pred_finish_time;
      }

      return max_pred_finish_time;
  }

  // ---------------------------------------------------------
  // 2. Initialize Ranks (The Orchestrator)
  // ---------------------------------------------------------
  void initialize_ranks_from_dot()
  {
      if (task_id_to_mapping_id.empty()) {
        STF_DEBUG("DEBUG_RANK: No nodes loaded from DOT, rank calculation disabled\n");
        return;
      }
      
      STF_DEBUG("DEBUG_RANK: Starting Rank Initialization...\n");
      
      // Clear all memos
      rank_memo_by_mapping_id.clear();
      rank_up_memo_by_mapping_id.clear();
      rank_up_memo.clear();
      predecessor_map.clear();
      
      // 1. Build Node Set and Predecessor Map
      ::std::unordered_set<int> all_nodes;
      ::std::unordered_set<int> has_predecessor;

      for (const auto& pair : task_id_to_mapping_id) {
          all_nodes.insert(pair.first);
      }

      for (const auto& [from_id, successors] : successor_map) {
          for (int to_id : successors) {
              has_predecessor.insert(to_id);
              predecessor_map[to_id].push_back(from_id); // Build Inverse Graph
          }
      }
      
      STF_DEBUG("DEBUG_RANK: Total nodes in DAG: %zu\n", all_nodes.size());

      // 2. Identify Entry Nodes (No Predecessors)
      ::std::vector<int> entry_nodes;
      for (int node_id : all_nodes) {
          if (has_predecessor.find(node_id) == has_predecessor.end()) {
              entry_nodes.push_back(node_id);
          }
      }

      // 3. Compute Rank Down (Distance to Exit) & Critical Path
      ::std::unordered_map<int, double> rank_memo_by_id;
      critical_path_length = 0.0;
      
      for (int root_id : entry_nodes) {
          double root_rank = compute_rank_down_from_dag(root_id, rank_memo_by_id);
          if (root_rank > critical_path_length) {
              critical_path_length = root_rank;
          }
      }

      // 4. Handle Disconnected/Orphan Nodes
      if (rank_memo_by_id.size() < all_nodes.size()) {
          for (int node_id : all_nodes) {
              if (rank_memo_by_id.find(node_id) == rank_memo_by_id.end()) {
                  double orphan_rank = compute_rank_down_from_dag(node_id, rank_memo_by_id);
                  if (orphan_rank > critical_path_length) {
                      critical_path_length = orphan_rank;
                  }
              }
          }
      }

      // 5. Compute Rank Up (Earliest Start Time)
      // We run this for ALL nodes to populate rank_up_memo_by_mapping_id
      for (int node_id : all_nodes) {
          compute_rank_up(node_id);
      }

      // 6. Compute DAG Parallelism
      // Method: Use number of entry nodes (independent chains) as the parallelism measure
      // This is more accurate than Total Work / CP for chains of different lengths
      double total_work = 0.0;
      for (int node_id : all_nodes) {
          double task_exec_time = 1.0;  // default
          auto sym_it = task_id_to_symbol.find(node_id);
          if (sym_it != task_id_to_symbol.end()) {
              task_exec_time = get_exec_time_by_symbol(sym_it->second);
          }
          total_work += task_exec_time;
      }

      // Use entry_nodes.size() as the true parallelism (number of independent chains)
      // This captures the actual structure: 6 chains competing for 4 GPUs
      avg_dag_parallelism = static_cast<double>(entry_nodes.size());

      // Also compute average parallelism for reference
      double avg_parallelism_by_work = (critical_path_length > 1e-6)
          ? (total_work / critical_path_length) : 1.0;

      // 7. Log Results with CORRECTED Urgency
      STF_DEBUG("DEBUG_RANK: ==========================================\n");
      STF_DEBUG("DEBUG_RANK: - Static Critical Path Length: %.3f ms\n", critical_path_length);
      STF_DEBUG("DEBUG_RANK: - Total Work: %.3f ms\n", total_work);
      STF_DEBUG("DEBUG_RANK: - Avg Parallelism (work/CP): %.2f\n", avg_parallelism_by_work);
      STF_DEBUG("DEBUG_RANK: - Num Independent Chains (entry nodes): %zu\n", entry_nodes.size());
      STF_DEBUG("DEBUG_RANK: - Average DAG Parallelism: %.2f\n", avg_dag_parallelism);
      STF_DEBUG("DEBUG_RANK: - Num GPUs: %d\n", num_devices);
      STF_DEBUG("DEBUG_RANK: - GPU Bottleneck: %s\n", (avg_dag_parallelism > num_devices) ? "YES" : "NO");
      
      // Create a list to sort by Slack
      struct TaskDebugInfo {
          unsigned int id;
          double r_down;
          double r_up;
          double slack;
      };
      ::std::vector<TaskDebugInfo> debug_list;

      for (const auto& [mapping_id, r_down] : rank_memo_by_mapping_id) {
          double r_up = 0.0;
          if (rank_up_memo_by_mapping_id.count(mapping_id)) {
              r_up = rank_up_memo_by_mapping_id.at(mapping_id);
          }
          // double urgency = (r_up + r_down) / critical_path_length;
          // debug_list.push_back({static_cast<unsigned int>(mapping_id), r_down, r_up, urgency});

          double slack = critical_path_length - (r_up + r_down);
          debug_list.push_back({static_cast<unsigned int>(mapping_id), r_down, r_up, slack});
      }

      // Sort by Slack (descending)
      ::std::sort(debug_list.begin(), debug_list.end(),
                  [](const auto& a, const auto& b) { return a.slack > b.slack; });
      
      STF_DEBUG("DEBUG_RANK: Top 30 Tasks with High Slack:\n");
      for (size_t i = 0; i < ::std::min(size_t(30), debug_list.size()); i++) {
        STF_DEBUG("DEBUG_RANK:   %2zu. ID=%u: Up=%.0f + Down=%.0f = Path %.0f (Slack=%.3f)\n",
                  i+1, debug_list[i].id, debug_list[i].r_up, debug_list[i].r_down, 
                  (debug_list[i].r_up + debug_list[i].r_down), debug_list[i].slack);
      }
      STF_DEBUG("DEBUG_RANK: ==========================================\n");
  }

  // ---------------------------------------------------------
  // 3. Get Task Slack (The Scheduler's Query)
  // ---------------------------------------------------------
  double get_task_slack(const task& t) const
  {
      // Safety check against division by zero
      if (critical_path_length <= 1e-6) {
        return 1.0; 
      }
      
      unsigned int task_mapping_id = static_cast<unsigned int>(t.get_mapping_id());
      
      // 1. Retrieve Rank Down (Distance to Exit)
      double r_down = 0.0;
      auto down_it = rank_memo_by_mapping_id.find(task_mapping_id);
      if (down_it != rank_memo_by_mapping_id.end()) {
          r_down = down_it->second;
      } else {
          // Unknown task (not in DOT) -> Treat as critical safety
          STF_DEBUG("DEBUG_RANK: Unknown task ID %u, defaulting to Slack 0.0\n", task_mapping_id);
          return 0.0;
      }

      // 2. Retrieve Rank Up (Earliest Start Time)
      double r_up = 0.0;
      auto up_it = rank_up_memo_by_mapping_id.find(task_mapping_id);
      if (up_it != rank_up_memo_by_mapping_id.end()) {
          r_up = up_it->second;
      }

      // 3. Calculate Combined Path Length passing through this task
      double total_path = r_up + r_down;

      // 4. Normalize
      double slack = critical_path_length - total_path;
      STF_DEBUG("DEBUG_RANK: Task '%s' (ID: %u) Slack = %.3f ms (Critical Path: %.3f, R_up: %.3f, R_down: %.3f)\n",
                t.get_symbol().c_str(), task_mapping_id, slack, critical_path_length, r_up, r_down);
      return ::std::max(0.0, slack);
  }
};

/**
 * @brief HEFT + Per-Task Oracle Frequency Scheduler
 *
 * Uses HEFT's task placement logic, but for each task retroactively picks
 * the optimal frequency that minimizes energy for that specific task.
 * This shows the theoretical ceiling for per-task DVFS under HEFT's placement.
 *
 * Environment variables:
 * - CUDASTF_TASK_STATISTICS: Task execution time statistics file
 * - CUDASTF_ENERGY_STATISTICS: Energy profiles at different frequencies (CSV format)
 * - CUDASTF_HEFT_ORACLE_PERTASK_SCHEDULE: Optional output file for schedule
 */
class heft_oracle_pertask_scheduler : public scheduler
{
public:
  enum class OracleMetric {
    MIN_ENERGY,  // minimize energy = power * time
    MIN_EDP,     // minimize EDP = energy * time = power * time²
    MIN_ED2P,    // minimize ED²P = energy * time² = power * time³
    MIN_E2DP     // minimize E²DP = energy² * time = (power * time)² * time
  };

  heft_oracle_pertask_scheduler()
      : gpu_loads(num_devices, 0.0)
      , msi(num_devices)
      , last_gpu_freq_mhz(num_devices, -1)
      , last_mem_freq_mhz(num_devices, -1)
  {
    // Load task execution time statistics
    const char* filename = getenv("CUDASTF_TASK_STATISTICS");
    if (filename)
    {
      statistics.read_statistics_file(filename);
    }
    else
    {
      statistics.enable_calibration();
    }

    // Load energy statistics
    const char* energy_filename = getenv("CUDASTF_ENERGY_STATISTICS");
    EXPECT(energy_filename, "CUDASTF_SCHEDULE set to 'heft_oracle_pertask' but CUDASTF_ENERGY_STATISTICS is unset.");
    energy_statistics.read_statistics_file(energy_filename);

    // Get optimization metric from environment variable
    // Options: energy, edp, ed2p, e2dp (default: energy)
    const char* metric_str = getenv("CUDASTF_ORACLE_METRIC");
    if (metric_str) {
      ::std::string metric(metric_str);
      if (metric == "energy") {
        oracle_metric = OracleMetric::MIN_ENERGY;
      } else if (metric == "edp") {
        oracle_metric = OracleMetric::MIN_EDP;
      } else if (metric == "ed2p") {
        oracle_metric = OracleMetric::MIN_ED2P;
      } else if (metric == "e2dp") {
        oracle_metric = OracleMetric::MIN_E2DP;
      } else {
        fprintf(stderr, "WARNING: Unknown CUDASTF_ORACLE_METRIC '%s', using 'energy'\n", metric_str);
        oracle_metric = OracleMetric::MIN_ENERGY;
      }
    }

    const char* metric_names[] = {"MIN_ENERGY", "MIN_EDP", "MIN_ED2P", "MIN_E2DP"};
    fprintf(stdout, "HEFT_ORACLE_PERTASK: Initialized with energy statistics from %s\n", energy_filename);
    fprintf(stdout, "HEFT_ORACLE_PERTASK: Optimization metric: %s\n", metric_names[static_cast<int>(oracle_metric)]);
    fprintf(stdout, "HEFT_ORACLE_PERTASK: Frequency tuners will be activated on first task\n");
  }

  ::std::pair<exec_place, bool> schedule_task(const task& t) override
  {
    // Activate frequency tuners on first task
    if (!frequency_tuners_activated)
    {
      fprintf(stdout, "HEFT_ORACLE_PERTASK: First task - activating frequency tuners\n");
      for (int i = 0; i < num_devices; ++i)
      {
        auto* tuner = GpuFrequencyTuner::get_global_tuner(i);
        if (tuner) {
          tuner->activate();
          // Query initial frequencies
          FreqPair initial_freqs = tuner->getCurrentFrequencies();
          last_gpu_freq_mhz[i] = initial_freqs.gpu_mhz;
          last_mem_freq_mhz[i] = initial_freqs.mem_mhz;
        }
      }
      frequency_tuners_activated = true;
    }

    // Use HEFT's standard placement logic
    auto [task_cost, num_calls] = statistics.get_task_stats(t);

    if (num_calls == 0)
    {
      task_cost = default_cost;
    }

    double best_end = ::std::numeric_limits<double>::max();
    int best_device = -1;

    // Find best device using HEFT logic
    for (int i = 0; i < num_devices; i++)
    {
      double total_cost = cost_on_device<task>(t, i, task_cost, gpu_loads[i]);
      if (total_cost < best_end)
      {
        best_device = i;
        best_end    = total_cost;
      }
    }

    // Calculate actual start time for this task on the chosen device
    double data_available = 0.0;
    const auto& deps = t.get_task_deps();
    for (const auto& dep : deps)
    {
      access_mode mode = dep.get_access_mode();
      if (mode == access_mode::read || mode == access_mode::rw)
      {
        double dep_available = msi.when_available(best_device, dep);
        data_available = ::std::max(data_available, dep_available);
      }
    }
    double task_start = ::std::max(gpu_loads[best_device], data_available);

    // Now find the optimal frequency for this task on the chosen device
    const auto& profiles = energy_statistics.get_task_profiles(t, best_device);

    double best_metric = ::std::numeric_limits<double>::max();
    double best_energy = 0.0;
    int best_gpu_freq = -1;
    int best_mem_freq = -1;
    double best_exec_time = task_cost;

    if (!profiles.empty())
    {
      for (const auto& profile : profiles)
      {
        // Energy = power * time
        double energy = profile.average_power_watts * profile.execution_time_ms;
        double time_ms = profile.execution_time_ms;

        // Calculate metric based on selected optimization objective
        double metric_value;
        switch (oracle_metric)
        {
          case OracleMetric::MIN_ENERGY:
            metric_value = energy;
            break;
          case OracleMetric::MIN_EDP:
            metric_value = energy * time_ms;
            break;
          case OracleMetric::MIN_ED2P:
            metric_value = energy * time_ms * time_ms;
            break;
          case OracleMetric::MIN_E2DP:
            metric_value = energy * energy * time_ms;
            break;
        }

        if (metric_value < best_metric)
        {
          best_metric = metric_value;
          best_energy = energy;
          best_gpu_freq = profile.gpu_frequency_mhz;
          best_mem_freq = profile.mem_frequency_mhz;
          best_exec_time = profile.execution_time_ms;
        }
      }

      total_energy += best_energy;

      // Actually set the frequency on the GPU
      auto* tuner = GpuFrequencyTuner::get_global_tuner(best_device);
      if (tuner && best_gpu_freq > 0 && best_mem_freq > 0)
      {
        tuner->setFrequenciesAsync(best_gpu_freq, best_mem_freq);
        last_gpu_freq_mhz[best_device] = best_gpu_freq;
        last_mem_freq_mhz[best_device] = best_mem_freq;
        fprintf(stdout, "TASK '%s' ID=%d -> Dev %d, SET GPU=%d MHz, MEM=%d MHz, Time=%.3f ms, Energy=%.3f mJ, Metric=%.3f\n",
                t.get_symbol().c_str(), t.get_mapping_id(), best_device,
                best_gpu_freq, best_mem_freq, best_exec_time, best_energy, best_metric);
      }
      else
      {
        fprintf(stdout, "TASK '%s' ID=%d -> Dev %d, GPU=%d MHz, MEM=%d MHz (no tuner), Time=%.3f ms, Energy=%.3f mJ, Metric=%.3f\n",
                t.get_symbol().c_str(), t.get_mapping_id(), best_device,
                best_gpu_freq, best_mem_freq, best_exec_time, best_energy, best_metric);
      }
    }
    else
    {
      fprintf(stdout, "WARNING: No energy profiles for task '%s' on device %d\n",
              t.get_symbol().c_str(), best_device);
      best_exec_time = task_cost;
    }

    // Update state using actual execution time with optimal frequency
    best_end = task_start + best_exec_time;
    gpu_loads[best_device] = best_end;
    schedule[t.get_mapping_id()] = best_device;

    // Store frequency decision
    frequency_decisions[t.get_mapping_id()] = {best_gpu_freq, best_mem_freq};

    // Update MSI protocol
    for (const auto& dep : deps)
    {
      double dep_available_time = 0.0;
      if (dep.get_access_mode() != access_mode::none)
      {
        dep_available_time = msi.when_available(best_device, dep);
      }
      msi.update_msi_for_dep(best_device, dep, best_end, dep_available_time);
    }

    bool needs_calibration = num_calls < num_samples;
    return {exec_place::device(best_device), needs_calibration};
  }

  ~heft_oracle_pertask_scheduler()
  {
    // Deactivate frequency tuners
    if (frequency_tuners_activated)
    {
      fprintf(stdout, "HEFT_ORACLE_PERTASK: Deactivating frequency tuners\n");
      for (int i = 0; i < num_devices; ++i)
      {
        auto* tuner = GpuFrequencyTuner::get_global_tuner(i);
        if (tuner) {
          tuner->deactivate();
        }
      }
    }

    double makespan = *::std::max_element(gpu_loads.begin(), gpu_loads.end());

    const char* metric_names[] = {"MIN_ENERGY", "MIN_EDP", "MIN_ED2P", "MIN_E2DP"};
    fprintf(stderr, "\n=== HEFT ORACLE PER-TASK STATISTICS ===\n");
    fprintf(stderr, "Optimization metric: %s\n", metric_names[static_cast<int>(oracle_metric)]);
    fprintf(stderr, "Total energy: %.3f mJ\n", total_energy);
    fprintf(stderr, "Makespan: %.3f ms\n", makespan);
    fprintf(stderr, "=========================================\n\n");

    const char* schedule_file = getenv("CUDASTF_HEFT_ORACLE_PERTASK_SCHEDULE");
    if (schedule_file)
    {
      write_schedule_file(schedule_file);
    }
  }

private:
  class msi_protocol
  {
  public:
    msi_protocol(int num_devices)
        : num_devices(num_devices)
    {}

    double when_available(int device_id, const task_dep_untyped& dep)
    {
      auto& info = get_symbol_info(dep.get_symbol());
      const ::std::pair<msi_state, double>& device_info = info[device_id];

      msi_state device_state = device_info.first;
      switch (device_state)
      {
        case msi_state::modified:
        case msi_state::shared:
          return device_info.second;
        default:
          break;
      }

      double earliest = get_earliest(dep);
      return earliest;
    }

    void update_msi_for_dep(int device_id, const task_dep_untyped& dep, double task_end, double dep_available_time)
    {
      const ::std::string& symbol = dep.get_symbol();
      const access_mode mode      = dep.get_access_mode();

      auto& info                                  = get_symbol_info(symbol);
      ::std::pair<msi_state, double>& device_info = info[device_id];

      // Update local state first
      switch (device_info.first)
      {
        case msi_state::modified:
          device_info.second = task_end;
          break;
        case msi_state::shared:
          if (mode != access_mode::read)
          {
            device_info.first  = msi_state::modified;
            device_info.second = task_end;
          }
          break;
        case msi_state::invalid:
          if (mode == access_mode::read)
          {
            device_info.first  = msi_state::shared;
            device_info.second = dep_available_time;
          }
          else
          {
            device_info.first  = msi_state::modified;
            device_info.second = task_end;
          }
          break;
      }

      for (int i = 0; i < num_devices; i++)
      {
        if (i == device_id)
        {
          continue;
        }

        ::std::pair<msi_state, double>& i_info = info[i];

        msi_state state = i_info.first;
        switch (state)
        {
          case msi_state::modified:
            if (mode == access_mode::read)
            {
              i_info.first = msi_state::shared;
            }
            else
            {
              i_info.first  = msi_state::invalid;
              i_info.second = -1.0;
            }
            break;
          case msi_state::shared:
            if (mode != access_mode::read)
            {
              i_info.first  = msi_state::invalid;
              i_info.second = -1.0;
            }
            break;
          default:
            break;
        }
      }
    }

  private:
    enum class msi_state : unsigned int
    {
      modified = 0,
      shared   = 1,
      invalid  = 2
    };

    int num_devices;
    const double bandwidth = 208 * 1e5; // Hardcoded Bytes/ms
    using cache_state = ::std::vector<::std::pair<msi_state, double>>;
    ::std::unordered_map<::std::string, cache_state> cache;

    cache_state& get_symbol_info(const ::std::string& symbol)
    {
      auto it = cache.find(symbol);
      if (it == cache.end())
      {
        cache_state state(num_devices, ::std::make_pair(msi_state::invalid, -1.0));
        cache.emplace(symbol, mv(state));
        it = cache.find(symbol);
      }
      return it->second;
    }

    double get_earliest(const task_dep_untyped& dep) const
    {
      const ::std::string& symbol = dep.get_symbol();
      const auto& info            = cache.at(symbol);
      double earliest             = ::std::numeric_limits<double>::max();
      bool found_one = false;
      double comm_cost = dep.get_data_footprint() / bandwidth;

      for (int i = 0; i < num_devices; i++)
      {
        const ::std::pair<msi_state, double>& device_info = info[i];
        if (device_info.first != msi_state::invalid)
        {
          found_one = true;
          earliest  = ::std::min(earliest, device_info.second + comm_cost);
        }
      }

      if (!found_one)
      {
        earliest = comm_cost;
      }
      return earliest;
    }
  };

  // Helper function to round frequency to nearest supported value on the grid
  int round_to_supported_frequency(int desired_freq, int min_freq, int max_freq, int step) const
  {
    if (desired_freq <= min_freq) return min_freq;
    if (desired_freq >= max_freq) return max_freq;

    // Round to nearest step on the grid
    int steps_from_min = (desired_freq - min_freq + step / 2) / step;
    int rounded = min_freq + steps_from_min * step;

    // Clamp to valid range
    if (rounded < min_freq) return min_freq;
    if (rounded > max_freq) return max_freq;

    return rounded;
  }

  template <typename task_type>
  double cost_on_device(const task_type& t, int device_id, double task_cost, double when_can_start)
  {
    double data_available = 0.0;
    const auto& deps = t.get_task_deps();

    for (const auto& dep : deps)
    {
      access_mode mode = dep.get_access_mode();
      if (mode == access_mode::read || mode == access_mode::rw)
      {
        double dep_available = msi.when_available(device_id, dep);
        data_available = ::std::max(data_available, dep_available);
      }
    }

    double possible_start = ::std::max(when_can_start, data_available);
    double end            = possible_start + task_cost;
    return end;
  }

  void write_schedule_file(const char* schedule_file) const
  {
    ::std::ofstream file(schedule_file);
    if (!file)
    {
      ::std::cerr << "Failed to write to schedule file '" << schedule_file << "'.\n";
      return;
    }

    // Write header
    file << "mapping_id,device_id,gpu_freq_mhz,mem_freq_mhz\n";

    for (const auto& [mapping_id, device_id] : schedule)
    {
      auto freq_it = frequency_decisions.find(mapping_id);
      if (freq_it != frequency_decisions.end())
      {
        file << mapping_id << "," << device_id << ","
             << freq_it->second.first << "," << freq_it->second.second << '\n';
      }
      else
      {
        file << mapping_id << "," << device_id << ",-1,-1\n";
      }
    }
  }

  ::std::vector<double> gpu_loads;
  task_statistics& statistics = task_statistics::instance();
  task_energy_statistics& energy_statistics = task_energy_statistics::instance();
  msi_protocol msi;
  schedule_t schedule;
  ::std::unordered_map<int, ::std::pair<int, int>> frequency_decisions; // mapping_id -> (gpu_freq, mem_freq)
  ::std::vector<int> last_gpu_freq_mhz;
  ::std::vector<int> last_mem_freq_mhz;
  bool frequency_tuners_activated = false;
  double total_energy = 0.0;
  OracleMetric oracle_metric = OracleMetric::MIN_ENERGY;
  const int num_samples     = 5;
  const double default_cost = 0.5;
};

/**
 * @brief HEFT + Oracle Global Frequency Scheduler
 *
 * Uses HEFT's task placement logic, then exhaustively searches for the single
 * best frequency configuration across all GPUs that minimizes total energy.
 * This is an upper bound on what any global-frequency approach could achieve
 * with HEFT's placement.
 *
 * Environment variables:
 * - CUDASTF_TASK_STATISTICS: Task execution time statistics file
 * - CUDASTF_ENERGY_STATISTICS: Energy profiles at different frequencies (CSV format)
 * - CUDASTF_HEFT_ORACLE_GLOBAL_SCHEDULE: Optional output file for schedule
 */
class heft_oracle_global_scheduler : public scheduler
{
public:
  enum class OracleMetric {
    MIN_ENERGY,  // minimize energy = power * time
    MIN_EDP,     // minimize EDP = energy * time = power * time²
    MIN_ED2P,    // minimize ED²P = energy * time² = power * time³
    MIN_E2DP     // minimize E²DP = energy² * time = (power * time)² * time
  };

  heft_oracle_global_scheduler()
      : gpu_loads(num_devices, 0.0)
      , msi(num_devices)
      , optimal_freq_per_device(num_devices, {-1, -1})
  {
    // Load task execution time statistics
    const char* filename = getenv("CUDASTF_TASK_STATISTICS");
    if (filename)
    {
      statistics.read_statistics_file(filename);
    }
    else
    {
      statistics.enable_calibration();
    }

    // Load energy statistics
    const char* energy_filename = getenv("CUDASTF_ENERGY_STATISTICS");
    EXPECT(energy_filename, "CUDASTF_SCHEDULE set to 'heft_oracle_global' but CUDASTF_ENERGY_STATISTICS is unset.");
    energy_statistics.read_statistics_file(energy_filename);

    // Get optimization metric from environment variable
    // Options: energy, edp, ed2p, e2dp (default: energy)
    const char* metric_str = getenv("CUDASTF_ORACLE_METRIC");
    if (metric_str) {
      ::std::string metric(metric_str);
      if (metric == "energy") {
        oracle_metric = OracleMetric::MIN_ENERGY;
      } else if (metric == "edp") {
        oracle_metric = OracleMetric::MIN_EDP;
      } else if (metric == "ed2p") {
        oracle_metric = OracleMetric::MIN_ED2P;
      } else if (metric == "e2dp") {
        oracle_metric = OracleMetric::MIN_E2DP;
      } else {
        fprintf(stderr, "WARNING: Unknown CUDASTF_ORACLE_METRIC '%s', using 'energy'\n", metric_str);
        oracle_metric = OracleMetric::MIN_ENERGY;
      }
    }

    const char* metric_names[] = {"MIN_ENERGY", "MIN_EDP", "MIN_ED2P", "MIN_E2DP"};
    fprintf(stdout, "HEFT_ORACLE_GLOBAL: Initialized with energy statistics from %s\n", energy_filename);
    fprintf(stdout, "HEFT_ORACLE_GLOBAL: Optimization metric: %s\n", metric_names[static_cast<int>(oracle_metric)]);
    fprintf(stdout, "HEFT_ORACLE_GLOBAL: Computing oracle frequencies from CSV...\n");

    // Compute optimal frequencies by analyzing CSV directly
    compute_optimal_frequencies_from_csv();

    fprintf(stdout, "HEFT_ORACLE_GLOBAL: Oracle frequency computation complete\n");
    for (int d = 0; d < num_devices; d++) {
      if (optimal_freq_per_device[d].first > 0) {
        fprintf(stdout, "  Device %d: GPU=%d MHz, MEM=%d MHz\n",
                d, optimal_freq_per_device[d].first, optimal_freq_per_device[d].second);
      }
    }
  }

  ::std::pair<exec_place, bool> schedule_task(const task& t) override
  {
    // On first task, activate tuners and set per-device oracle frequencies
    if (!frequency_set)
    {
      fprintf(stdout, "HEFT_ORACLE_GLOBAL: First task - activating tuners and setting oracle frequencies\n");
      for (int i = 0; i < num_devices; ++i)
      {
        auto* tuner = GpuFrequencyTuner::get_global_tuner(i);
        if (tuner) {
          tuner->activate();
          if (optimal_freq_per_device[i].first > 0 && optimal_freq_per_device[i].second > 0) {
            tuner->setFrequenciesAsync(optimal_freq_per_device[i].first, optimal_freq_per_device[i].second);
            fprintf(stdout, "  Device %d: SET to GPU=%d MHz, MEM=%d MHz\n",
                    i, optimal_freq_per_device[i].first, optimal_freq_per_device[i].second);
          }
        }
      }
      frequency_set = true;
    }

    // Use HEFT's standard placement logic
    auto [task_cost, num_calls] = statistics.get_task_stats(t);

    if (num_calls == 0)
    {
      task_cost = default_cost;
    }

    double best_end = ::std::numeric_limits<double>::max();
    int best_device = -1;

    // Find best device using HEFT logic
    for (int i = 0; i < num_devices; i++)
    {
      double total_cost = cost_on_device<task>(t, i, task_cost, gpu_loads[i]);
      if (total_cost < best_end)
      {
        best_device = i;
        best_end    = total_cost;
      }
    }

    // Calculate actual start time
    double data_available = 0.0;
    const auto& deps = t.get_task_deps();
    for (const auto& dep : deps)
    {
      access_mode mode = dep.get_access_mode();
      if (mode == access_mode::read || mode == access_mode::rw)
      {
        double dep_available = msi.when_available(best_device, dep);
        data_available = ::std::max(data_available, dep_available);
      }
    }
    double task_start = ::std::max(gpu_loads[best_device], data_available);

    // Track actual energy at the oracle frequency for this device
    const auto& profiles = energy_statistics.get_task_profiles(t, best_device);
    int dev_gpu_freq = optimal_freq_per_device[best_device].first;
    int dev_mem_freq = optimal_freq_per_device[best_device].second;

    for (const auto& profile : profiles) {
      if (profile.gpu_frequency_mhz == dev_gpu_freq && profile.mem_frequency_mhz == dev_mem_freq) {
        double task_energy = profile.average_power_watts * profile.execution_time_ms;
        actual_total_energy += task_energy;
        break;
      }
    }

    fprintf(stdout, "TASK '%s' ID=%d -> Dev %d, Oracle Freq GPU=%d MHz, MEM=%d MHz\n",
            t.get_symbol().c_str(), t.get_mapping_id(), best_device, dev_gpu_freq, dev_mem_freq);

    // Update state using baseline execution time
    gpu_loads[best_device] = best_end;
    schedule[t.get_mapping_id()] = best_device;

    // Update MSI protocol
    for (const auto& dep : deps)
    {
      double dep_available_time = 0.0;
      if (dep.get_access_mode() != access_mode::none)
      {
        dep_available_time = msi.when_available(best_device, dep);
      }
      msi.update_msi_for_dep(best_device, dep, best_end, dep_available_time);
    }

    bool needs_calibration = num_calls < num_samples;
    return {exec_place::device(best_device), needs_calibration};
  }

  ~heft_oracle_global_scheduler()
  {
    // Deactivate frequency tuners
    if (frequency_set)
    {
      fprintf(stdout, "HEFT_ORACLE_GLOBAL: Deactivating frequency tuners\n");
      for (int i = 0; i < num_devices; ++i)
      {
        auto* tuner = GpuFrequencyTuner::get_global_tuner(i);
        if (tuner) {
          tuner->deactivate();
        }
      }
    }

    double makespan = *::std::max_element(gpu_loads.begin(), gpu_loads.end());

    const char* metric_names[] = {"MIN_ENERGY", "MIN_EDP", "MIN_ED2P", "MIN_E2DP"};
    fprintf(stderr, "\n=== HEFT ORACLE GLOBAL (PER-DEVICE) STATISTICS ===\n");
    fprintf(stderr, "Optimization metric: %s\n", metric_names[static_cast<int>(oracle_metric)]);
    fprintf(stderr, "Oracle frequencies per device (averaged from CSV):\n");
    for (int d = 0; d < num_devices; d++) {
      if (optimal_freq_per_device[d].first > 0) {
        fprintf(stderr, "  Device %d: GPU=%d MHz, MEM=%d MHz\n",
                d, optimal_freq_per_device[d].first, optimal_freq_per_device[d].second);
      }
    }
    fprintf(stderr, "Total energy: %.3f mJ\n", actual_total_energy);
    fprintf(stderr, "Makespan: %.3f ms\n", makespan);
    fprintf(stderr, "===================================================\n\n");

    const char* schedule_file = getenv("CUDASTF_HEFT_ORACLE_GLOBAL_SCHEDULE");
    if (schedule_file)
    {
      write_schedule_file(schedule_file);
    }
  }

private:
  struct TaskInfo
  {
    ::std::string task_symbol;
    int device_id;
    double start_time;
  };

  class msi_protocol
  {
  public:
    msi_protocol(int num_devices)
        : num_devices(num_devices)
    {}

    double when_available(int device_id, const task_dep_untyped& dep)
    {
      auto& info = get_symbol_info(dep.get_symbol());
      const ::std::pair<msi_state, double>& device_info = info[device_id];

      msi_state device_state = device_info.first;
      switch (device_state)
      {
        case msi_state::modified:
        case msi_state::shared:
          return device_info.second;
        default:
          break;
      }

      double earliest = get_earliest(dep);
      return earliest;
    }

    void update_msi_for_dep(int device_id, const task_dep_untyped& dep, double task_end, double dep_available_time)
    {
      const ::std::string& symbol = dep.get_symbol();
      const access_mode mode      = dep.get_access_mode();

      auto& info                                  = get_symbol_info(symbol);
      ::std::pair<msi_state, double>& device_info = info[device_id];

      // Update local state first
      switch (device_info.first)
      {
        case msi_state::modified:
          device_info.second = task_end;
          break;
        case msi_state::shared:
          if (mode != access_mode::read)
          {
            device_info.first  = msi_state::modified;
            device_info.second = task_end;
          }
          break;
        case msi_state::invalid:
          if (mode == access_mode::read)
          {
            device_info.first  = msi_state::shared;
            device_info.second = dep_available_time;
          }
          else
          {
            device_info.first  = msi_state::modified;
            device_info.second = task_end;
          }
          break;
      }

      for (int i = 0; i < num_devices; i++)
      {
        if (i == device_id)
        {
          continue;
        }

        ::std::pair<msi_state, double>& i_info = info[i];

        msi_state state = i_info.first;
        switch (state)
        {
          case msi_state::modified:
            if (mode == access_mode::read)
            {
              i_info.first = msi_state::shared;
            }
            else
            {
              i_info.first  = msi_state::invalid;
              i_info.second = -1.0;
            }
            break;
          case msi_state::shared:
            if (mode != access_mode::read)
            {
              i_info.first  = msi_state::invalid;
              i_info.second = -1.0;
            }
            break;
          default:
            break;
        }
      }
    }

  private:
    enum class msi_state : unsigned int
    {
      modified = 0,
      shared   = 1,
      invalid  = 2
    };

    int num_devices;
    const double bandwidth = 208 * 1e5; // Hardcoded Bytes/ms
    using cache_state = ::std::vector<::std::pair<msi_state, double>>;
    ::std::unordered_map<::std::string, cache_state> cache;

    cache_state& get_symbol_info(const ::std::string& symbol)
    {
      auto it = cache.find(symbol);
      if (it == cache.end())
      {
        cache_state state(num_devices, ::std::make_pair(msi_state::invalid, -1.0));
        cache.emplace(symbol, mv(state));
        it = cache.find(symbol);
      }
      return it->second;
    }

    double get_earliest(const task_dep_untyped& dep) const
    {
      const ::std::string& symbol = dep.get_symbol();
      const auto& info            = cache.at(symbol);
      double earliest             = ::std::numeric_limits<double>::max();
      bool found_one = false;
      double comm_cost = dep.get_data_footprint() / bandwidth;

      for (int i = 0; i < num_devices; i++)
      {
        const ::std::pair<msi_state, double>& device_info = info[i];
        if (device_info.first != msi_state::invalid)
        {
          found_one = true;
          earliest  = ::std::min(earliest, device_info.second + comm_cost);
        }
      }

      if (!found_one)
      {
        earliest = comm_cost;
      }
      return earliest;
    }
  };

  template <typename task_type>
  double cost_on_device(const task_type& t, int device_id, double task_cost, double when_can_start)
  {
    double data_available = 0.0;
    const auto& deps = t.get_task_deps();

    for (const auto& dep : deps)
    {
      access_mode mode = dep.get_access_mode();
      if (mode == access_mode::read || mode == access_mode::rw)
      {
        double dep_available = msi.when_available(device_id, dep);
        data_available = ::std::max(data_available, dep_available);
      }
    }

    double possible_start = ::std::max(when_can_start, data_available);
    double end            = possible_start + task_cost;
    return end;
  }

  // Helper function to round frequency to nearest supported value on the grid
  int round_to_supported_frequency(int desired_freq, int min_freq, int max_freq, int step) const
  {
    if (desired_freq <= min_freq) return min_freq;
    if (desired_freq >= max_freq) return max_freq;

    // Round to nearest step on the grid
    int steps_from_min = (desired_freq - min_freq + step / 2) / step;
    int rounded = min_freq + steps_from_min * step;

    // Clamp to valid range
    if (rounded < min_freq) return min_freq;
    if (rounded > max_freq) return max_freq;

    return rounded;
  }

  void compute_optimal_frequencies_from_csv()
  {
    // Strategy: For each task/device in CSV, find frequency that minimizes energy
    // Then average the optimal frequencies per device

    // Track optimal frequencies found for each device
    ::std::vector<::std::vector<::std::pair<int, int>>> device_optimal_freqs(num_devices);

    // Read the CSV file directly to get all combinations
    const char* energy_filename = getenv("CUDASTF_ENERGY_STATISTICS");
    if (!energy_filename) {
      fprintf(stderr, "ERROR: CUDASTF_ENERGY_STATISTICS not set\n");
      return;
    }

    ::std::ifstream file(energy_filename);
    if (!file.is_open()) {
      fprintf(stderr, "ERROR: Cannot open energy statistics file: %s\n", energy_filename);
      return;
    }

    // Skip header
    ::std::string line;
    if (!::std::getline(file, line)) {
      fprintf(stderr, "ERROR: Empty CSV file\n");
      return;
    }

    // Simple struct for holding profile data
    struct CSVProfile {
      int gpu_freq;
      int mem_freq;
      double time;
      double power;
    };

    // Read all entries and group by task/device
    ::std::map<::std::pair<::std::string, int>, ::std::vector<CSVProfile>> task_device_profiles;

    int line_count = 0;
    while (::std::getline(file, line)) {
      if (line.empty() || line[0] == '#') continue;
      line_count++;

      try {
        ::std::stringstream ss(line);
        ::std::string cell, symbol;
        int dev_id, gpu_freq, mem_freq;
        double time, power;

        if (!::std::getline(ss, cell, ',')) continue;
        symbol = cell;

        if (!::std::getline(ss, cell, ',')) continue;
        dev_id = ::std::stoi(cell);

        if (!::std::getline(ss, cell, ',')) continue;
        gpu_freq = ::std::stoi(cell);

        if (!::std::getline(ss, cell, ',')) continue;
        mem_freq = ::std::stoi(cell);

        if (!::std::getline(ss, cell, ',')) continue;
        time = ::std::stod(cell);

        if (!::std::getline(ss, cell, ',')) continue;
        power = ::std::stod(cell);

        CSVProfile profile{gpu_freq, mem_freq, time, power};
        task_device_profiles[{symbol, dev_id}].push_back(profile);
      } catch (const ::std::exception& e) {
        fprintf(stderr, "WARNING: Failed to parse CSV line %d\n", line_count);
        continue;
      }
    }

    fprintf(stdout, "HEFT_ORACLE_GLOBAL: Parsed %d lines, found %zu unique task/device combinations\n",
            line_count, task_device_profiles.size());

    // For each task/device, find the frequency that minimizes the selected metric
    for (const auto& [task_dev_pair, profiles] : task_device_profiles) {
      int device_id = task_dev_pair.second;
      if (device_id < 0 || device_id >= num_devices) continue;

      double min_metric = ::std::numeric_limits<double>::max();
      int best_gpu_freq = -1;
      int best_mem_freq = -1;

      for (const auto& profile : profiles) {
        double energy = profile.power * profile.time;  // mJ
        double time_ms = profile.time;
        double metric_value;

        // Compute the metric based on selected optimization objective
        switch (oracle_metric) {
          case OracleMetric::MIN_ENERGY:
            // Energy = power × time
            metric_value = energy;
            break;
          case OracleMetric::MIN_EDP:
            // EDP = energy × time = power × time²
            metric_value = energy * time_ms;
            break;
          case OracleMetric::MIN_ED2P:
            // ED²P = energy × time² = power × time³
            metric_value = energy * time_ms * time_ms;
            break;
          case OracleMetric::MIN_E2DP:
            // E²DP = energy² × time = (power × time)² × time
            metric_value = energy * energy * time_ms;
            break;
          default:
            metric_value = energy;
        }

        if (metric_value < min_metric) {
          min_metric = metric_value;
          best_gpu_freq = profile.gpu_freq;
          best_mem_freq = profile.mem_freq;
        }
      }

      if (best_gpu_freq > 0 && best_mem_freq > 0) {
        device_optimal_freqs[device_id].push_back({best_gpu_freq, best_mem_freq});
      }
    }

    // Average the optimal frequencies per device
    for (int d = 0; d < num_devices; d++) {
      if (device_optimal_freqs[d].empty()) continue;

      double avg_gpu_freq = 0.0;
      double avg_mem_freq = 0.0;

      for (const auto& freq_pair : device_optimal_freqs[d]) {
        avg_gpu_freq += freq_pair.first;
        avg_mem_freq += freq_pair.second;
      }

      avg_gpu_freq /= device_optimal_freqs[d].size();
      avg_mem_freq /= device_optimal_freqs[d].size();

      // Round to nearest supported frequency on hardware grid
      // L40S: GPU 210-2520 MHz (step 15), Memory typically 9001 MHz or similar
      int rounded_gpu_freq = round_to_supported_frequency(
          static_cast<int>(avg_gpu_freq), 210, 2520, 15);
      int rounded_mem_freq = static_cast<int>(avg_mem_freq + 0.5);  // Memory freq from CSV

      optimal_freq_per_device[d] = {rounded_gpu_freq, rounded_mem_freq};

      fprintf(stdout, "HEFT_ORACLE_GLOBAL: Device %d - Averaged %zu optimal frequencies: "
              "GPU=%.1f->%d MHz, MEM=%.1f->%d MHz\n",
              d, device_optimal_freqs[d].size(),
              avg_gpu_freq, rounded_gpu_freq,
              avg_mem_freq, rounded_mem_freq);
    }
  }

  void write_schedule_file(const char* schedule_file) const
  {
    ::std::ofstream file(schedule_file);
    if (!file)
    {
      ::std::cerr << "Failed to write to schedule file '" << schedule_file << "'.\n";
      return;
    }

    // Write header with optimization metric and per-device optimal frequencies
    const char* metric_names[] = {"MIN_ENERGY", "MIN_EDP", "MIN_ED2P", "MIN_E2DP"};
    file << "# Optimization Metric: " << metric_names[static_cast<int>(oracle_metric)] << "\n";
    file << "# Optimal Frequencies Per Device (averaged from CSV):\n";
    for (int d = 0; d < num_devices; d++) {
      if (optimal_freq_per_device[d].first > 0) {
        file << "# Device " << d << ": GPU=" << optimal_freq_per_device[d].first
             << " MHz, MEM=" << optimal_freq_per_device[d].second << " MHz\n";
      }
    }
    file << "# Total Energy: " << actual_total_energy << " mJ\n";
    file << "mapping_id,device_id,gpu_freq_mhz,mem_freq_mhz\n";

    for (const auto& [mapping_id, device_id] : schedule)
    {
      int gpu_freq = (device_id < num_devices) ? optimal_freq_per_device[device_id].first : -1;
      int mem_freq = (device_id < num_devices) ? optimal_freq_per_device[device_id].second : -1;
      file << mapping_id << "," << device_id << "," << gpu_freq << "," << mem_freq << '\n';
    }
  }

  using ProfiledPoint = task_energy_statistics::ProfiledPoint;

  ::std::vector<double> gpu_loads;
  task_statistics& statistics = task_statistics::instance();
  task_energy_statistics& energy_statistics = task_energy_statistics::instance();
  msi_protocol msi;
  schedule_t schedule;
  ::std::vector<::std::pair<int, int>> optimal_freq_per_device; // Per-device oracle frequencies
  OracleMetric oracle_metric = OracleMetric::MIN_ENERGY; // Default: minimize energy
  double actual_total_energy = 0.0;
  bool frequency_set = false;
  const int num_samples     = 5;
  const double default_cost = 0.5;
};

/* ============================================================================
 * ALTERNATIVE COST FUNCTIONS (for reference - currently not used)
 * ============================================================================
 * 
 * Approach 1: Accumulated energy-based EmDnP
 * - Biases toward speed when accumulated energy is large
 * - Code: double cost = pow(total_energy + total_accumulated_energy, α) × pow(finish_time, β)
 * 
 * Approach 2: Task energy-based EmDnP  
 * - Penalizes all long finish times equally, ignores critical path
 * - Code: double cost = total_energy × finish_time
 * 
 * Approach 3: Critical-path-aware EmDnP
 * - Minimizes energy for off-critical tasks, EmDnP for on-critical tasks
 * - Code: if (incremental_time == 0) cost = total_energy;
 *         else cost = pow(total_energy, α) × pow(incremental_time, β);
 * 
 * Current Approach (Approach 4): System-wide energy with idle tracking
 * - Considers total system energy (exec + idle) and system finish time
 * - Code: double cost = pow(total_system_energy, α) × pow(system_finish_time, β);
 * ============================================================================
 */

inline ::std::unique_ptr<scheduler> scheduler::make(const char* schedule_type)
{
  if (!schedule_type) {
    fprintf(stdout, "STF_SCHEDULER_DEBUG: No scheduler type specified\n");
    fflush(stdout);
    return nullptr;
  }

  const auto schedule_type_s = ::std::string(schedule_type);
  fprintf(stdout, "STF_SCHEDULER_DEBUG: Creating scheduler type '%s'\n", schedule_type);
  fflush(stdout);

  if (schedule_type_s == "post_mortem") {
    const char* schedule_file = getenv("CUDASTF_SCHEDULE_FILE");
    EXPECT(schedule_file, "CUDASTF_SCHEDULE set to 'post_mortem' but CUDASTF_SCHEDULE_FILE is unset.");
    EXPECT(::std::filesystem::exists(schedule_file), "CUDASTF_SCHEDULE_FILE '", schedule_file, "' does not exist");
    return ::std::make_unique<post_mortem_scheduler>(schedule_file);
  }

  if (schedule_type_s == "random") {
    return ::std::make_unique<random_scheduler>();
  }

  if (schedule_type_s == "round_robin") {
    return ::std::make_unique<round_robin_scheduler>();
  }

  if (schedule_type_s == "heft") {
    return ::std::make_unique<heft_scheduler>();
  }

  if (schedule_type_s == "energy_aware") {
    return ::std::make_unique<energy_aware_scheduler>();
  }

  if (schedule_type_s == "heft_oracle_pertask") {
    return ::std::make_unique<heft_oracle_pertask_scheduler>();
  }

  if (schedule_type_s == "heft_oracle_global") {
    return ::std::make_unique<heft_oracle_global_scheduler>();
  }

  ::std::cerr << "Invalid CUDASTF_SCHEDULE value '" << schedule_type << "'\n";
  exit(EXIT_FAILURE);
}

} // namespace cuda::experimental::stf::reserved
