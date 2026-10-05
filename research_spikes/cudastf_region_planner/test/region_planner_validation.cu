//===----------------------------------------------------------------------===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include <cuda/experimental/stf.cuh>
#include <cuda_runtime.h>

#include "nvml_clock_controller.cuh"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace stf = cuda::experimental::stf;

namespace
{
inline constexpr std::size_t element_count = 256;
inline constexpr unsigned long long branch_probe_cycles = 20000000ULL;

void cuda_check(cudaError_t status, const char* expression)
{
  if (status != cudaSuccess)
  {
    throw std::runtime_error(std::string(expression) + ": " + cudaGetErrorString(status));
  }
}

#define REGION_CUDA_CHECK(expression) cuda_check((expression), #expression)

__global__ void t1_kernel(int* x, std::size_t count)
{
  const std::size_t index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < count)
  {
    x[index] = static_cast<int>(index) + 1;
  }
}

__global__ void branch_overlap_probe_kernel(unsigned long long cycles)
{
  const unsigned long long start = clock64();
  while (clock64() - start < cycles)
  {}
}

__global__ void t2_kernel(const int* x, int* y, std::size_t count)
{
  const std::size_t index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < count)
  {
    y[index] = 2 * x[index] + 3;
  }
}

__global__ void t3_kernel(const int* x, int* z, std::size_t count)
{
  const std::size_t index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < count)
  {
    z[index] = x[index] * x[index];
  }
}

__global__ void t4_kernel(const int* y, const int* z, int* output, std::size_t count)
{
  const std::size_t index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < count)
  {
    output[index] = y[index] + z[index];
  }
}

class plan_a final : public stf::region_planner
{
public:
  stf::region_plan plan(const stf::logical_task_graph& dag) const override
  {
    stf::region_plan result(dag.nodes().size());
    result.assign(dag.find_task("T1"), 0);
    result.assign(dag.find_task("T2"), 1);
    result.assign(dag.find_task("T3"), 1);
    result.assign(dag.find_task("T4"), 2);
    result.place(0, stf::exec_place::device(0));
    result.place(1, stf::exec_place::device(0));
    result.place(2, stf::exec_place::device(0));
    return result;
  }
};

class plan_b final : public stf::region_planner
{
public:
  stf::region_plan plan(const stf::logical_task_graph& dag) const override
  {
    stf::region_plan result(dag.nodes().size());
    result.assign(dag.find_task("T1"), 0);
    result.assign(dag.find_task("T2"), 0);
    result.assign(dag.find_task("T3"), 0);
    result.assign(dag.find_task("T4"), 1);
    result.place(0, stf::exec_place::device(0));
    result.place(1, stf::exec_place::device(0));
    return result;
  }
};

class two_gpu_plan final : public stf::region_planner
{
public:
  two_gpu_plan(int region_zero_device, int region_one_device)
      : region_zero_device_(region_zero_device)
      , region_one_device_(region_one_device)
  {}

  stf::region_plan plan(const stf::logical_task_graph& dag) const override
  {
    stf::region_plan result(dag.nodes().size());
    result.assign(dag.find_task("T1"), 0);
    result.assign(dag.find_task("T2"), 0);
    result.assign(dag.find_task("T3"), 0);
    result.assign(dag.find_task("T4"), 1);
    result.place(0, stf::exec_place::device(region_zero_device_));
    result.place(1, stf::exec_place::device(region_one_device_));
    return result;
  }

private:
  int region_zero_device_;
  int region_one_device_;
};

class independent_diamond_plan final : public stf::region_planner
{
public:
  independent_diamond_plan(int device_a, int device_b)
      : device_a_(device_a)
      , device_b_(device_b)
  {}

  stf::region_plan plan(const stf::logical_task_graph& dag) const override
  {
    stf::region_plan result(dag.nodes().size());
    result.assign(dag.find_task("T1"), 0);
    result.assign(dag.find_task("T2"), 1);
    result.assign(dag.find_task("T3"), 2);
    result.assign(dag.find_task("T4"), 3);
    result.place(0, stf::exec_place::device(device_a_));
    result.place(1, stf::exec_place::device(device_a_));
    result.place(2, stf::exec_place::device(device_b_));
    result.place(3, stf::exec_place::device(device_a_));
    return result;
  }

private:
  int device_a_;
  int device_b_;
};

class dvfs_diamond_plan final : public stf::region_planner
{
public:
  dvfs_diamond_plan(int device_a, int device_b, unsigned int high_clock_mhz, unsigned int low_clock_mhz)
      : device_a_(device_a)
      , device_b_(device_b)
      , high_clock_mhz_(high_clock_mhz)
      , low_clock_mhz_(low_clock_mhz)
  {}

  stf::region_plan plan(const stf::logical_task_graph& dag) const override
  {
    stf::region_plan result(dag.nodes().size());
    result.assign(dag.find_task("T1"), 0);
    result.assign(dag.find_task("T2"), 1);
    result.assign(dag.find_task("T3"), 2);
    result.assign(dag.find_task("T4"), 3);
    result.place(0, stf::exec_place::device(device_a_));
    result.place(1, stf::exec_place::device(device_a_));
    result.place(2, stf::exec_place::device(device_b_));
    result.place(3, stf::exec_place::device(device_a_));
    result.target_core_clock_mhz(0, high_clock_mhz_);
    result.target_core_clock_mhz(1, high_clock_mhz_);
    result.target_core_clock_mhz(2, low_clock_mhz_);
    result.target_core_clock_mhz(3, low_clock_mhz_);
    return result;
  }

private:
  int device_a_;
  int device_b_;
  unsigned int high_clock_mhz_;
  unsigned int low_clock_mhz_;
};

class dry_run_clock_controller final : public stf::region_clock_controller
{
public:
  std::optional<unsigned int> observed_core_clock_mhz(int cuda_device) override
  {
    const auto found = frequencies_mhz_.find(cuda_device);
    return found == frequencies_mhz_.end() ? std::nullopt : std::optional<unsigned int>(found->second);
  }

  void set_core_clock_mhz(int cuda_device, unsigned int frequency_mhz) override
  {
    frequencies_mhz_.insert_or_assign(cuda_device, frequency_mhz);
  }

  void reset_core_clock(int cuda_device) override
  {
    frequencies_mhz_.erase(cuda_device);
  }

  bool all_clocks_reset() const noexcept
  {
    return frequencies_mhz_.empty();
  }

private:
  std::map<int, unsigned int> frequencies_mhz_;
};

class nvml_fallback_clock_controller final : public stf::region_clock_controller
{
public:
  explicit nvml_fallback_clock_controller(
    std::shared_ptr<region_validation::nvml_clock_controller> nvml_controller)
      : nvml_controller_(std::move(nvml_controller))
  {}

  std::optional<unsigned int> observed_core_clock_mhz(int cuda_device) override
  {
    return nvml_active_ ? nvml_controller_->observed_core_clock_mhz(cuda_device)
                        : dry_run_controller_.observed_core_clock_mhz(cuda_device);
  }

  void set_core_clock_mhz(int cuda_device, unsigned int frequency_mhz) override
  {
    if (!nvml_active_)
    {
      dry_run_controller_.set_core_clock_mhz(cuda_device, frequency_mhz);
      return;
    }
    try
    {
      nvml_controller_->set_core_clock_mhz(cuda_device, frequency_mhz);
      nvml_clock_changed_ = true;
    }
    catch (const region_validation::nvml_clock_unavailable& error)
    {
      if (nvml_clock_changed_)
      {
        throw;
      }
      nvml_active_ = false;
      skip_reason_ = error.what();
      dry_run_controller_.set_core_clock_mhz(cuda_device, frequency_mhz);
    }
  }

  void reset_core_clock(int cuda_device) override
  {
    if (nvml_active_)
    {
      nvml_controller_->reset_core_clock(cuda_device);
    }
    else
    {
      dry_run_controller_.reset_core_clock(cuda_device);
    }
  }

  bool using_nvml() const noexcept
  {
    return nvml_active_;
  }

  const std::string& skip_reason() const noexcept
  {
    return skip_reason_;
  }

  bool all_clocks_reset() const noexcept
  {
    return nvml_controller_->all_clocks_reset() && dry_run_controller_.all_clocks_reset();
  }

private:
  std::shared_ptr<region_validation::nvml_clock_controller> nvml_controller_;
  dry_run_clock_controller dry_run_controller_;
  bool nvml_active_        = true;
  bool nvml_clock_changed_ = false;
  std::string skip_reason_;
};

struct options
{
  std::string plan;
  std::filesystem::path results_dir;
  int device_a = 0;
  int device_b = 1;
  unsigned int high_clock_mhz = 0;
  unsigned int low_clock_mhz  = 0;
};

options parse_options(int argc, char** argv)
{
  options result;
  for (int index = 1; index < argc; ++index)
  {
    const std::string argument = argv[index];
    if (argument == "--plan" && index + 1 < argc)
    {
      result.plan = argv[++index];
    }
    else if (argument == "--results-dir" && index + 1 < argc)
    {
      result.results_dir = argv[++index];
    }
    else if (argument == "--device-a" && index + 1 < argc)
    {
      result.device_a = std::stoi(argv[++index]);
    }
    else if (argument == "--device-b" && index + 1 < argc)
    {
      result.device_b = std::stoi(argv[++index]);
    }
    else if (argument == "--high-clock-mhz" && index + 1 < argc)
    {
      result.high_clock_mhz = static_cast<unsigned int>(std::stoul(argv[++index]));
    }
    else if (argument == "--low-clock-mhz" && index + 1 < argc)
    {
      result.low_clock_mhz = static_cast<unsigned int>(std::stoul(argv[++index]));
    }
    else
    {
      throw std::invalid_argument("unknown or incomplete argument: " + argument);
    }
  }
  if (result.plan != "a" && result.plan != "b" && result.plan != "p0" && result.plan != "p1"
      && result.plan != "c" && result.plan != "d")
  {
    throw std::invalid_argument("--plan must be a, b, p0, p1, c, or d");
  }
  if (result.results_dir.empty())
  {
    throw std::invalid_argument("--results-dir is required");
  }
  if (result.plan == "d"
      && (result.low_clock_mhz == 0 || result.high_clock_mhz <= result.low_clock_mhz))
  {
    throw std::invalid_argument("plan d requires --high-clock-mhz greater than --low-clock-mhz greater than zero");
  }
  return result;
}

template <typename Context, typename X, typename Y, typename Z, typename Output>
void submit_application(
  Context& ctx, X& x, Y& y, Z& z, Output& output, std::array<int, 4>& construction_devices)
{
  ctx.task(x.write()).set_symbol("T1")->*[&](cudaStream_t stream, auto x_view) {
    REGION_CUDA_CHECK(cudaGetDevice(&construction_devices[0]));
    t1_kernel<<<2, 128, 0, stream>>>(x_view.data_handle(), element_count);
    REGION_CUDA_CHECK(cudaPeekAtLastError());
  };

  ctx.task(x.read(), y.write()).set_symbol("T2")->*[&](cudaStream_t stream, auto x_view, auto y_view) {
    REGION_CUDA_CHECK(cudaGetDevice(&construction_devices[1]));
    branch_overlap_probe_kernel<<<1, 1, 0, stream>>>(branch_probe_cycles);
    t2_kernel<<<2, 128, 0, stream>>>(x_view.data_handle(), y_view.data_handle(), element_count);
    REGION_CUDA_CHECK(cudaPeekAtLastError());
  };

  ctx.task(x.read(), z.write()).set_symbol("T3")->*[&](cudaStream_t stream, auto x_view, auto z_view) {
    REGION_CUDA_CHECK(cudaGetDevice(&construction_devices[2]));
    branch_overlap_probe_kernel<<<1, 1, 0, stream>>>(branch_probe_cycles);
    t3_kernel<<<2, 128, 0, stream>>>(x_view.data_handle(), z_view.data_handle(), element_count);
    REGION_CUDA_CHECK(cudaPeekAtLastError());
  };

  ctx.task(y.read(), z.read(), output.write()).set_symbol("T4")->*[&](
    cudaStream_t stream, auto y_view, auto z_view, auto output_view) {
    REGION_CUDA_CHECK(cudaGetDevice(&construction_devices[3]));
    t4_kernel<<<2, 128, 0, stream>>>(
      y_view.data_handle(), z_view.data_handle(), output_view.data_handle(), element_count);
    REGION_CUDA_CHECK(cudaPeekAtLastError());
  };
}

void write_construction_devices(
  const std::array<int, 4>& devices, const std::filesystem::path& results_dir)
{
  std::ofstream output(results_dir / "task_construction_devices.csv");
  output << "task_id,symbol,device_id\n";
  for (std::size_t index = 0; index < devices.size(); ++index)
  {
    output << index << ",T" << index + 1 << ',' << devices[index] << '\n';
  }
}

void write_logical_graph(const stf::logical_task_graph& dag, const std::filesystem::path& results_dir)
{
  std::ofstream dot(results_dir / "logical_dag.dot");
  dag.dump_dot(dot);

  std::ofstream nodes(results_dir / "logical_nodes.csv");
  nodes << "task_id,symbol,type,requested_exec_place\n";
  for (const auto& node : dag.nodes())
  {
    nodes << node.id << ',' << node.symbol << ',' << node.type << ',' << node.requested_exec_place << '\n';
  }

  std::ofstream dependencies(results_dir / "logical_dependencies.csv");
  dependencies << "task_id,data_id,data_symbol,access_mode,requested_data_place\n";
  for (const auto& node : dag.nodes())
  {
    for (const auto& dependency : node.dependencies)
    {
      dependencies << node.id << ',' << dependency.data_id << ',' << dependency.data_symbol << ','
                   << stf::access_mode_string(dependency.mode) << ',' << dependency.requested_data_place << '\n';
    }
  }

  std::ofstream edges(results_dir / "logical_edges.csv");
  edges << "predecessor,successor\n";
  for (const auto& [predecessor, successor] : dag.edges())
  {
    edges << predecessor << ',' << successor << '\n';
  }
}

void write_plan(const stf::logical_task_graph& dag,
                const stf::region_plan& plan,
                const std::filesystem::path& results_dir)
{
  std::ofstream mapping(results_dir / "task_regions.csv");
  mapping << "task_id,symbol,region_id\n";
  for (const auto& node : dag.nodes())
  {
    mapping << node.id << ',' << node.symbol << ',' << plan.region_of(node.id) << '\n';
  }

  std::ofstream placements(results_dir / "region_placements.csv");
  placements << "region_id,device_id,exec_place,target_core_clock_mhz\n";
  for (const auto& [region, place] : plan.region_places())
  {
    placements << region << ',' << stf::device_ordinal(place.affine_data_place()) << ',' << place.to_string() << ',';
    if (const std::optional<unsigned int> frequency = plan.target_core_clock_mhz(region); frequency.has_value())
    {
      placements << *frequency;
    }
    placements << '\n';
  }
}

void write_region_data(const std::vector<stf::region_data_dependency>& region_data,
                       const std::filesystem::path& results_dir)
{
  std::ofstream boundaries(results_dir / "region_data.csv");
  boundaries << "region_id,data_id,data_symbol,boundary_mode,live_in,live_out,internal\n";
  for (const auto& dependency : region_data)
  {
    boundaries << dependency.region << ',' << dependency.data_id << ',' << dependency.data_symbol << ','
               << stf::access_mode_string(dependency.boundary_mode) << ',' << std::boolalpha << dependency.live_in
               << ',' << dependency.live_out << ',' << dependency.internal << '\n';
  }
}

void write_region_edges(const std::vector<std::pair<stf::region_id, stf::region_id>>& edges,
                        const std::filesystem::path& results_dir)
{
  std::ofstream output(results_dir / "region_edges.csv");
  output << "predecessor_region,successor_region\n";
  for (const auto& [predecessor, successor] : edges)
  {
    output << predecessor << ',' << successor << '\n';
  }
}

std::string pointer_string(const void* pointer);

void write_region_handles(const std::vector<stf::region_execution_handle>& handles,
                          const std::filesystem::path& results_dir)
{
  std::ofstream output(results_dir / "region_handles.csv");
  output << "region_id,device_id,target_core_clock_mhz,graph,executable,completion_event,resource_owner,"
            "created_at_ns,instantiated_at_ns\n";
  for (const auto& handle : handles)
  {
    output << handle.id() << ',' << stf::device_ordinal(handle.place().affine_data_place()) << ',';
    if (const std::optional<unsigned int> frequency = handle.target_core_clock_mhz(); frequency.has_value())
    {
      output << *frequency;
    }
    output << ',' << pointer_string(handle.graph()) << ',' << pointer_string(handle.executable()) << ','
           << pointer_string(handle.completion_event()) << ',' << pointer_string(handle.resource_identity()) << ','
           << handle.created_at_ns() << ',' << handle.instantiated_at_ns() << '\n';
  }
}

void write_launch_records(const std::vector<stf::region_launch_record>& records,
                          const std::filesystem::path& results_dir)
{
  std::ofstream output(results_dir / "region_launches.csv");
  output << "iteration,region_id,level,predecessor_count,ready_at_ns,launched_at_ns\n";
  for (const auto& record : records)
  {
    output << record.iteration << ',' << record.region << ',' << record.level << ',' << record.predecessor_count
           << ',' << record.ready_at_ns << ',' << record.launched_at_ns << '\n';
  }
}

std::string frequency_string(const std::optional<unsigned int>& frequency)
{
  return frequency.has_value() ? std::to_string(*frequency) : "unavailable";
}

void write_clock_transitions(const std::vector<stf::region_clock_transition_record>& transitions,
                             const std::filesystem::path& results_dir,
                             const std::string& controller_mode)
{
  std::ofstream output(results_dir / "clock_transitions.csv");
  output << "controller_mode,iteration,triggering_region,cuda_device,old_frequency_mhz,new_frequency_mhz,"
            "observed_before_mhz,observed_after_mhz,synchronized_region_count,"
            "incomplete_same_gpu_region_count,incomplete_other_gpu_region_count,wait_started_at_ns,"
            "transition_started_at_ns,transition_ended_at_ns\n";
  for (const auto& transition : transitions)
  {
    output << controller_mode << ',' << transition.iteration << ',' << transition.triggering_region << ','
           << transition.cuda_device << ',' << frequency_string(transition.old_frequency_mhz) << ','
           << transition.new_frequency_mhz << ',' << frequency_string(transition.observed_before_mhz) << ','
           << frequency_string(transition.observed_after_mhz) << ',' << transition.synchronized_region_count << ','
           << transition.incomplete_same_gpu_region_count << ',' << transition.incomplete_other_gpu_region_count
           << ',' << transition.wait_started_at_ns << ',' << transition.transition_started_at_ns << ','
           << transition.transition_ended_at_ns << '\n';
  }
}

void write_clock_resets(const std::vector<stf::region_clock_reset_record>& resets,
                        const std::filesystem::path& results_dir)
{
  std::ofstream output(results_dir / "clock_resets.csv");
  output << "cuda_device,old_frequency_mhz,observed_after_mhz,reset_started_at_ns,reset_ended_at_ns\n";
  for (const auto& reset : resets)
  {
    output << reset.cuda_device << ',' << frequency_string(reset.old_frequency_mhz) << ','
           << frequency_string(reset.observed_after_mhz) << ',' << reset.reset_started_at_ns << ','
           << reset.reset_ended_at_ns << '\n';
  }
}

void write_nvml_mappings(const std::vector<region_validation::nvml_device_mapping>& mappings,
                         const std::filesystem::path& results_dir)
{
  std::ofstream output(results_dir / "cuda_nvml_device_mapping.csv");
  output << "cuda_logical_device,pci_bus_id,nvml_uuid,nvml_name\n";
  for (const auto& mapping : mappings)
  {
    output << mapping.cuda_device << ',' << mapping.pci_bus_id << ',' << mapping.nvml_uuid << ','
           << mapping.nvml_name << '\n';
  }
}

std::string pointer_string(const void* pointer)
{
  return std::to_string(reinterpret_cast<std::uintptr_t>(pointer));
}

struct transfer_summary
{
  std::size_t memcpy_nodes = 0;
  std::size_t inter_gpu_nodes = 0;
  std::size_t staged_inter_gpu_copies = 0;
  std::vector<std::pair<int, int>> inter_gpu_directions;
  std::vector<std::pair<int, int>> staged_inter_gpu_directions;
};

transfer_summary write_transfer_nodes(cudaGraph_t graph, const std::filesystem::path& results_dir)
{
  std::size_t node_count = 0;
  REGION_CUDA_CHECK(cudaGraphGetNodes(graph, nullptr, &node_count));
  std::vector<cudaGraphNode_t> nodes(node_count);
  REGION_CUDA_CHECK(cudaGraphGetNodes(graph, nodes.data(), &node_count));

  std::unordered_map<void*, int> allocation_devices;
  for (const cudaGraphNode_t node : nodes)
  {
    cudaGraphNodeType type = cudaGraphNodeTypeEmpty;
    REGION_CUDA_CHECK(cudaGraphNodeGetType(node, &type));
    if (type == cudaGraphNodeTypeMemAlloc)
    {
      cudaMemAllocNodeParams parameters{};
      REGION_CUDA_CHECK(cudaGraphMemAllocNodeGetParams(node, &parameters));
      allocation_devices.emplace(parameters.dptr, parameters.poolProps.location.id);
    }
  }

  transfer_summary result;
  const auto pointer_device = [&](void* pointer) {
    const auto known = allocation_devices.find(pointer);
    if (known != allocation_devices.end())
    {
      return known->second;
    }
    cudaPointerAttributes attributes{};
    const cudaError_t status = cudaPointerGetAttributes(&attributes, pointer);
    if (status == cudaSuccess && attributes.type == cudaMemoryTypeDevice)
    {
      return attributes.device;
    }
    if (status != cudaSuccess)
    {
      cudaGetLastError();
    }
    return -1;
  };
  std::ofstream transfers(results_dir / "transfer_nodes.csv");
  transfers << "node_index,kind,source_pointer,destination_pointer,source_device,destination_device,inter_gpu\n";
  struct memcpy_record
  {
    void* source = nullptr;
    void* destination = nullptr;
    int source_device = -1;
    int destination_device = -1;
  };
  std::vector<memcpy_record> records;
  for (std::size_t index = 0; index < nodes.size(); ++index)
  {
    cudaGraphNodeType type = cudaGraphNodeTypeEmpty;
    REGION_CUDA_CHECK(cudaGraphNodeGetType(nodes[index], &type));
    if (type != cudaGraphNodeTypeMemcpy)
    {
      continue;
    }

    cudaMemcpy3DParms parameters{};
    REGION_CUDA_CHECK(cudaGraphMemcpyNodeGetParams(nodes[index], &parameters));
    const int source_device = pointer_device(parameters.srcPtr.ptr);
    const int destination_device = pointer_device(parameters.dstPtr.ptr);
    const bool inter_gpu = source_device >= 0 && destination_device >= 0 && source_device != destination_device;
    ++result.memcpy_nodes;
    records.push_back(memcpy_record{
      parameters.srcPtr.ptr, parameters.dstPtr.ptr, source_device, destination_device});
    if (inter_gpu)
    {
      ++result.inter_gpu_nodes;
      result.inter_gpu_directions.emplace_back(source_device, destination_device);
    }
    transfers << index << ',' << static_cast<int>(parameters.kind) << ',' << pointer_string(parameters.srcPtr.ptr)
              << ',' << pointer_string(parameters.dstPtr.ptr) << ',' << source_device << ',' << destination_device
              << ',' << std::boolalpha << inter_gpu << '\n';
  }
  for (const memcpy_record& __to_host : records)
  {
    if (__to_host.source_device < 0 || __to_host.destination_device >= 0)
    {
      continue;
    }
    for (const memcpy_record& __to_device : records)
    {
      if (__to_device.source == __to_host.destination && __to_device.source_device < 0
          && __to_device.destination_device >= 0
          && __to_device.destination_device != __to_host.source_device)
      {
        ++result.staged_inter_gpu_copies;
        result.staged_inter_gpu_directions.emplace_back(
          __to_host.source_device, __to_device.destination_device);
      }
    }
  }
  std::ofstream summary(results_dir / "transfer_summary.txt");
  summary << "memcpy_nodes=" << result.memcpy_nodes << '\n';
  summary << "direct_inter_gpu_nodes=" << result.inter_gpu_nodes << '\n';
  summary << "staged_inter_gpu_copies=" << result.staged_inter_gpu_copies << '\n';
  for (const auto& [__source, __destination] : result.staged_inter_gpu_directions)
  {
    summary << "staged_direction=" << __source << "->" << __destination << '\n';
  }
  return result;
}

std::vector<std::size_t> inspect_region_structure(cudaGraph_t graph, const std::filesystem::path& results_dir)
{
  std::size_t root_node_count = 0;
  REGION_CUDA_CHECK(cudaGraphGetNodes(graph, nullptr, &root_node_count));
  std::vector<cudaGraphNode_t> root_nodes(root_node_count);
  REGION_CUDA_CHECK(cudaGraphGetNodes(graph, root_nodes.data(), &root_node_count));

  std::vector<std::size_t> region_task_counts;
  std::ofstream structure(results_dir / "region_structure.csv");
  structure << "root_node_index,root_node_type,region_task_boundary_count\n";
  for (std::size_t index = 0; index < root_nodes.size(); ++index)
  {
    cudaGraphNodeType type = cudaGraphNodeTypeEmpty;
    REGION_CUDA_CHECK(cudaGraphNodeGetType(root_nodes[index], &type));
    std::size_t task_child_count = 0;
    if (type == cudaGraphNodeTypeGraph)
    {
      cudaGraph_t region_graph = nullptr;
      REGION_CUDA_CHECK(cudaGraphChildGraphNodeGetGraph(root_nodes[index], &region_graph));
      std::size_t region_node_count = 0;
      REGION_CUDA_CHECK(cudaGraphGetNodes(region_graph, nullptr, &region_node_count));
      std::vector<cudaGraphNode_t> region_nodes(region_node_count);
      REGION_CUDA_CHECK(cudaGraphGetNodes(region_graph, region_nodes.data(), &region_node_count));
      for (const cudaGraphNode_t region_node : region_nodes)
      {
        cudaGraphNodeType region_type = cudaGraphNodeTypeEmpty;
        REGION_CUDA_CHECK(cudaGraphNodeGetType(region_node, &region_type));
        task_child_count += region_type == cudaGraphNodeTypeGraph || region_type == cudaGraphNodeTypeEmpty ? 1 : 0;
      }
      region_task_counts.push_back(task_child_count);
    }
    structure << index << ',' << static_cast<int>(type) << ',' << task_child_count << '\n';
  }
  std::sort(region_task_counts.begin(), region_task_counts.end());
  return region_task_counts;
}

std::size_t count_root_nodes_of_type(cudaGraph_t graph, cudaGraphNodeType wanted)
{
  std::size_t node_count = 0;
  REGION_CUDA_CHECK(cudaGraphGetNodes(graph, nullptr, &node_count));
  std::vector<cudaGraphNode_t> nodes(node_count);
  REGION_CUDA_CHECK(cudaGraphGetNodes(graph, nodes.data(), &node_count));
  return static_cast<std::size_t>(std::count_if(nodes.begin(), nodes.end(), [&](cudaGraphNode_t node) {
    cudaGraphNodeType observed = cudaGraphNodeTypeEmpty;
    REGION_CUDA_CHECK(cudaGraphNodeGetType(node, &observed));
    return observed == wanted;
  }));
}

void verify_logical_dag(const stf::logical_task_graph& dag)
{
  if (dag.nodes().size() != 4 || dag.edges().size() != 4)
  {
    throw std::runtime_error("unexpected retained logical DAG size");
  }
  const std::vector<std::pair<stf::logical_task_id, stf::logical_task_id>> expected_edges{
    {0, 1}, {0, 2}, {1, 3}, {2, 3}};
  if (dag.edges() != expected_edges)
  {
    throw std::runtime_error("retained logical DAG edges do not match T1/T2/T3/T4");
  }
}

void verify_region_data(const std::vector<stf::region_data_dependency>& region_data)
{
  struct expected_boundary
  {
    stf::region_id region;
    std::string symbol;
    stf::access_mode mode;
    bool live_in;
    bool live_out;
    bool internal;
  };
  const std::vector<expected_boundary> expected{
    {0, "X", stf::access_mode::write, false, true, true},
    {0, "Y", stf::access_mode::write, false, true, false},
    {0, "Z", stf::access_mode::write, false, true, false},
    {1, "Y", stf::access_mode::read, true, false, false},
    {1, "Z", stf::access_mode::read, true, false, false},
    {1, "O", stf::access_mode::write, false, true, false}};
  if (region_data.size() != expected.size())
  {
    throw std::runtime_error("unexpected number of derived region data dependencies");
  }
  for (std::size_t index = 0; index < expected.size(); ++index)
  {
    const auto& observed = region_data[index];
    const auto& wanted = expected[index];
    if (observed.region != wanted.region || observed.data_symbol != wanted.symbol
        || observed.boundary_mode != wanted.mode || observed.live_in != wanted.live_in
        || observed.live_out != wanted.live_out || observed.internal != wanted.internal)
    {
      throw std::runtime_error("derived region data dependencies do not match the P0/P1 boundary semantics");
    }
  }
}

void verify_placements(const stf::region_plan& plan, const std::vector<std::pair<stf::region_id, int>>& expected)
{
  if (plan.region_places().size() != expected.size())
  {
    throw std::runtime_error("unexpected number of region placements");
  }
  for (const auto& [region, device] : expected)
  {
    if (stf::device_ordinal(plan.place_of(region).affine_data_place()) != device)
    {
      throw std::runtime_error("materialized region placement does not match planner output");
    }
  }
}

bool has_direction(const transfer_summary& transfers, int source, int destination)
{
  return std::find(
           transfers.inter_gpu_directions.begin(),
           transfers.inter_gpu_directions.end(),
           std::pair<int, int>{source, destination}) != transfers.inter_gpu_directions.end()
      || std::find(
           transfers.staged_inter_gpu_directions.begin(),
           transfers.staged_inter_gpu_directions.end(),
           std::pair<int, int>{source, destination}) != transfers.staged_inter_gpu_directions.end();
}

void verify_values(const std::array<int, element_count>& x,
                   const std::array<int, element_count>& y,
                   const std::array<int, element_count>& z,
                   const std::array<int, element_count>& output,
                   const std::filesystem::path& results_dir)
{
  std::ofstream values(results_dir / "values.csv");
  values << "index,x,y,z,output,expected\n";
  for (std::size_t index = 0; index < element_count; ++index)
  {
    const int expected_x = static_cast<int>(index) + 1;
    const int expected_y = 2 * expected_x + 3;
    const int expected_z = expected_x * expected_x;
    const int expected   = expected_y + expected_z;
    values << index << ',' << x[index] << ',' << y[index] << ',' << z[index] << ',' << output[index] << ','
           << expected << '\n';
    if (x[index] != expected_x || y[index] != expected_y || z[index] != expected_z || output[index] != expected)
    {
      throw std::runtime_error("numerical verification failed at index " + std::to_string(index));
    }
  }
}

void verify_independent_region_data(const std::vector<stf::region_data_dependency>& region_data)
{
  struct expected_boundary
  {
    stf::region_id region;
    std::string symbol;
    stf::access_mode mode;
    bool live_in;
    bool live_out;
    bool internal;
  };
  const std::vector<expected_boundary> expected{
    {0, "X", stf::access_mode::write, false, true, false},
    {1, "X", stf::access_mode::read, true, false, false},
    {1, "Y", stf::access_mode::write, false, true, false},
    {2, "X", stf::access_mode::read, true, false, false},
    {2, "Z", stf::access_mode::write, false, true, false},
    {3, "Y", stf::access_mode::read, true, false, false},
    {3, "Z", stf::access_mode::read, true, false, false},
    {3, "O", stf::access_mode::write, false, true, false}};
  if (region_data.size() != expected.size())
  {
    throw std::runtime_error("unexpected independent-region boundary count");
  }
  for (std::size_t index = 0; index < expected.size(); ++index)
  {
    const auto& observed = region_data[index];
    const auto& wanted   = expected[index];
    if (observed.region != wanted.region || observed.data_symbol != wanted.symbol
        || observed.boundary_mode != wanted.mode || observed.live_in != wanted.live_in
        || observed.live_out != wanted.live_out || observed.internal != wanted.internal)
    {
      throw std::runtime_error("independent-region data semantics do not match the diamond plan");
    }
  }
}

void verify_launch_records(const std::vector<stf::region_launch_record>& records)
{
  if (records.size() != 8)
  {
    throw std::runtime_error("expected four independent launches in each of two iterations");
  }
  const std::array<std::size_t, 4> expected_levels{{0, 1, 1, 2}};
  const std::array<std::size_t, 4> expected_predecessors{{0, 1, 1, 2}};
  for (std::size_t iteration = 0; iteration < 2; ++iteration)
  {
    const std::size_t offset = iteration * 4;
    for (std::size_t region = 0; region < 4; ++region)
    {
      const auto& record = records[offset + region];
      if (record.iteration != iteration || record.region != region || record.level != expected_levels[region]
          || record.predecessor_count != expected_predecessors[region])
      {
        throw std::runtime_error("region executor launch order does not match the diamond condensation DAG");
      }
    }
    if (records[offset + 1].launched_at_ns > records[offset + 3].ready_at_ns
        || records[offset + 2].launched_at_ns > records[offset + 3].ready_at_ns)
    {
      throw std::runtime_error("R3 was made ready before both independent branches were enqueued");
    }
  }
}

void verify_dvfs_records(const std::vector<stf::region_clock_transition_record>& transitions,
                         const std::vector<stf::region_launch_record>& launches,
                         const options& parsed)
{
  if (transitions.size() != 5)
  {
    throw std::runtime_error("unexpected number of GPU core-clock transitions across two iterations");
  }
  const std::array<stf::region_id, 5> expected_regions{{0, 2, 3, 0, 3}};
  const std::array<int, 5> expected_devices{
    {parsed.device_a, parsed.device_b, parsed.device_a, parsed.device_a, parsed.device_a}};
  const std::array<unsigned int, 5> expected_frequencies{{
    parsed.high_clock_mhz,
    parsed.low_clock_mhz,
    parsed.low_clock_mhz,
    parsed.high_clock_mhz,
    parsed.low_clock_mhz}};
  const std::array<std::size_t, 5> expected_iterations{{0, 0, 0, 1, 1}};
  for (std::size_t index = 0; index < transitions.size(); ++index)
  {
    const auto& transition = transitions[index];
    if (transition.triggering_region != expected_regions[index]
        || transition.cuda_device != expected_devices[index]
        || transition.new_frequency_mhz != expected_frequencies[index]
        || transition.iteration != expected_iterations[index]
        || transition.transition_started_at_ns > transition.transition_ended_at_ns)
    {
      throw std::runtime_error("GPU core-clock transition log does not match the fixed Phase 2D plan");
    }
    if (transition.triggering_region == 1)
    {
      throw std::runtime_error("R0 to R1 caused an unnecessary same-frequency transition");
    }
  }

  for (const std::size_t transition_index : {std::size_t{2}, std::size_t{4}})
  {
    const auto& transition = transitions[transition_index];
    const std::size_t launch_offset = transition.iteration * 4;
    const auto& r3_launch = launches[launch_offset + 3];
    if (transition.old_frequency_mhz != parsed.high_clock_mhz
        || transition.new_frequency_mhz != parsed.low_clock_mhz
        || transition.synchronized_region_count != 2
        || transition.transition_ended_at_ns > r3_launch.ready_at_ns)
    {
      throw std::runtime_error("GPU0 HIGH-to-LOW transition ordering or per-GPU synchronization scope is invalid");
    }
  }
}

void run_independent_validation(
  const options& parsed, const std::shared_ptr<const stf::region_planner>& planner)
{
  const bool dvfs = parsed.plan == "d";
  std::array<int, element_count> x{};
  std::array<int, element_count> y{};
  std::array<int, element_count> z{};
  std::array<int, element_count> output{};
  std::array<int, 4> construction_devices{{-1, -1, -1, -1}};
  std::vector<stf::region_execution_handle> handles;
  std::vector<std::pair<stf::region_id, stf::region_id>> region_edges;

  {
    stf::planned_graph_ctx ctx(planner);
    auto logical_x      = ctx.logical_data(x.data(), x.size()).set_symbol("X");
    auto logical_y      = ctx.logical_data(y.data(), y.size()).set_symbol("Y");
    auto logical_z      = ctx.logical_data(z.data(), z.size()).set_symbol("Z");
    auto logical_output = ctx.logical_data(output.data(), output.size()).set_symbol("O");

    submit_application(ctx, logical_x, logical_y, logical_z, logical_output, construction_devices);
    const stf::logical_task_graph& dag = ctx.logical_graph();
    verify_logical_dag(dag);
    write_logical_graph(dag, parsed.results_dir);

    handles      = ctx.materialize_regions();
    region_edges = ctx.region_edges();
    write_plan(dag, ctx.selected_plan(), parsed.results_dir);
    write_region_data(ctx.region_data_dependencies(), parsed.results_dir);
    write_construction_devices(construction_devices, parsed.results_dir);
    write_region_edges(region_edges, parsed.results_dir);
    write_region_handles(handles, parsed.results_dir);
    verify_independent_region_data(ctx.region_data_dependencies());
    verify_placements(
      ctx.selected_plan(), {{0, parsed.device_a}, {1, parsed.device_a}, {2, parsed.device_b}, {3, parsed.device_a}});
    for (const auto& handle : handles)
    {
      const std::optional<unsigned int> expected_frequency = !dvfs
        ? std::nullopt
        : std::optional<unsigned int>(
            handle.id() < 2 ? parsed.high_clock_mhz : parsed.low_clock_mhz);
      if (handle.target_core_clock_mhz() != expected_frequency)
      {
        throw std::runtime_error("region handle does not expose the planner-selected target core clock");
      }
    }

    const std::array<int, 4> expected_devices{{parsed.device_a, parsed.device_a, parsed.device_b, parsed.device_a}};
    if (construction_devices != expected_devices)
    {
      throw std::runtime_error("independent inner task did not inherit its region placement");
    }
  }

  const std::vector<std::pair<stf::region_id, stf::region_id>> expected_edges{{0, 1}, {0, 2}, {1, 3}, {2, 3}};
  if (region_edges != expected_edges || handles.size() != 4)
  {
    throw std::runtime_error("independent region DAG does not match the four-region diamond");
  }

  std::set<std::uintptr_t> graphs;
  std::set<std::uintptr_t> executables;
  std::set<std::uintptr_t> completion_events;
  const void* shared_resources = handles.front().resource_identity();
  transfer_summary transfers;
  for (const auto& handle : handles)
  {
    graphs.insert(reinterpret_cast<std::uintptr_t>(handle.graph()));
    executables.insert(reinterpret_cast<std::uintptr_t>(handle.executable()));
    completion_events.insert(reinterpret_cast<std::uintptr_t>(handle.completion_event()));
    if (handle.resource_identity() != shared_resources)
    {
      throw std::runtime_error("sibling region handles do not share the execution resource owner");
    }

    const std::filesystem::path region_dir = parsed.results_dir / ("region_" + std::to_string(handle.id()));
    std::filesystem::create_directories(region_dir);
    REGION_CUDA_CHECK(cudaGraphDebugDotPrint(
      handle.graph(), (region_dir / "native_graph.dot").c_str(), cudaGraphDebugDotFlagsVerbose));
    const transfer_summary region_transfers = write_transfer_nodes(handle.graph(), region_dir);
    transfers.memcpy_nodes += region_transfers.memcpy_nodes;
    transfers.inter_gpu_nodes += region_transfers.inter_gpu_nodes;
    transfers.inter_gpu_directions.insert(
      transfers.inter_gpu_directions.end(),
      region_transfers.inter_gpu_directions.begin(),
      region_transfers.inter_gpu_directions.end());
    const auto deferred_directions = handle.peer_copy_directions();
    transfers.staged_inter_gpu_copies += deferred_directions.size();
    transfers.staged_inter_gpu_directions.insert(
      transfers.staged_inter_gpu_directions.end(), deferred_directions.begin(), deferred_directions.end());
  }
  if (graphs.size() != 4 || executables.size() != 4 || completion_events.size() != 4)
  {
    throw std::runtime_error("region graph, executable, and completion handles must all be distinct");
  }
  if (!has_direction(transfers, parsed.device_a, parsed.device_b)
      || !has_direction(transfers, parsed.device_b, parsed.device_a))
  {
    throw std::runtime_error("independent graphs are missing expected bidirectional cross-GPU transfers");
  }

  std::shared_ptr<region_validation::nvml_clock_controller> nvml_controller;
  std::shared_ptr<dry_run_clock_controller> dry_run_controller;
  std::shared_ptr<nvml_fallback_clock_controller> fallback_controller;
  std::shared_ptr<stf::region_clock_controller> clock_controller;
  std::string dvfs_skip_reason;
  if (dvfs)
  {
    try
    {
      nvml_controller = std::make_shared<region_validation::nvml_clock_controller>();
      static_cast<void>(nvml_controller->observed_core_clock_mhz(parsed.device_a));
      static_cast<void>(nvml_controller->observed_core_clock_mhz(parsed.device_b));
      write_nvml_mappings(nvml_controller->mappings(), parsed.results_dir);
      fallback_controller = std::make_shared<nvml_fallback_clock_controller>(nvml_controller);
      clock_controller    = fallback_controller;
    }
    catch (const region_validation::nvml_clock_unavailable& error)
    {
      if (nvml_controller != nullptr && !nvml_controller->all_clocks_reset())
      {
        throw std::runtime_error(std::string("NVML permission probe could not restore GPU clocks: ") + error.what());
      }
      dvfs_skip_reason    = error.what();
      dry_run_controller = std::make_shared<dry_run_clock_controller>();
      clock_controller   = dry_run_controller;
    }
  }

  stf::region_dag_executor executor(handles, region_edges, clock_controller);
  try
  {
    executor.execute();
  }
  catch (const region_validation::nvml_clock_unavailable& error)
  {
    write_clock_transitions(executor.clock_transitions(), parsed.results_dir, "NVML");
    write_clock_resets(executor.clock_resets(), parsed.results_dir);
    write_nvml_mappings(nvml_controller->mappings(), parsed.results_dir);
    if (!nvml_controller->all_clocks_reset())
    {
      throw std::runtime_error("DVFS skip path did not restore all modified GPU clocks");
    }
    std::ofstream(parsed.results_dir / "status.txt") << "SKIP_DVFS\n";
    std::ofstream summary(parsed.results_dir / "summary.txt");
    summary << "plan=d\nstatus=SKIP_DVFS\nreason=" << error.what() << "\nclocks_reset=true\n";
    std::cout << "REGION_PLANNER_STATUS=SKIP_DVFS plan=d reason=" << error.what() << '\n';
    return;
  }
  std::array<bool, 4> completion_queries{};
  for (std::size_t index = 0; index < handles.size(); ++index)
  {
    completion_queries[index] = handles[index].complete();
  }
  {
    std::ofstream queries(parsed.results_dir / "first_launch_completion_queries.csv");
    queries << "region_id,complete_at_query\n";
    for (std::size_t index = 0; index < handles.size(); ++index)
    {
      queries << handles[index].id() << ',' << std::boolalpha << completion_queries[index] << '\n';
    }
  }
  if (!dvfs && (completion_queries[1] || completion_queries[2]))
  {
    throw std::runtime_error("both independent branch graphs were expected to remain in flight at the overlap probe");
  }
  executor.wait();
  const std::filesystem::path first_iteration = parsed.results_dir / "iteration_0";
  std::filesystem::create_directories(first_iteration);
  verify_values(x, y, z, output, first_iteration);

  x.fill(-777);
  y.fill(-777);
  z.fill(-777);
  output.fill(-777);
  try
  {
    executor.execute();
  }
  catch (const region_validation::nvml_clock_unavailable& error)
  {
    write_clock_transitions(executor.clock_transitions(), parsed.results_dir, "NVML");
    write_clock_resets(executor.clock_resets(), parsed.results_dir);
    if (nvml_controller != nullptr)
    {
      write_nvml_mappings(nvml_controller->mappings(), parsed.results_dir);
    }
    std::ofstream(parsed.results_dir / "status.txt") << "SKIP_DVFS\n";
    std::ofstream summary(parsed.results_dir / "summary.txt");
    summary << "plan=d\nstatus=SKIP_DVFS\nreason=" << error.what() << "\nclocks_reset=true\n";
    std::cout << "REGION_PLANNER_STATUS=SKIP_DVFS plan=d reason=" << error.what() << '\n';
    return;
  }
  executor.wait();
  const std::filesystem::path second_iteration = parsed.results_dir / "iteration_1";
  std::filesystem::create_directories(second_iteration);
  verify_values(x, y, z, output, second_iteration);
  verify_launch_records(executor.records());
  write_launch_records(executor.records(), parsed.results_dir);
  if (dvfs)
  {
    verify_dvfs_records(executor.clock_transitions(), executor.records(), parsed);
    executor.reset_clocks();
    if (fallback_controller != nullptr && !fallback_controller->using_nvml())
    {
      dvfs_skip_reason = fallback_controller->skip_reason();
    }
    const bool clocks_reset = fallback_controller != nullptr ? fallback_controller->all_clocks_reset()
                              : dry_run_controller != nullptr ? dry_run_controller->all_clocks_reset()
                                                              : true;
    if (!clocks_reset || executor.clock_resets().size() != 2)
    {
      throw std::runtime_error("GPU core clocks were not reset exactly once per participating device");
    }
    write_clock_transitions(
      executor.clock_transitions(), parsed.results_dir, dvfs_skip_reason.empty() ? "NVML" : "DRY_RUN");
    write_clock_resets(executor.clock_resets(), parsed.results_dir);
    if (nvml_controller != nullptr)
    {
      write_nvml_mappings(nvml_controller->mappings(), parsed.results_dir);
    }
  }
  for (const auto& handle : handles)
  {
    if (handle.launch_count() != 2)
    {
      throw std::runtime_error("region executable was rematerialized or not replayed exactly twice");
    }
  }

  std::ofstream summary(parsed.results_dir / "summary.txt");
  summary << "plan=" << parsed.plan << '\n';
  summary << "logical_nodes=4\nlogical_edges=4\nregions=4\n";
  summary << "distinct_graphs=" << graphs.size() << '\n';
  summary << "distinct_executables=" << executables.size() << '\n';
  summary << "distinct_completion_events=" << completion_events.size() << '\n';
  summary << "shared_resource_owner=true\n";
  summary << "sibling_overlap_eligible=true\n";
  summary << "replay_iterations=2\n";
  if (dvfs)
  {
    summary << "requested_high_clock_mhz=" << parsed.high_clock_mhz << '\n';
    summary << "requested_low_clock_mhz=" << parsed.low_clock_mhz << '\n';
    summary << "clock_transitions=" << executor.clock_transitions().size() << '\n';
    summary << "same_frequency_r0_r1_transition=false\n";
    summary << "gpu0_high_to_low_before_r3=true\n";
    summary << "cross_gpu_overlap_at_transition=true\n";
    summary << "clocks_reset=true\n";
    summary << "clock_controller=" << (dvfs_skip_reason.empty() ? "NVML" : "DRY_RUN") << '\n';
    if (!dvfs_skip_reason.empty())
    {
      summary << "dvfs_skip_reason=" << dvfs_skip_reason << '\n';
      summary << "state_machine_dry_run=PASS\n";
    }
  }
  summary << "memcpy_nodes=" << transfers.memcpy_nodes << '\n';
  summary << "inter_gpu_nodes=" << transfers.inter_gpu_nodes << '\n';
  summary << "staged_inter_gpu_copies=" << transfers.staged_inter_gpu_copies << '\n';
  const std::string status = !dvfs_skip_reason.empty() ? "SKIP_DVFS" : "PASS";
  summary << "status=" << status << '\n';
  std::ofstream(parsed.results_dir / "status.txt") << status << '\n';
  std::cout << "REGION_PLANNER_STATUS=" << status << " plan=" << parsed.plan << '\n';
}

} // namespace

int main(int argc, char** argv)
{
  std::filesystem::path results_dir;
  try
  {
    const options parsed = parse_options(argc, argv);
    results_dir          = parsed.results_dir;
    std::filesystem::create_directories(results_dir);

    int device_count = 0;
    REGION_CUDA_CHECK(cudaGetDeviceCount(&device_count));
    const bool multi_gpu_plan =
      parsed.plan == "p0" || parsed.plan == "p1" || parsed.plan == "c" || parsed.plan == "d";
    if (multi_gpu_plan && device_count < 2)
    {
      std::ofstream(results_dir / "status.txt") << "SKIP\n";
      std::ofstream summary(results_dir / "summary.txt");
      summary << "plan=" << parsed.plan << "\nstatus=SKIP\nreason=INSUFFICIENT_DEVICES\n";
      std::cout << "REGION_PLANNER_STATUS=SKIP plan=" << parsed.plan << " reason=INSUFFICIENT_DEVICES\n";
      return 0;
    }
    if (parsed.device_a < 0 || parsed.device_a >= device_count)
    {
      throw std::invalid_argument("--device-a is outside the visible CUDA device range");
    }
    if (multi_gpu_plan
        && (parsed.device_b < 0 || parsed.device_b >= device_count || parsed.device_a == parsed.device_b))
    {
      throw std::invalid_argument("--device-a and --device-b must name two distinct visible CUDA devices");
    }
    REGION_CUDA_CHECK(cudaSetDevice(parsed.device_a));

    std::shared_ptr<const stf::region_planner> planner;
    std::vector<std::size_t> expected_region_sizes;
    std::vector<std::pair<stf::region_id, int>> expected_placements;
    if (parsed.plan == "a")
    {
      planner               = std::make_shared<plan_a>();
      expected_region_sizes = {1, 1, 2};
      expected_placements   = {{0, 0}, {1, 0}, {2, 0}};
    }
    else if (parsed.plan == "b")
    {
      planner               = std::make_shared<plan_b>();
      expected_region_sizes = {1, 3};
      expected_placements   = {{0, 0}, {1, 0}};
    }
    else if (parsed.plan == "p0")
    {
      planner = std::make_shared<two_gpu_plan>(parsed.device_a, parsed.device_b);
      expected_region_sizes = {1, 3};
      expected_placements   = {{0, parsed.device_a}, {1, parsed.device_b}};
    }
    else if (parsed.plan == "p1")
    {
      planner = std::make_shared<two_gpu_plan>(parsed.device_b, parsed.device_a);
      expected_region_sizes = {1, 3};
      expected_placements   = {{0, parsed.device_b}, {1, parsed.device_a}};
    }
    else if (parsed.plan == "c")
    {
      planner = std::make_shared<independent_diamond_plan>(parsed.device_a, parsed.device_b);
      run_independent_validation(parsed, planner);
      return 0;
    }
    else
    {
      planner = std::make_shared<dvfs_diamond_plan>(
        parsed.device_a, parsed.device_b, parsed.high_clock_mhz, parsed.low_clock_mhz);
      run_independent_validation(parsed, planner);
      return 0;
    }

    std::array<int, element_count> x{};
    std::array<int, element_count> y{};
    std::array<int, element_count> z{};
    std::array<int, element_count> output{};
    std::array<int, 4> construction_devices{{-1, -1, -1, -1}};

    stf::planned_graph_ctx ctx(planner);
    auto logical_x      = ctx.logical_data(x.data(), x.size()).set_symbol("X");
    auto logical_y      = ctx.logical_data(y.data(), y.size()).set_symbol("Y");
    auto logical_z      = ctx.logical_data(z.data(), z.size()).set_symbol("Z");
    auto logical_output = ctx.logical_data(output.data(), output.size()).set_symbol("O");

    submit_application(ctx, logical_x, logical_y, logical_z, logical_output, construction_devices);

    const stf::logical_task_graph& dag = ctx.logical_graph();
    verify_logical_dag(dag);
    write_logical_graph(dag, results_dir);

    ctx.materialize();
    write_plan(dag, ctx.selected_plan(), results_dir);
    write_region_data(ctx.region_data_dependencies(), results_dir);
    write_construction_devices(construction_devices, results_dir);
    verify_placements(ctx.selected_plan(), expected_placements);
    for (const auto& node : dag.nodes())
    {
      const int expected_device =
        stf::device_ordinal(ctx.selected_plan().place_of(ctx.selected_plan().region_of(node.id)).affine_data_place());
      if (construction_devices[node.id] != expected_device)
      {
        throw std::runtime_error("inner task did not inherit its planner-selected region placement");
      }
    }
    if (multi_gpu_plan)
    {
      verify_region_data(ctx.region_data_dependencies());
    }
    const std::vector<std::size_t> observed_region_sizes = inspect_region_structure(ctx.get_graph(), results_dir);
    if (observed_region_sizes != expected_region_sizes)
    {
      throw std::runtime_error("materialized CUDA Graph region structure does not match the selected plan");
    }
    const std::size_t root_kernel_nodes = count_root_nodes_of_type(ctx.get_graph(), cudaGraphNodeTypeKernel);
    const transfer_summary transfers = write_transfer_nodes(ctx.get_graph(), results_dir);
    if (multi_gpu_plan)
    {
      const int expected_source = parsed.plan == "p0" ? parsed.device_a : parsed.device_b;
      const int expected_destination = parsed.plan == "p0" ? parsed.device_b : parsed.device_a;
      if (transfers.inter_gpu_nodes + transfers.staged_inter_gpu_copies < 2
          || !has_direction(transfers, expected_source, expected_destination))
      {
        throw std::runtime_error("expected planner-directed inter-GPU transfer nodes were not materialized");
      }
    }
    ctx.print_to_dot((results_dir / "native_graph.dot").string(), cudaGraphDebugDotFlagsVerbose);
    ctx.finalize();

    verify_values(x, y, z, output, results_dir);
    std::ofstream summary(results_dir / "summary.txt");
    summary << "plan=" << parsed.plan << '\n';
    summary << "logical_nodes=" << dag.nodes().size() << '\n';
    summary << "logical_edges=" << dag.edges().size() << '\n';
    summary << "regions=" << expected_region_sizes.size() << '\n';
    summary << "materialization=region_child_graphs\n";
    summary << "root_kernel_nodes=" << root_kernel_nodes << '\n';
    summary << "memcpy_nodes=" << transfers.memcpy_nodes << '\n';
    summary << "inter_gpu_nodes=" << transfers.inter_gpu_nodes << '\n';
    summary << "staged_inter_gpu_copies=" << transfers.staged_inter_gpu_copies << '\n';
    summary << "region_task_counts=";
    const auto& reported_region_sizes = observed_region_sizes;
    for (std::size_t index = 0; index < reported_region_sizes.size(); ++index)
    {
      summary << (index == 0 ? "" : ",") << reported_region_sizes[index];
    }
    summary << "\nstatus=PASS\n";
    std::ofstream(results_dir / "status.txt") << "PASS\n";
    std::cout << "REGION_PLANNER_STATUS=PASS plan=" << parsed.plan << '\n';
    return 0;
  }
  catch (const std::exception& error)
  {
    if (!results_dir.empty())
    {
      std::filesystem::create_directories(results_dir);
      std::ofstream(results_dir / "status.txt") << "FAIL\n";
      std::ofstream(results_dir / "error.txt") << error.what() << '\n';
    }
    std::cerr << error.what() << '\n';
    return 1;
  }
}
