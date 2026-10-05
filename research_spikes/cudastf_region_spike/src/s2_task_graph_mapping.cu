//===----------------------------------------------------------------------===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "graph_inspector.hpp"
#include "result_writer.hpp"
#include "spike_common.hpp"

#include <cuda/experimental/stf.cuh>
#include <cuda_runtime.h>

#include <array>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace spike = cudastf_region_spike;
namespace stf   = cuda::experimental::stf;

namespace
{
struct task_marker
{
  const char* name;
};

struct task_record
{
  std::string name;
  int unique_id  = -1;
  int mapping_id = -1;
  std::string exec_place;
  cudaGraph_t submitted_child_graph = nullptr;
  spike::graph_snapshot submitted_child_snapshot;
};

void CUDART_CB marker_callback(void*) {}

cudaGraphNode_t add_marker(cudaGraph_t graph, task_marker* marker)
{
  cudaHostNodeParams params{};
  params.fn       = marker_callback;
  params.userData = marker;
  cudaGraphNode_t node{};
  CUDA_CHECK(cudaGraphAddHostNode(&node, graph, nullptr, 0, &params));
  return node;
}

template <typename Kernel>
cudaGraphNode_t add_kernel(
  cudaGraph_t graph, cudaGraphNode_t dependency, Kernel kernel, void** arguments)
{
  cudaKernelNodeParams params{};
  params.func           = reinterpret_cast<void*>(kernel);
  params.gridDim        = spike::grid_size(spike::element_count);
  params.blockDim       = dim3(128);
  params.sharedMemBytes = 0;
  params.kernelParams   = arguments;
  params.extra          = nullptr;
  cudaGraphNode_t node{};
  CUDA_CHECK(cudaGraphAddKernelNode(&node, graph, &dependency, 1, &params));
  return node;
}

std::string node_types(const spike::graph_snapshot& snapshot)
{
  std::ostringstream out;
  bool first = true;
  for (const auto& [type_value, count] : snapshot.type_counts)
  {
    if (!first)
    {
      out << ';';
    }
    first = false;
    out << spike::node_type_name(static_cast<cudaGraphNodeType>(type_value)) << ':' << count;
  }
  return out.str();
}

task_marker* marker_from_child(cudaGraph_t child)
{
  const spike::graph_snapshot snapshot = spike::inspect_graph(child);
  for (const cudaGraphNode_t node : snapshot.nodes)
  {
    cudaGraphNodeType type{};
    CUDA_CHECK(cudaGraphNodeGetType(node, &type));
    if (type == cudaGraphNodeTypeHost)
    {
      cudaHostNodeParams params{};
      CUDA_CHECK(cudaGraphHostNodeGetParams(node, &params));
      if (params.fn == marker_callback)
      {
        return static_cast<task_marker*>(params.userData);
      }
    }
  }
  return nullptr;
}
} // namespace

int main(int argc, char** argv)
{
  const std::filesystem::path results_dir = spike::parse_results_dir(argc, argv, "results/s2");
  try
  {
    spike::ensure_directory(results_dir);
    spike::host_workload workload;
    std::array<task_marker, 4> markers{{{"T1"}, {"T2"}, {"T3"}, {"T4"}}};
    std::vector<task_record> records;
    records.reserve(markers.size());

    stf::graph_ctx ctx;
    auto x      = ctx.logical_data(workload.x.data(), workload.x.size()).set_symbol("X");
    auto y      = ctx.logical_data(workload.y.data(), workload.y.size()).set_symbol("Y");
    auto z      = ctx.logical_data(workload.z.data(), workload.z.size()).set_symbol("Z");
    auto output = ctx.logical_data(workload.output.data(), workload.output.size()).set_symbol("O");
    const stf::exec_place place = stf::exec_place::device(0);

    {
      auto task = ctx.task(place, x.write());
      task.set_symbol("T1");
      task_record record{"T1", task.get_unique_id(), task.get_mapping_id(), task.get_exec_place().to_string()};
      task->*[&](cudaGraph_t child, auto x_view) {
        record.submitted_child_graph = child;
        const cudaGraphNode_t marker = add_marker(child, &markers[0]);
        int* x_ptr                   = x_view.data_handle();
        std::size_t count            = spike::element_count;
        void* arguments[]            = {&x_ptr, &count};
        add_kernel(child, marker, spike::t1_kernel, arguments);
        record.submitted_child_snapshot = spike::inspect_graph(child);
      };
      records.push_back(std::move(record));
    }
    {
      auto task = ctx.task(place, x.read(), y.write());
      task.set_symbol("T2");
      task_record record{"T2", task.get_unique_id(), task.get_mapping_id(), task.get_exec_place().to_string()};
      task->*[&](cudaGraph_t child, auto x_view, auto y_view) {
        record.submitted_child_graph = child;
        const cudaGraphNode_t marker = add_marker(child, &markers[1]);
        const int* x_ptr             = x_view.data_handle();
        int* y_ptr                   = y_view.data_handle();
        std::size_t count            = spike::element_count;
        void* arguments[]            = {&x_ptr, &y_ptr, &count};
        add_kernel(child, marker, spike::t2_kernel, arguments);
        record.submitted_child_snapshot = spike::inspect_graph(child);
      };
      records.push_back(std::move(record));
    }
    {
      auto task = ctx.task(place, x.read(), z.write());
      task.set_symbol("T3");
      task_record record{"T3", task.get_unique_id(), task.get_mapping_id(), task.get_exec_place().to_string()};
      task->*[&](cudaGraph_t child, auto x_view, auto z_view) {
        record.submitted_child_graph = child;
        const cudaGraphNode_t marker = add_marker(child, &markers[2]);
        const int* x_ptr             = x_view.data_handle();
        int* z_ptr                   = z_view.data_handle();
        std::size_t count            = spike::element_count;
        void* arguments[]            = {&x_ptr, &z_ptr, &count};
        add_kernel(child, marker, spike::t3_kernel, arguments);
        record.submitted_child_snapshot = spike::inspect_graph(child);
      };
      records.push_back(std::move(record));
    }
    {
      auto task = ctx.task(place, y.read(), z.read(), output.write());
      task.set_symbol("T4");
      task_record record{"T4", task.get_unique_id(), task.get_mapping_id(), task.get_exec_place().to_string()};
      task->*[&](cudaGraph_t child, auto y_view, auto z_view, auto output_view) {
        record.submitted_child_graph = child;
        const cudaGraphNode_t marker = add_marker(child, &markers[3]);
        const int* y_ptr             = y_view.data_handle();
        const int* z_ptr             = z_view.data_handle();
        int* output_ptr              = output_view.data_handle();
        std::size_t count            = spike::element_count;
        void* arguments[]            = {&y_ptr, &z_ptr, &output_ptr, &count};
        add_kernel(child, marker, spike::t4_kernel, arguments);
        record.submitted_child_snapshot = spike::inspect_graph(child);
      };
      records.push_back(std::move(record));
    }

    std::ofstream task_csv(results_dir / "task_child_graphs.csv");
    task_csv << "task,unique_id,mapping_id,exec_place,submitted_child_handle,child_node_count,child_node_types\n";
    for (const task_record& record : records)
    {
      task_csv << record.name << ',' << record.unique_id << ',' << record.mapping_id << ','
               << spike::csv_escape(record.exec_place) << ','
               << spike::handle_string(record.submitted_child_graph) << ','
               << record.submitted_child_snapshot.nodes.size() << ','
               << spike::csv_escape(node_types(record.submitted_child_snapshot)) << '\n';
    }

    cudaGraph_t parent_graph                  = ctx.get_graph();
    const spike::graph_snapshot parent_before = spike::inspect_graph(parent_graph);
    std::ofstream mapping_csv(results_dir / "parent_child_mapping.csv");
    mapping_csv
      << "parent_node,embedded_child_handle,marker_task,submitted_child_handle,raw_handle_equal,mapping_basis\n";
    std::size_t mapped_count     = 0;
    std::size_t unmatched_count = 0;
    for (const cudaGraphNode_t node : parent_before.nodes)
    {
      cudaGraphNodeType type{};
      CUDA_CHECK(cudaGraphNodeGetType(node, &type));
      if (type != cudaGraphNodeTypeGraph)
      {
        continue;
      }

      cudaGraph_t embedded_child{};
      CUDA_CHECK(cudaGraphChildGraphNodeGetGraph(node, &embedded_child));
      task_marker* marker = marker_from_child(embedded_child);
      const task_record* matched_record = nullptr;
      if (marker != nullptr)
      {
        for (const task_record& record : records)
        {
          if (record.name == marker->name)
          {
            matched_record = &record;
            break;
          }
        }
      }

      if (matched_record == nullptr)
      {
        ++unmatched_count;
        mapping_csv << spike::handle_string(node) << ',' << spike::handle_string(embedded_child)
                    << ",<non-task-or-unmarked>,,false,none\n";
      }
      else
      {
        ++mapped_count;
        mapping_csv << spike::handle_string(node) << ',' << spike::handle_string(embedded_child) << ','
                    << matched_record->name << ',' << spike::handle_string(matched_record->submitted_child_graph) << ','
                    << (embedded_child == matched_record->submitted_child_graph ? "true" : "false")
                    << ",explicit_host_node_marker\n";
      }
    }

    ctx.finalize();
    spike::verify_output(workload);
    const bool all_mapped = mapped_count == records.size();
    spike::append_json_summary(
      results_dir,
      "S2a",
      all_mapped ? "PARTIAL" : "FAIL",
      all_mapped
        ? "All four task child nodes mapped by explicit marker; CUDASTF exposes no uninstrumented "
          "task-to-node association"
        : "Explicit marker mapping did not recover all four task child nodes");
    spike::append_json_summary(
      results_dir,
      "S2b",
      "FAIL",
      "No public complete logical-DAG accessor; per-task IDs/dependencies are visible only while retaining task "
      "objects, and complete predecessor/successor payloads are internal to deferred stream reordering");
    spike::append_json_summary(
      results_dir,
      "S2",
      all_mapped ? "PARTIAL" : "FAIL",
      "marker-mapped=" + std::to_string(mapped_count) + ", unmatched child nodes=" + std::to_string(unmatched_count));
    std::cout << "SPIKE_STATUS=" << (all_mapped ? "PARTIAL" : "FAIL") << "\nmarker_mapped=" << mapped_count
              << " unmatched_child_nodes=" << unmatched_count << '\n';
    return all_mapped ? 0 : 1;
  }
  catch (const std::exception& error)
  {
    spike::append_json_summary(results_dir, "S2", "FAIL", error.what());
    std::cerr << error.what() << '\n';
    std::cout << "SPIKE_STATUS=FAIL\n";
    return 1;
  }
}
