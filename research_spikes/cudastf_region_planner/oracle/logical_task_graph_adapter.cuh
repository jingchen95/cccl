//===----------------------------------------------------------------------===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef CUDASTF_REGION_PLANNER_ORACLE_LOGICAL_TASK_GRAPH_ADAPTER_CUH
#define CUDASTF_REGION_PLANNER_ORACLE_LOGICAL_TASK_GRAPH_ADAPTER_CUH

#include "plan_oracle.hpp"

#include <cuda/experimental/__stf/graph/logical_task_graph.cuh>

#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace cudastf_region_spike::phase3a
{
struct logical_edge_metadata
{
  std::string data_symbol;
  double data_units = 1.0;
};

using logical_edge_metadata_provider = std::function<logical_edge_metadata(
  const cuda::experimental::stf::logical_task_graph&,
  cuda::experimental::stf::logical_task_id,
  cuda::experimental::stf::logical_task_id)>;

[[nodiscard]] inline logical_dag make_oracle_dag(
  const cuda::experimental::stf::logical_task_graph& dag,
  const logical_edge_metadata_provider& metadata_provider)
{
  std::vector<task_descriptor> tasks;
  tasks.reserve(dag.nodes().size());
  for (const cuda::experimental::stf::logical_task_node& node : dag.nodes())
  {
    tasks.push_back({node.id, node.symbol});
  }

  std::vector<dependency_descriptor> dependencies;
  dependencies.reserve(dag.edges().size());
  for (const auto& [from, to] : dag.edges())
  {
    const logical_edge_metadata metadata = metadata_provider(dag, from, to);
    dependencies.push_back({from, to, metadata.data_symbol, metadata.data_units});
  }
  return logical_dag(std::move(tasks), std::move(dependencies));
}

[[nodiscard]] inline logical_dag make_oracle_dag(const cuda::experimental::stf::logical_task_graph& dag)
{
  return make_oracle_dag(
    dag,
    [](const cuda::experimental::stf::logical_task_graph&,
       const cuda::experimental::stf::logical_task_id from,
       const cuda::experimental::stf::logical_task_id to) {
      return logical_edge_metadata{"task_" + std::to_string(from) + "_to_task_" + std::to_string(to), 1.0};
    });
}

[[nodiscard]] inline cuda::experimental::stf::region_plan make_region_plan(const execution_plan& plan)
{
  cuda::experimental::stf::region_plan result(plan.task_regions.size());
  for (task_id task = 0; task < plan.task_regions.size(); ++task)
  {
    result.assign(task, plan.task_regions[task]);
  }
  for (region_id region = 0; region < plan.region_count(); ++region)
  {
    result.place(region, cuda::experimental::stf::exec_place::device(plan.region_gpus[region]));
    result.target_core_clock_mhz(region, plan.region_frequencies_mhz[region]);
  }
  return result;
}
}

#endif // CUDASTF_REGION_PLANNER_ORACLE_LOGICAL_TASK_GRAPH_ADAPTER_CUH
