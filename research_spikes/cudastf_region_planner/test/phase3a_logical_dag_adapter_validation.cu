//===----------------------------------------------------------------------===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "../oracle/logical_task_graph_adapter.cuh"

#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace phase3a = cudastf_region_spike::phase3a;
namespace stf     = cuda::experimental::stf;

int main()
{
  try
  {
    std::vector<stf::logical_task_node> nodes(4);
    nodes[0].id           = 0;
    nodes[0].symbol       = "T1";
    nodes[0].dependencies = {{0, "X", stf::access_mode::write, "device:auto"}};
    nodes[1].id           = 1;
    nodes[1].symbol       = "T2";
    nodes[1].dependencies = {{0, "X", stf::access_mode::read, "device:auto"},
                             {1, "Y", stf::access_mode::write, "device:auto"}};
    nodes[2].id           = 2;
    nodes[2].symbol       = "T3";
    nodes[2].dependencies = {{0, "X", stf::access_mode::read, "device:auto"},
                             {2, "Z", stf::access_mode::write, "device:auto"}};
    nodes[3].id           = 3;
    nodes[3].symbol       = "T4";
    nodes[3].dependencies = {{1, "Y", stf::access_mode::read, "device:auto"},
                             {2, "Z", stf::access_mode::read, "device:auto"}};

    const stf::logical_task_graph retained_dag(std::move(nodes));
    const phase3a::logical_dag oracle_dag = phase3a::make_oracle_dag(
      retained_dag,
      [](const stf::logical_task_graph&,
         const stf::logical_task_id from,
         const stf::logical_task_id to) {
        return phase3a::logical_edge_metadata{
          "retained_edge_" + std::to_string(from) + '_' + std::to_string(to),
          static_cast<double>(from + to + 1)};
      });

    if (oracle_dag.tasks().size() != 4 || oracle_dag.dependencies().size() != 4
        || oracle_dag.topological_order().size() != 4 || oracle_dag.tasks()[2].symbol != "T3")
    {
      throw std::runtime_error("retained logical DAG adapter produced unexpected metadata");
    }

    const phase3a::execution_plan oracle_plan{
      {0, 0, 1, 2}, {0, 1, 0}, {1800, 800, 1800}};
    const stf::region_plan runtime_plan = phase3a::make_region_plan(oracle_plan);
    if (runtime_plan.region_of(2) != 1 || runtime_plan.region_count() != 3
        || runtime_plan.target_core_clock_mhz(1) != 800)
    {
      throw std::runtime_error("oracle execution-plan adapter produced an unexpected CUDASTF region plan");
    }

    std::cout << "Phase 3A logical_task_graph adapter PASS\n";
    return 0;
  }
  catch (const std::exception& error)
  {
    std::cerr << "Phase 3A logical_task_graph adapter FAIL: " << error.what() << '\n';
    return 1;
  }
}
