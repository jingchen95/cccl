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

#include <filesystem>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace spike = cudastf_region_spike;
namespace stf   = cuda::experimental::stf;

int main(int argc, char** argv)
{
  const std::filesystem::path results_dir = spike::parse_results_dir(argc, argv, "results/s1");
  try
  {
    spike::ensure_directory(results_dir);
    spike::host_workload workload;
    stf::graph_ctx ctx;
    auto x      = ctx.logical_data(workload.x.data(), workload.x.size()).set_symbol("X");
    auto y      = ctx.logical_data(workload.y.data(), workload.y.size()).set_symbol("Y");
    auto z      = ctx.logical_data(workload.z.data(), workload.z.size()).set_symbol("Z");
    auto output = ctx.logical_data(workload.output.data(), workload.output.size()).set_symbol("O");
    const stf::exec_place place = stf::exec_place::device(0);

    spike::submit_t1(ctx, place, x);
    spike::submit_t2(ctx, place, x, y);
    spike::submit_t3(ctx, place, x, z);
    spike::submit_t4(ctx, place, y, z, output);

    cudaGraph_t parent_graph = ctx.get_graph();
    const spike::graph_snapshot before_submit = spike::inspect_graph(parent_graph);
    const auto shared_graph                    = ctx.get_shared_graph();
    if (!shared_graph || *shared_graph != parent_graph)
    {
      throw std::runtime_error("get_shared_graph() and get_graph() disagree");
    }

    ctx.submit();
    const auto exec_graph = ctx.get_exec_graph();
    if (!exec_graph || *exec_graph == nullptr)
    {
      throw std::runtime_error("get_exec_graph() was null after submit()");
    }

    const spike::graph_snapshot final_snapshot = spike::inspect_graph(parent_graph);
    spike::write_graph_csv(parent_graph, results_dir / "nodes.csv", results_dir / "edges.csv", "parent");
    spike::write_dot(parent_graph, results_dir / "parent_graph.dot");
    ctx.finalize();
    spike::verify_output(workload);

    std::ostringstream detail;
    detail << "public graph handle=" << spike::handle_string(parent_graph)
           << ", exec handle=" << spike::handle_string(*exec_graph) << ", pre-submit nodes="
           << before_submit.nodes.size() << ", final nodes=" << final_snapshot.nodes.size() << ", edges="
           << final_snapshot.edge_sources.size() << ", child nodes=" << final_snapshot.count(cudaGraphNodeTypeGraph)
           << ", memcpy nodes=" << final_snapshot.count(cudaGraphNodeTypeMemcpy) << ", memset nodes="
           << final_snapshot.count(cudaGraphNodeTypeMemset);
    spike::append_json_summary(results_dir, "S1", "PASS", detail.str());
    std::cout << "SPIKE_STATUS=PASS\n" << detail.str() << '\n';
    return 0;
  }
  catch (const std::exception& error)
  {
    spike::append_json_summary(results_dir, "S1", "FAIL", error.what());
    std::cerr << error.what() << '\n';
    std::cout << "SPIKE_STATUS=FAIL\n";
    return 1;
  }
}
