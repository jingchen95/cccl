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
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace spike = cudastf_region_spike;
namespace stf   = cuda::experimental::stf;

namespace
{
struct region_result
{
  std::string plan;
  std::string region;
  std::string tasks;
  std::string graph_handle;
  std::string exec_handle;
  std::size_t node_count = 0;
  std::size_t edge_count = 0;
  double construction_us = 0.0;
  double prologue_us     = 0.0;
  double graph_access_us = 0.0;
  double instantiate_us  = 0.0;
  double first_launch_us = 0.0;
  spike::latency_stats replay;
};

template <typename Body>
region_result materialize_region(
  stf::stackable_ctx& ctx,
  const std::filesystem::path& results_dir,
  std::string plan,
  std::string region,
  std::string tasks,
  int repetitions,
  std::ofstream& raw_latency,
  Body&& body)
{
  region_result result;
  result.plan   = std::move(plan);
  result.region = std::move(region);
  result.tasks  = std::move(tasks);

  result.construction_us = spike::elapsed_us([&] {
    ctx.push();
    body();
  });

  stf::launchable_graph_handle handle;
  result.prologue_us = spike::elapsed_us([&] { handle = ctx.pop_prologue(); });

  cudaGraph_t graph{};
  result.graph_access_us = spike::elapsed_us([&] { graph = handle.graph(); });
  const spike::graph_snapshot snapshot = spike::inspect_graph(graph);
  result.graph_handle                  = spike::handle_string(graph);
  result.node_count                    = snapshot.nodes.size();
  result.edge_count                    = snapshot.edge_sources.size();
  spike::write_dot(graph, results_dir / (result.plan + "_" + result.region + ".dot"));

  cudaGraphExec_t exec{};
  result.instantiate_us = spike::elapsed_us([&] { exec = handle.exec(); });
  result.exec_handle    = spike::handle_string(exec);

  result.first_launch_us = spike::elapsed_us([&] {
    handle.launch();
    CUDA_CHECK(cudaStreamSynchronize(handle.stream()));
  });
  raw_latency << result.plan << ',' << result.region << ",first_launch,0," << result.first_launch_us << '\n';

  std::vector<double> replay_samples;
  replay_samples.reserve(static_cast<std::size_t>(repetitions));
  for (int iteration = 0; iteration < repetitions; ++iteration)
  {
    const double sample = spike::elapsed_us([&] {
      handle.launch();
      CUDA_CHECK(cudaStreamSynchronize(handle.stream()));
    });
    replay_samples.push_back(sample);
    raw_latency << result.plan << ',' << result.region << ",replay," << iteration << ',' << sample << '\n';
  }
  result.replay = spike::summarize_latencies(std::move(replay_samples));

  // Every launch on the handle's support stream is complete before the epilogue
  // unfreezes data and invalidates all copies of the handle.
  ctx.pop_epilogue();
  if (handle.valid())
  {
    throw std::runtime_error("pop_epilogue() did not invalidate launchable_graph_handle");
  }
  return result;
}

std::vector<region_result> run_plan(
  const std::string& plan, const std::filesystem::path& results_dir, int repetitions, std::ofstream& raw_latency)
{
  spike::host_workload workload;
  stf::stackable_ctx ctx;
  auto x      = ctx.logical_data(workload.x.data(), workload.x.size()).set_symbol("X");
  auto y      = ctx.logical_data(workload.y.data(), workload.y.size()).set_symbol("Y");
  auto z      = ctx.logical_data(workload.z.data(), workload.z.size()).set_symbol("Z");
  auto output = ctx.logical_data(workload.output.data(), workload.output.size()).set_symbol("O");
  const stf::exec_place place = stf::exec_place::device(0);
  std::vector<region_result> results;

  if (plan == "plan_a")
  {
    results.push_back(materialize_region(
      ctx, results_dir, plan, "region_a", "T1", repetitions, raw_latency, [&] { spike::submit_t1(ctx, place, x); }));
    results.push_back(materialize_region(
      ctx, results_dir, plan, "region_b", "T2;T3", repetitions, raw_latency, [&] {
        spike::submit_t2(ctx, place, x, y);
        spike::submit_t3(ctx, place, x, z);
      }));
    results.push_back(materialize_region(
      ctx, results_dir, plan, "region_c", "T4", repetitions, raw_latency, [&] {
        spike::submit_t4(ctx, place, y, z, output);
      }));
  }
  else
  {
    results.push_back(materialize_region(
      ctx, results_dir, plan, "region_a", "T1;T2;T3", repetitions, raw_latency, [&] {
        spike::submit_t1(ctx, place, x);
        spike::submit_t2(ctx, place, x, y);
        spike::submit_t3(ctx, place, x, z);
      }));
    results.push_back(materialize_region(
      ctx, results_dir, plan, "region_b", "T4", repetitions, raw_latency, [&] {
        spike::submit_t4(ctx, place, y, z, output);
      }));
  }

  ctx.finalize();
  spike::verify_output(workload);
  return results;
}

void write_region_csv(const std::filesystem::path& path, const std::vector<region_result>& results)
{
  std::ofstream out(path);
  out << "plan,region,tasks,graph_handle,exec_handle,node_count,edge_count,construction_us,pop_prologue_us,"
         "graph_access_us,instantiate_us,first_launch_us,replay_mean_us,replay_median_us,replay_min_us,replay_max_us\n";
  for (const region_result& result : results)
  {
    out << result.plan << ',' << result.region << ',' << spike::csv_escape(result.tasks) << ',' << result.graph_handle
        << ',' << result.exec_handle << ',' << result.node_count << ',' << result.edge_count << ','
        << result.construction_us << ',' << result.prologue_us << ',' << result.graph_access_us << ','
        << result.instantiate_us << ',' << result.first_launch_us << ',' << result.replay.mean_us << ','
        << result.replay.median_us << ',' << result.replay.min_us << ',' << result.replay.max_us << '\n';
  }
}
} // namespace

int main(int argc, char** argv)
{
  const std::filesystem::path results_dir = spike::parse_results_dir(argc, argv, "results/s3");
  const int repetitions                   = spike::parse_integer_argument(argc, argv, "--repetitions", 20);
  try
  {
    spike::ensure_directory(results_dir);
    std::ofstream raw_latency(results_dir / "raw_latency.csv");
    raw_latency << "plan,region,phase,iteration,latency_us\n";
    const std::vector<region_result> plan_a = run_plan("plan_a", results_dir, repetitions, raw_latency);
    const std::vector<region_result> plan_b = run_plan("plan_b", results_dir, repetitions, raw_latency);
    write_region_csv(results_dir / "plan_a_regions.csv", plan_a);
    write_region_csv(results_dir / "plan_b_regions.csv", plan_b);

    spike::append_json_summary(
      results_dir,
      "S3-planned-rematerialization",
      "PASS",
      "The same task submission helpers were materialized under two valid region plans; every region was inspected, "
      "instantiated, and replayed");
    spike::append_json_summary(
      results_dir,
      "S3-post-hoc-coarsening",
      "FAIL",
      "No API regroups already-submitted graph_ctx tasks; stackable region boundaries must be chosen at submission "
      "time");
    spike::append_json_summary(
      results_dir,
      "S3",
      "PARTIAL",
      "Planned rematerialization works, but post-hoc regrouping is absent and only one top-level two-phase pop may "
      "be pending per stackable_ctx");
    std::cout << "SPIKE_STATUS=PARTIAL\n";
    return 0;
  }
  catch (const std::exception& error)
  {
    spike::append_json_summary(results_dir, "S3", "FAIL", error.what());
    std::cerr << error.what() << '\n';
    std::cout << "SPIKE_STATUS=FAIL\n";
    return 1;
  }
}
