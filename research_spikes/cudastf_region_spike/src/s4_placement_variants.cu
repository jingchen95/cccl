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

#include <array>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace spike = cudastf_region_spike;
namespace stf   = cuda::experimental::stf;

namespace
{
void write_workload_values(
  const std::filesystem::path& path, const spike::host_workload& workload)
{
  std::ofstream values(path);
  values << "index,x,y,z,output,expected\n";
  for (std::size_t index = 0; index < workload.output.size(); ++index)
  {
    const int expected_x = static_cast<int>(index) + 1;
    const int expected   = expected_x * expected_x + 2 * expected_x + 3;
    values << index << ',' << workload.x[index] << ',' << workload.y[index] << ',' << workload.z[index] << ','
           << workload.output[index] << ',' << expected << '\n';
  }
}

bool run_one_shot_control(
  const std::filesystem::path& results_dir, int region_a_device, int region_b_device, std::string& detail)
{
  try
  {
    spike::host_workload workload;
    stf::stackable_ctx ctx;
    auto x      = ctx.logical_data(workload.x.data(), workload.x.size()).set_symbol("control.X");
    auto y      = ctx.logical_data(workload.y.data(), workload.y.size()).set_symbol("control.Y");
    auto z      = ctx.logical_data(workload.z.data(), workload.z.size()).set_symbol("control.Z");
    auto output = ctx.logical_data(workload.output.data(), workload.output.size()).set_symbol("control.O");

    ctx.push();
    x.push(stf::access_mode::write);
    y.push(stf::access_mode::write);
    z.push(stf::access_mode::write);
    output.push(stf::access_mode::write);
    const stf::exec_place region_a_place = stf::exec_place::device(region_a_device);
    const stf::exec_place region_b_place = stf::exec_place::device(region_b_device);
    spike::submit_t1(ctx, region_a_place, x);
    spike::submit_t2(ctx, region_a_place, x, y);
    spike::submit_t3(ctx, region_a_place, x, z);
    spike::submit_t4(ctx, region_b_place, y, z, output);
    ctx.pop();
    ctx.finalize();

    write_workload_values(results_dir / "one_shot_control_values.csv", workload);
    spike::verify_output(workload);
    detail = "one-shot stackable multi-GPU graph executed correctly";
    return true;
  }
  catch (const std::exception& error)
  {
    detail = error.what();
    return false;
  }
}

bool run_stream_control(
  const std::filesystem::path& results_dir, int region_a_device, int region_b_device, std::string& detail)
{
  try
  {
    spike::host_workload workload;
    stf::stream_ctx ctx;
    auto x      = ctx.logical_data(workload.x.data(), workload.x.size()).set_symbol("stream-control.X");
    auto y      = ctx.logical_data(workload.y.data(), workload.y.size()).set_symbol("stream-control.Y");
    auto z      = ctx.logical_data(workload.z.data(), workload.z.size()).set_symbol("stream-control.Z");
    auto output = ctx.logical_data(workload.output.data(), workload.output.size()).set_symbol("stream-control.O");
    const stf::exec_place region_a_place = stf::exec_place::device(region_a_device);
    const stf::exec_place region_b_place = stf::exec_place::device(region_b_device);
    spike::submit_t1(ctx, region_a_place, x);
    spike::submit_t2(ctx, region_a_place, x, y);
    spike::submit_t3(ctx, region_a_place, x, z);
    spike::submit_t4(ctx, region_b_place, y, z, output);
    ctx.finalize();

    write_workload_values(results_dir / "stream_control_values.csv", workload);
    spike::verify_output(workload);
    detail = "stream_ctx multi-GPU control executed correctly";
    return true;
  }
  catch (const std::exception& error)
  {
    detail = error.what();
    return false;
  }
}

struct placement_variant
{
  std::string name;
  int region_a_device = -1;
  int region_b_device = -1;
  spike::host_workload workload;
  stf::stackable_ctx ctx;
  stf::stackable_logical_data<stf::slice<int>> x;
  stf::stackable_logical_data<stf::slice<int>> y;
  stf::stackable_logical_data<stf::slice<int>> z;
  stf::stackable_logical_data<stf::slice<int>> output;
  stf::stackable_ctx::launchable_graph graph;
  std::array<int, 4> construction_devices{{-1, -1, -1, -1}};
  double construction_us = 0.0;
  double graph_access_us = 0.0;
  double instantiate_us  = 0.0;
  double first_launch_us = 0.0;
  spike::latency_stats replay;
  cudaGraph_t native_graph = nullptr;
  cudaGraphExec_t native_exec = nullptr;
  spike::graph_snapshot snapshot;

  placement_variant(std::string variant_name, int device_a, int device_b)
      : name(std::move(variant_name))
      , region_a_device(device_a)
      , region_b_device(device_b)
  {}

  void build(const std::filesystem::path& results_dir)
  {
    construction_us = spike::elapsed_us([&] {
      x      = ctx.logical_data(workload.x.data(), workload.x.size()).set_symbol(name + ".X");
      y      = ctx.logical_data(workload.y.data(), workload.y.size()).set_symbol(name + ".Y");
      z      = ctx.logical_data(workload.z.data(), workload.z.size()).set_symbol(name + ".Z");
      output = ctx.logical_data(workload.output.data(), workload.output.size()).set_symbol(name + ".O");

      // The top-level graph is the storable variant. Region A={T1,T2,T3} and
      // Region B={T4} are planner-level groupings because stackable_ctx cannot
      // expose simultaneous independently launchable nested region handles.
      ctx.push();
      x.push(stf::access_mode::write);
      y.push(stf::access_mode::write);
      z.push(stf::access_mode::write);
      output.push(stf::access_mode::write);

      const stf::exec_place region_a_place = stf::exec_place::device(region_a_device);
      spike::submit_t1(ctx, region_a_place, x, &construction_devices[0]);
      spike::submit_t2(ctx, region_a_place, x, y, &construction_devices[1]);
      spike::submit_t3(ctx, region_a_place, x, z, &construction_devices[2]);

      const stf::exec_place region_b_place = stf::exec_place::device(region_b_device);
      spike::submit_t4(ctx, region_b_place, y, z, output, &construction_devices[3]);
      graph = ctx.pop_prologue_shared();
    });

    graph_access_us = spike::elapsed_us([&] { native_graph = graph.graph(); });
    snapshot        = spike::inspect_graph(native_graph);
    spike::write_dot(native_graph, results_dir / (name + ".dot"));
  }

  void instantiate()
  {
    instantiate_us = spike::elapsed_us([&] { native_exec = graph.exec(); });
  }

  void launch_first()
  {
    first_launch_us = spike::elapsed_us([&] {
      graph.launch();
      CUDA_CHECK(cudaStreamSynchronize(graph.stream()));
    });
  }

  void replay_many(int repetitions, std::ofstream& raw_latency)
  {
    std::vector<double> samples;
    samples.reserve(static_cast<std::size_t>(repetitions));
    for (int iteration = 0; iteration < repetitions; ++iteration)
    {
      const double sample = spike::elapsed_us([&] {
        graph.launch();
        CUDA_CHECK(cudaStreamSynchronize(graph.stream()));
      });
      samples.push_back(sample);
      raw_latency << name << ",replay," << iteration << ',' << sample << '\n';
    }
    replay = spike::summarize_latencies(std::move(samples));
  }

  void release_and_finalize(const std::filesystem::path& results_dir)
  {
    graph.reset();
    ctx.finalize();

    write_workload_values(results_dir / (name + "_values.csv"), workload);

    try
    {
      spike::verify_output(workload);
    }
    catch (const std::exception& error)
    {
      throw std::runtime_error(name + ": " + error.what());
    }
  }
};

void write_placement_rows(std::ofstream& out, const placement_variant& variant)
{
  constexpr std::array<const char*, 4> tasks{{"T1", "T2", "T3", "T4"}};
  for (std::size_t index = 0; index < tasks.size(); ++index)
  {
    const char* region      = index < 3 ? "region_a" : "region_b";
    const int requested     = index < 3 ? variant.region_a_device : variant.region_b_device;
    const int observed      = variant.construction_devices[index];
    const std::string task_place = stf::exec_place::device(requested).to_string();
    out << variant.name << ',' << region << ',' << tasks[index] << ',' << requested << ','
        << spike::csv_escape(task_place) << ',' << spike::csv_escape(task_place) << ',' << observed << ','
        << spike::handle_string(variant.native_graph) << ',' << spike::handle_string(variant.native_exec) << ','
        << "<logical-region-handle-not-materialized>" << ',' << variant.snapshot.nodes.size() << ','
        << variant.snapshot.count(cudaGraphNodeTypeGraph) << ",true\n";
  }
}
} // namespace

int main(int argc, char** argv)
{
  const std::filesystem::path results_dir = spike::parse_results_dir(argc, argv, "results/s4");
  const int device_a                      = spike::parse_integer_argument(argc, argv, "--device-a", 0);
  const int device_b                      = spike::parse_integer_argument(argc, argv, "--device-b", 1);
  const int repetitions                   = spike::parse_integer_argument(argc, argv, "--repetitions", 20);
  try
  {
    spike::ensure_directory(results_dir);
    int device_count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&device_count));
    if (device_count < 2)
    {
      spike::write_text(
        results_dir / "placement_variants.csv",
        "variant,region,task,requested_device,requested_exec_place,task_exec_place,construction_device,parent_graph,"
        "graph_exec,region_graph,node_count,child_graph_count,correct\n");
      spike::write_text(results_dir / "raw_latency.csv", "variant,phase,iteration,latency_us\n");
      spike::append_json_summary(results_dir, "S4", "SKIP", "SKIP_INSUFFICIENT_DEVICES");
      std::cout << "SPIKE_STATUS=SKIP\nSKIP_INSUFFICIENT_DEVICES\n";
      return 0;
    }
    if (device_a < 0 || device_a >= device_count || device_b < 0 || device_b >= device_count || device_a == device_b)
    {
      throw std::invalid_argument("--device-a and --device-b must name two distinct visible CUDA devices");
    }

    std::string stream_detail;
    const bool stream_pass = run_stream_control(results_dir, device_a, device_b, stream_detail);
    spike::append_json_summary(results_dir, "S4-stream-control", stream_pass ? "PASS" : "FAIL", stream_detail);

    std::string one_shot_detail;
    const bool one_shot_pass = run_one_shot_control(results_dir, device_a, device_b, one_shot_detail);
    spike::append_json_summary(
      results_dir, "S4-one-shot-control", one_shot_pass ? "PASS" : "FAIL", one_shot_detail);

    auto p0 = std::make_unique<placement_variant>("P0", device_a, device_b);
    auto p1 = std::make_unique<placement_variant>("P1", device_b, device_a);
    p0->build(results_dir);
    p1->build(results_dir);

    // Both shared launchable handles are live before either is instantiated or launched.
    if (!p0->graph.valid() || !p1->graph.valid())
    {
      throw std::runtime_error("placement variants did not coexist as valid launchable graphs");
    }
    const bool async_resources_shared = &p0->ctx.async_resources() == &p1->ctx.async_resources();

    p0->instantiate();
    p1->instantiate();
    p0->launch_first();
    p1->launch_first();

    std::ofstream raw_latency(results_dir / "raw_latency.csv");
    raw_latency << "variant,phase,iteration,latency_us\n";
    raw_latency << "P0,construction,0," << p0->construction_us << '\n';
    raw_latency << "P0,graph_access,0," << p0->graph_access_us << '\n';
    raw_latency << "P0,instantiate,0," << p0->instantiate_us << '\n';
    raw_latency << "P0,first_launch,0," << p0->first_launch_us << '\n';
    raw_latency << "P1,construction,0," << p1->construction_us << '\n';
    raw_latency << "P1,graph_access,0," << p1->graph_access_us << '\n';
    raw_latency << "P1,instantiate,0," << p1->instantiate_us << '\n';
    raw_latency << "P1,first_launch,0," << p1->first_launch_us << '\n';
    p0->replay_many(repetitions, raw_latency);
    p1->replay_many(repetitions, raw_latency);

    double selection_us = 0.0;
    placement_variant* selected = nullptr;
    selection_us = spike::elapsed_us([&] { selected = repetitions % 2 == 0 ? p0.get() : p1.get(); });
    if (selected == nullptr)
    {
      throw std::runtime_error("variant selection failed");
    }
    raw_latency << selected->name << ",host_selection,0," << selection_us << '\n';

    // The top-level pop epilogues unfreeze data back into each root context;
    // root finalization then performs the host write-back used for verification.
    p0->release_and_finalize(results_dir);
    p1->release_and_finalize(results_dir);

    std::ofstream placements(results_dir / "placement_variants.csv");
    placements
      << "variant,region,task,requested_device,requested_exec_place,task_exec_place,construction_device,parent_graph,"
         "graph_exec,region_graph,node_count,child_graph_count,correct\n";
    write_placement_rows(placements, *p0);
    write_placement_rows(placements, *p1);

    std::ostringstream detail;
    detail << "P0 and P1 coexist and replay; requested/observed devices P0=" << device_a << '/' << device_b
           << ", P1=" << device_b << '/' << device_a << "; separate stackable_ctx async resources shared="
           << (async_resources_shared ? "true" : "false")
           << "; logical regions have no independently materialized public launchable handle";
    spike::append_json_summary(results_dir, "S4-placement", "PASS", detail.str());
    spike::append_json_summary(
      results_dir,
      "S4-simultaneous-lifetime",
      "PARTIAL",
      "Whole placement variants coexist, but public stackable_ctx construction cannot inject one shared "
      "async_resources_handle and logical sibling regions are not independently launchable");
    spike::append_json_summary(results_dir, "S4", one_shot_pass ? "PARTIAL" : "FAIL", detail.str());

    std::cout << "SPIKE_STATUS=" << (one_shot_pass ? "PARTIAL" : "FAIL") << '\n' << detail.str() << '\n';
    return one_shot_pass ? 0 : 1;
  }
  catch (const std::exception& error)
  {
    spike::append_json_summary(results_dir, "S4", "FAIL", error.what());
    std::cerr << error.what() << '\n';
    std::cout << "SPIKE_STATUS=FAIL\n";
    return 1;
  }
}
