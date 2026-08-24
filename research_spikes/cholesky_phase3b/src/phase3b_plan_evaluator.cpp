//===----------------------------------------------------------------------===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "plan_oracle.hpp"

#include <algorithm>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace oracle = cudastf_region_spike::phase3a;

namespace
{
struct options
{
  std::filesystem::path profiles;
  std::filesystem::path transfers;
  std::filesystem::path dvfs;
  std::filesystem::path dvfs_batch_energy;
  std::filesystem::path plans_dir;
  std::filesystem::path output;
  std::filesystem::path timeline_output;
  double materialization_fixed_us = 42600.0;
  double materialization_per_region_us = 500.0;
};

std::vector<std::string> split_csv(const std::string& line)
{
  std::vector<std::string> result;
  std::istringstream input(line);
  std::string field;
  while (std::getline(input, field, ','))
  {
    result.push_back(field);
  }
  return result;
}

options parse_options(const int argc, char** argv)
{
  options result;
  for (int index = 1; index < argc; ++index)
  {
    const std::string argument = argv[index];
    const auto value = [&]() -> std::string {
      if (index + 1 >= argc)
      {
        throw std::invalid_argument("missing value for " + argument);
      }
      return argv[++index];
    };
    if (argument == "--profiles")
    {
      result.profiles = value();
    }
    else if (argument == "--transfers")
    {
      result.transfers = value();
    }
    else if (argument == "--dvfs")
    {
      result.dvfs = value();
    }
    else if (argument == "--dvfs-batch-energy")
    {
      result.dvfs_batch_energy = value();
    }
    else if (argument == "--plans-dir")
    {
      result.plans_dir = value();
    }
    else if (argument == "--output")
    {
      result.output = value();
    }
    else if (argument == "--timeline-output")
    {
      result.timeline_output = value();
    }
    else if (argument == "--materialization-fixed-us")
    {
      result.materialization_fixed_us = std::stod(value());
    }
    else if (argument == "--materialization-per-region-us")
    {
      result.materialization_per_region_us = std::stod(value());
    }
    else
    {
      throw std::invalid_argument("unknown argument: " + argument);
    }
  }
  if (result.profiles.empty() || result.transfers.empty() || result.dvfs.empty()
      || result.plans_dir.empty() || result.output.empty() || result.timeline_output.empty())
  {
    throw std::invalid_argument(
      "--profiles, --transfers, --dvfs, --plans-dir, --output, and --timeline-output are required");
  }
  return result;
}

struct task_metadata
{
  oracle::task_id id = 0;
  std::string symbol;
  std::string type;
  int panel = 0;
  std::pair<int, int> output;
  std::vector<std::pair<int, int>> reads;
};

std::vector<task_metadata> make_tasks()
{
  std::vector<task_metadata> result;
  const auto add = [&](std::string symbol,
                       std::string type,
                       const int panel,
                       const std::pair<int, int> output,
                       std::vector<std::pair<int, int>> reads) {
    result.push_back(task_metadata{result.size(), std::move(symbol), std::move(type), panel, output, std::move(reads)});
  };
  for (int panel = 0; panel < 4; ++panel)
  {
    add("POTRF_" + std::to_string(panel), "POTRF", panel, {panel, panel}, {});
    for (int row = panel + 1; row < 4; ++row)
    {
      add(
        "TRSM_" + std::to_string(row) + "_" + std::to_string(panel),
        "TRSM",
        panel,
        {row, panel},
        {{panel, panel}});
      for (int column = panel + 1; column < row; ++column)
      {
        add(
          "GEMM_" + std::to_string(row) + "_" + std::to_string(column) + "_" + std::to_string(panel),
          "GEMM",
          panel,
          {row, column},
          {{row, panel}, {column, panel}});
      }
      add(
        "SYRK_" + std::to_string(row) + "_" + std::to_string(panel),
        "SYRK",
        panel,
        {row, row},
        {{row, panel}});
    }
  }
  if (result.size() != 20)
  {
    throw std::logic_error("unexpected Cholesky task count");
  }
  return result;
}

std::string tile_symbol(const std::pair<int, int> tile)
{
  return "A_" + std::to_string(tile.first) + "_" + std::to_string(tile.second);
}

std::vector<oracle::dependency_descriptor> make_dependencies(const std::vector<task_metadata>& tasks)
{
  std::map<std::pair<int, int>, oracle::task_id> last_writers;
  std::map<std::pair<int, int>, std::set<oracle::task_id>> readers;
  std::map<std::pair<oracle::task_id, oracle::task_id>, std::string> edges;
  for (const task_metadata& task : tasks)
  {
    for (const auto& tile : task.reads)
    {
      if (const auto writer = last_writers.find(tile); writer != last_writers.end())
      {
        edges.emplace(std::pair{writer->second, task.id}, tile_symbol(tile));
      }
      readers[tile].insert(task.id);
    }
    const auto tile = task.output;
    if (const auto writer = last_writers.find(tile); writer != last_writers.end())
    {
      edges.emplace(std::pair{writer->second, task.id}, tile_symbol(tile));
    }
    for (const oracle::task_id reader : readers[tile])
    {
      edges.emplace(std::pair{reader, task.id}, tile_symbol(tile));
    }
    readers[tile].clear();
    last_writers[tile] = task.id;
  }
  std::vector<oracle::dependency_descriptor> result;
  for (const auto& [edge, data_symbol] : edges)
  {
    result.push_back({edge.first, edge.second, data_symbol, 1.0});
  }
  return result;
}

struct measured_task_costs
{
  std::map<std::pair<std::string, unsigned int>, oracle::cost> values;
  std::set<unsigned int> frequencies;
};

measured_task_costs read_task_costs(const std::filesystem::path& path)
{
  std::ifstream input(path);
  std::string line;
  if (!std::getline(input, line))
  {
    throw std::runtime_error("empty task profile table");
  }
  const std::vector<std::string> header = split_csv(line);
  const auto column = [&](const std::string& name) {
    const auto found = std::find(header.begin(), header.end(), name);
    if (found == header.end())
    {
      throw std::runtime_error("task profile table lacks column " + name);
    }
    return static_cast<std::size_t>(std::distance(header.begin(), found));
  };
  const std::size_t type_column = column("task_type");
  const std::size_t frequency_column = column("frequency_mhz");
  const std::size_t latency_column = column("latency_median_ms");
  const std::size_t energy_column = column("energy_median_mj");
  measured_task_costs result;
  while (std::getline(input, line))
  {
    const auto fields = split_csv(line);
    const unsigned int frequency = static_cast<unsigned int>(std::stoul(fields[frequency_column]));
    result.frequencies.insert(frequency);
    result.values.emplace(
      std::pair{fields[type_column], frequency},
      oracle::cost{std::stod(fields[latency_column]) * 1000.0, std::stod(fields[energy_column])});
  }
  return result;
}

oracle::cost read_transfer_cost(const std::filesystem::path& path)
{
  std::ifstream input(path);
  std::string line;
  std::getline(input, line);
  double time_us = 0.0;
  double energy_mj = 0.0;
  std::size_t rows = 0;
  while (std::getline(input, line))
  {
    const auto fields = split_csv(line);
    time_us += std::stod(fields[6]) * 1000.0;
    energy_mj += std::stod(fields[12]);
    ++rows;
  }
  if (rows == 0)
  {
    throw std::runtime_error("empty transfer summary");
  }
  return {time_us / rows, energy_mj / rows};
}

struct measured_dvfs_costs
{
  oracle::table_dvfs_cost_model model;
  std::string energy_status;
};

measured_dvfs_costs read_dvfs_costs(
  const std::filesystem::path& path, const std::filesystem::path& batch_energy_path)
{
  std::map<std::pair<unsigned int, unsigned int>, double> batched_energy;
  if (!batch_energy_path.empty())
  {
    std::ifstream batch_input(batch_energy_path);
    std::string batch_line;
    if (!std::getline(batch_input, batch_line))
    {
      throw std::runtime_error("empty DVFS batch-energy table");
    }
    const auto batch_header = split_csv(batch_line);
    const auto batch_column = [&](const std::string& name) {
      const auto found = std::find(batch_header.begin(), batch_header.end(), name);
      if (found == batch_header.end())
      {
        throw std::runtime_error("DVFS batch-energy table lacks column " + name);
      }
      return static_cast<std::size_t>(std::distance(batch_header.begin(), found));
    };
    const std::size_t left_column = batch_column("frequency_a_mhz");
    const std::size_t right_column = batch_column("frequency_b_mhz");
    const std::size_t energy_column = batch_column("mean_energy_per_transition_mj");
    while (std::getline(batch_input, batch_line))
    {
      const auto fields = split_csv(batch_line);
      const unsigned int left = static_cast<unsigned int>(std::stoul(fields[left_column]));
      const unsigned int right = static_cast<unsigned int>(std::stoul(fields[right_column]));
      batched_energy.emplace(std::minmax(left, right), std::stod(fields[energy_column]));
    }
  }
  std::ifstream input(path);
  std::string line;
  std::getline(input, line);
  std::vector<std::tuple<unsigned int, unsigned int, oracle::cost>> values;
  double default_time_us = 0.0;
  double default_energy_mj = 0.0;
  while (std::getline(input, line))
  {
    const auto fields = split_csv(line);
    const unsigned int old_frequency = static_cast<unsigned int>(std::stoul(fields[3]));
    const unsigned int new_frequency = static_cast<unsigned int>(std::stoul(fields[4]));
    const auto frequency_pair = std::minmax(old_frequency, new_frequency);
    const auto measured_batch = batched_energy.find(frequency_pair);
    const double energy_mj =
      measured_batch == batched_energy.end() ? std::stod(fields[12]) : measured_batch->second;
    const oracle::cost value{std::stod(fields[7]), energy_mj};
    values.emplace_back(old_frequency, new_frequency, value);
    default_time_us += value.time_us;
    default_energy_mj += value.energy_mj;
  }
  if (values.empty())
  {
    throw std::runtime_error("empty DVFS transition summary");
  }
  const oracle::cost default_cost{
    default_time_us / values.size(), default_energy_mj / values.size()};
  oracle::table_dvfs_cost_model result(default_cost);
  for (const auto& [old_frequency, new_frequency, value] : values)
  {
    for (const int gpu : {0, 1})
    {
      result.set(gpu, old_frequency, new_frequency, value);
    }
  }
  return {
    std::move(result),
    batched_energy.empty() ? "COUNTER_UNRESOLVED_MEDIAN_ZERO" : "MEASURED_BATCH_UNDIRECTED_PAIR_AVERAGE"};
}

struct candidate_description
{
  std::string name;
  std::string plan_class;
  std::string objective;
};

std::vector<candidate_description> read_candidates(const std::filesystem::path& directory)
{
  std::ifstream input(directory / "candidate_summary.csv");
  std::string line;
  std::getline(input, line);
  std::vector<candidate_description> result;
  while (std::getline(input, line))
  {
    const auto fields = split_csv(line);
    result.push_back({fields[0], fields[1], fields[2]});
  }
  return result;
}

oracle::execution_plan read_plan(
  const std::filesystem::path& path, const std::vector<task_metadata>& tasks)
{
  std::ifstream input(path);
  std::string line;
  std::getline(input, line);
  oracle::execution_plan result;
  result.task_regions.resize(tasks.size());
  std::map<oracle::region_id, std::pair<int, unsigned int>> regions;
  std::size_t row_count = 0;
  while (std::getline(input, line))
  {
    const auto fields = split_csv(line);
    const oracle::task_id task = std::stoul(fields[0]);
    if (task >= tasks.size() || fields[1] != tasks[task].symbol)
    {
      throw std::runtime_error("candidate plan does not match the Cholesky task order");
    }
    const oracle::region_id region = std::stoul(fields[2]);
    const int gpu = std::stoi(fields[3]);
    const unsigned int frequency = static_cast<unsigned int>(std::stoul(fields[4]));
    result.task_regions[task] = region;
    if (const auto [found, inserted] = regions.emplace(region, std::pair{gpu, frequency});
        !inserted && found->second != std::pair{gpu, frequency})
    {
      throw std::runtime_error("candidate region has inconsistent GPU or frequency rows");
    }
    ++row_count;
  }
  if (row_count != tasks.size())
  {
    throw std::runtime_error("candidate plan does not contain 20 tasks");
  }
  for (oracle::region_id region = 0; region < regions.size(); ++region)
  {
    result.region_gpus.push_back(regions.at(region).first);
    result.region_frequencies_mhz.push_back(regions.at(region).second);
  }
  return result;
}

std::map<int, std::vector<oracle::region_id>> fixed_gpu_orders(
  const oracle::logical_dag& dag, const oracle::execution_plan& plan)
{
  std::set<std::pair<oracle::region_id, oracle::region_id>> edges;
  for (const auto& dependency : dag.dependencies())
  {
    const oracle::region_id from = plan.task_regions[dependency.from];
    const oracle::region_id to = plan.task_regions[dependency.to];
    if (from != to)
    {
      edges.emplace(from, to);
    }
  }
  std::vector<std::size_t> indegrees(plan.region_count(), 0);
  std::vector<std::vector<oracle::region_id>> successors(plan.region_count());
  for (const auto& [from, to] : edges)
  {
    successors[from].push_back(to);
    ++indegrees[to];
  }
  std::set<oracle::region_id> ready;
  for (oracle::region_id region = 0; region < plan.region_count(); ++region)
  {
    if (indegrees[region] == 0)
    {
      ready.insert(region);
    }
  }
  std::map<int, std::vector<oracle::region_id>> result;
  while (!ready.empty())
  {
    const oracle::region_id region = *ready.begin();
    ready.erase(ready.begin());
    result[plan.region_gpus[region]].push_back(region);
    for (const oracle::region_id successor : successors[region])
    {
      if (--indegrees[successor] == 0)
      {
        ready.insert(successor);
      }
    }
  }
  std::size_t count = 0;
  for (const auto& [gpu, order] : result)
  {
    static_cast<void>(gpu);
    count += order.size();
  }
  if (count != plan.region_count())
  {
    throw std::runtime_error("candidate quotient graph is cyclic");
  }
  return result;
}

struct candidate_evaluation
{
  candidate_description description;
  oracle::plan_evaluation evaluation;
  double replay_makespan_us = 0.0;
  std::size_t energy_rank = 0;
  std::size_t edp_rank = 0;
};
}

int main(int argc, char** argv)
{
  try
  {
    const options parsed = parse_options(argc, argv);
    const std::vector<task_metadata> tasks = make_tasks();
    std::vector<oracle::task_descriptor> task_descriptors;
    for (const task_metadata& task : tasks)
    {
      task_descriptors.push_back({task.id, task.symbol});
    }
    const oracle::logical_dag dag(std::move(task_descriptors), make_dependencies(tasks));
    const measured_task_costs measured = read_task_costs(parsed.profiles);
    const std::vector<unsigned int> frequencies(measured.frequencies.begin(), measured.frequencies.end());
    const oracle::plan_search_space search_space{
      {{0, frequencies, 210}, {1, frequencies, 210}}};

    oracle::table_execution_cost_model execution_model;
    for (const task_metadata& task : tasks)
    {
      for (const unsigned int frequency : frequencies)
      {
        const oracle::cost value = measured.values.at({task.type, frequency});
        execution_model.set(task.id, 0, frequency, value);
        execution_model.set(task.id, 1, frequency, value);
      }
    }
    const oracle::table_transfer_cost_model transfer_model(read_transfer_cost(parsed.transfers));
    measured_dvfs_costs dvfs = read_dvfs_costs(parsed.dvfs, parsed.dvfs_batch_energy);
    const oracle::linear_materialization_cost_model materialization_model(
      {parsed.materialization_fixed_us, 0.0}, {parsed.materialization_per_region_us, 0.0});
    const oracle::plan_cost_models models{
      execution_model, transfer_model, dvfs.model, materialization_model};
    const oracle::plan_evaluator evaluator(dag, search_space, models);

    std::vector<candidate_evaluation> evaluations;
    for (const candidate_description& candidate : read_candidates(parsed.plans_dir))
    {
      const oracle::execution_plan plan = read_plan(parsed.plans_dir / (candidate.name + ".csv"), tasks);
      const auto orders = fixed_gpu_orders(dag, plan);
      oracle::plan_evaluation evaluation = evaluator.evaluate_fixed_gpu_orders(plan, orders);
      const double replay_makespan_us = evaluation.makespan_us - evaluation.materialization_time_us;
      evaluations.push_back({candidate, std::move(evaluation), replay_makespan_us, 0, 0});
    }

    std::vector<std::size_t> energy_order(evaluations.size());
    std::vector<std::size_t> edp_order(evaluations.size());
    for (std::size_t index = 0; index < evaluations.size(); ++index)
    {
      energy_order[index] = index;
      edp_order[index] = index;
    }
    std::sort(energy_order.begin(), energy_order.end(), [&](const std::size_t left, const std::size_t right) {
      return evaluations[left].evaluation.total_energy_mj() < evaluations[right].evaluation.total_energy_mj();
    });
    std::sort(edp_order.begin(), edp_order.end(), [&](const std::size_t left, const std::size_t right) {
      const auto score = [&](const std::size_t index) {
        return evaluations[index].evaluation.total_energy_mj() * evaluations[index].replay_makespan_us;
      };
      return score(left) < score(right);
    });
    for (std::size_t rank = 0; rank < evaluations.size(); ++rank)
    {
      evaluations[energy_order[rank]].energy_rank = rank + 1;
      evaluations[edp_order[rank]].edp_rank = rank + 1;
    }

    std::filesystem::create_directories(parsed.output.parent_path());
    std::ofstream output(parsed.output);
    output << std::setprecision(17);
    output << "plan,class,objective,regions,predicted_replay_makespan_ms,predicted_first_use_makespan_ms,"
              "predicted_total_energy_mj,predicted_execution_energy_mj,predicted_communication_time_ms,"
              "predicted_communication_energy_mj,predicted_dvfs_time_ms,predicted_dvfs_energy_mj,"
              "predicted_materialization_ms,cross_gpu_transfers,dvfs_transitions,energy_rank,edp_rank,"
              "execution_model,transfer_model,dvfs_energy_status,materialization_model\n";
    std::ofstream timeline(parsed.timeline_output);
    timeline << "plan,kind,start_us,end_us,gpu,region,label\n";
    for (const candidate_evaluation& candidate : evaluations)
    {
      const auto& evaluation = candidate.evaluation;
      output << candidate.description.name << ',' << candidate.description.plan_class << ','
             << candidate.description.objective << ',' << evaluation.plan.region_count() << ','
             << candidate.replay_makespan_us / 1000.0 << ',' << evaluation.makespan_us / 1000.0 << ','
             << evaluation.total_energy_mj() << ',' << evaluation.execution_energy_mj << ','
             << evaluation.communication_time_us / 1000.0 << ',' << evaluation.communication_energy_mj << ','
             << evaluation.dvfs_transition_time_us / 1000.0 << ',' << evaluation.dvfs_transition_energy_mj << ','
             << evaluation.materialization_time_us / 1000.0 << ',' << evaluation.cross_gpu_transfers << ','
             << evaluation.dvfs_transitions << ',' << candidate.energy_rank << ',' << candidate.edp_rank
             << ",MEASURED_TASK_MEDIANS,MEASURED_8MIB_PEER_COPY_MEDIANS," << dvfs.energy_status << ','
             << "APPROXIMATED_FROM_REUSED_MEASUREMENTS\n";
      for (const auto& entry : evaluation.timeline)
      {
        timeline << candidate.description.name << ',' << oracle::to_string(entry.kind) << ',' << entry.start_us
                 << ',' << entry.end_us << ',' << entry.gpu << ',';
        if (entry.region.has_value())
        {
          timeline << *entry.region;
        }
        timeline << ',' << entry.label << '\n';
      }
    }
    std::cout << "PHASE3B_PLAN_EVALUATOR_PASS candidates=" << evaluations.size() << '\n';
    return 0;
  }
  catch (const std::exception& error)
  {
    std::cerr << "PHASE3B_PLAN_EVALUATOR_FAIL: " << error.what() << '\n';
    return 1;
  }
}
