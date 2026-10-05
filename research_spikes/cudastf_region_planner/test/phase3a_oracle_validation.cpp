//===----------------------------------------------------------------------===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "../oracle/plan_oracle.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace phase3a = cudastf_region_spike::phase3a;

namespace
{
inline constexpr unsigned int low_frequency_mhz  = 800;
inline constexpr unsigned int high_frequency_mhz = 1800;
inline constexpr double epsilon                  = 1.0e-9;

class minimum_makespan_objective final : public phase3a::plan_objective
{
public:
  std::optional<double> score(const phase3a::plan_evaluation& evaluation) const override
  {
    return evaluation.makespan_us;
  }

  const char* name() const noexcept override
  {
    return "minimum_makespan";
  }
};

void require(const bool condition, const std::string& message)
{
  if (!condition)
  {
    throw std::runtime_error(message);
  }
}

phase3a::logical_dag make_diamond()
{
  return phase3a::logical_dag(
    {{0, "T1"}, {1, "T2"}, {2, "T3"}, {3, "T4"}},
    {{0, 1, "X_to_T2", 1.0},
     {0, 2, "X_to_T3", 1.0},
     {1, 3, "Y_to_T4", 1.0},
     {2, 3, "Z_to_T4", 1.0}});
}

phase3a::plan_search_space make_search_space()
{
  return {{{0, {low_frequency_mhz, high_frequency_mhz}, low_frequency_mhz},
           {1, {low_frequency_mhz, high_frequency_mhz}, low_frequency_mhz}}};
}

phase3a::table_execution_cost_model make_execution_model()
{
  phase3a::table_execution_cost_model model({0.15, 0.05});
  const std::vector<phase3a::cost> gpu0_low = {
    {10.0, 10.0}, {12.0, 12.0}, {8.0, 2.0}, {11.0, 11.0}};
  const std::vector<phase3a::cost> gpu0_high = {
    {4.0, 4.0}, {5.0, 5.0}, {7.0, 12.0}, {5.0, 5.0}};
  for (phase3a::task_id task = 0; task < gpu0_low.size(); ++task)
  {
    model.set(task, 0, low_frequency_mhz, gpu0_low[task]);
    model.set(task, 0, high_frequency_mhz, gpu0_high[task]);
    model.set(
      task,
      1,
      low_frequency_mhz,
      {gpu0_low[task].time_us * (task == 2 ? 0.85 : 1.08),
       gpu0_low[task].energy_mj * (task == 2 ? 0.95 : 1.05)});
    model.set(
      task,
      1,
      high_frequency_mhz,
      {gpu0_high[task].time_us * (task == 2 ? 0.85 : 1.08),
       gpu0_high[task].energy_mj * (task == 2 ? 0.95 : 1.05)});
  }
  return model;
}

std::string join_regions(const std::vector<phase3a::region_id>& regions, const char separator)
{
  std::ostringstream output;
  for (std::size_t index = 0; index < regions.size(); ++index)
  {
    if (index != 0)
    {
      output << separator;
    }
    output << regions[index];
  }
  return output.str();
}

std::string join_ints(const std::vector<int>& values, const char separator)
{
  std::ostringstream output;
  for (std::size_t index = 0; index < values.size(); ++index)
  {
    if (index != 0)
    {
      output << separator;
    }
    output << values[index];
  }
  return output.str();
}

std::string join_frequencies(const std::vector<unsigned int>& values, const char separator)
{
  std::ostringstream output;
  for (std::size_t index = 0; index < values.size(); ++index)
  {
    if (index != 0)
    {
      output << separator;
    }
    output << values[index];
  }
  return output.str();
}

std::string json_escape(const std::string& input)
{
  std::ostringstream output;
  for (const char character : input)
  {
    switch (character)
    {
      case '\\':
        output << "\\\\";
        break;
      case '"':
        output << "\\\"";
        break;
      case '\n':
        output << "\\n";
        break;
      default:
        output << character;
        break;
    }
  }
  return output.str();
}

void write_plan_json(
  const std::filesystem::path& path,
  const std::string& objective_name,
  const phase3a::optimization_result& result,
  const phase3a::logical_dag& dag)
{
  const phase3a::plan_evaluation& evaluation = result.evaluation;
  std::ofstream output(path);
  output << std::fixed << std::setprecision(6);
  output << "{\n";
  output << "  \"objective\": \"" << json_escape(objective_name) << "\",\n";
  output << "  \"objective_score\": " << result.objective_score << ",\n";
  output << "  \"plan_index\": " << result.plan_index << ",\n";
  output << "  \"canonical_plan\": \""
         << json_escape(phase3a::canonical_plan_key(evaluation.plan)) << "\",\n";
  output << "  \"task_to_region\": [\n";
  for (phase3a::task_id task = 0; task < evaluation.plan.task_regions.size(); ++task)
  {
    output << "    {\"task\": \"" << json_escape(dag.tasks()[task].symbol) << "\", \"task_id\": " << task
           << ", \"region\": " << evaluation.plan.task_regions[task] << "}"
           << (task + 1 == evaluation.plan.task_regions.size() ? "\n" : ",\n");
  }
  output << "  ],\n";
  output << "  \"regions\": [\n";
  for (phase3a::region_id region = 0; region < evaluation.plan.region_count(); ++region)
  {
    output << "    {\"region\": " << region << ", \"gpu\": " << evaluation.plan.region_gpus[region]
           << ", \"frequency_mhz\": " << evaluation.plan.region_frequencies_mhz[region] << "}"
           << (region + 1 == evaluation.plan.region_count() ? "\n" : ",\n");
  }
  output << "  ],\n";
  output << "  \"metrics\": {\n";
  output << "    \"makespan_us\": " << evaluation.makespan_us << ",\n";
  output << "    \"total_energy_mj\": " << evaluation.total_energy_mj() << ",\n";
  output << "    \"execution_energy_mj\": " << evaluation.execution_energy_mj << ",\n";
  output << "    \"communication_time_us\": " << evaluation.communication_time_us << ",\n";
  output << "    \"communication_energy_mj\": " << evaluation.communication_energy_mj << ",\n";
  output << "    \"dvfs_transition_time_us\": " << evaluation.dvfs_transition_time_us << ",\n";
  output << "    \"dvfs_transition_energy_mj\": " << evaluation.dvfs_transition_energy_mj << ",\n";
  output << "    \"materialization_time_us\": " << evaluation.materialization_time_us << ",\n";
  output << "    \"materialization_energy_mj\": " << evaluation.materialization_energy_mj << ",\n";
  output << "    \"number_of_regions\": " << evaluation.plan.region_count() << ",\n";
  output << "    \"number_of_cross_gpu_transfers\": " << evaluation.cross_gpu_transfers << ",\n";
  output << "    \"number_of_dvfs_transitions\": " << evaluation.dvfs_transitions << ",\n";
  output << "    \"edp_mj_us\": " << evaluation.edp() << "\n";
  output << "  },\n";
  output << "  \"critical_path_regions\": [" << join_regions(evaluation.critical_path_regions, ',') << "],\n";
  output << "  \"gpu_orders\": {\n";
  std::size_t gpu_index = 0;
  for (const auto& [gpu, regions] : evaluation.gpu_orders)
  {
    output << "    \"" << gpu << "\": [" << join_regions(regions, ',') << "]"
           << (++gpu_index == evaluation.gpu_orders.size() ? "\n" : ",\n");
  }
  output << "  },\n";
  output << "  \"timeline\": [\n";
  for (std::size_t index = 0; index < evaluation.timeline.size(); ++index)
  {
    const phase3a::timeline_entry& entry = evaluation.timeline[index];
    output << "    {\"kind\": \"" << phase3a::to_string(entry.kind) << "\", \"start_us\": "
           << entry.start_us << ", \"end_us\": " << entry.end_us << ", \"gpu\": " << entry.gpu;
    if (entry.region.has_value())
    {
      output << ", \"region\": " << *entry.region;
    }
    if (entry.from_task.has_value())
    {
      output << ", \"from_task\": " << *entry.from_task;
    }
    if (entry.to_task.has_value())
    {
      output << ", \"to_task\": " << *entry.to_task;
    }
    if (entry.old_frequency_mhz.has_value())
    {
      output << ", \"old_frequency_mhz\": " << *entry.old_frequency_mhz;
    }
    if (entry.new_frequency_mhz.has_value())
    {
      output << ", \"new_frequency_mhz\": " << *entry.new_frequency_mhz;
    }
    output << ", \"label\": \"" << json_escape(entry.label) << "\"}"
           << (index + 1 == evaluation.timeline.size() ? "\n" : ",\n");
  }
  output << "  ]\n";
  output << "}\n";
}

std::optional<std::pair<double, double>> region_interval(
  const phase3a::plan_evaluation& evaluation, const phase3a::region_id region)
{
  for (const phase3a::timeline_entry& entry : evaluation.timeline)
  {
    if (entry.kind == phase3a::timeline_kind::region_execution && entry.region == region)
    {
      return std::pair<double, double>{entry.start_us, entry.end_us};
    }
  }
  return std::nullopt;
}

bool intervals_overlap(
  const std::pair<double, double> left, const std::pair<double, double> right)
{
  return std::max(left.first, right.first) + epsilon < std::min(left.second, right.second);
}
}

int main(int argc, char** argv)
{
  try
  {
    std::filesystem::path results_dir = "results/phase3a_local";
    for (int index = 1; index < argc; ++index)
    {
      const std::string argument = argv[index];
      if (argument == "--results-dir" && index + 1 < argc)
      {
        results_dir = argv[++index];
      }
      else
      {
        throw std::invalid_argument("usage: phase3a_oracle_validation [--results-dir PATH]");
      }
    }
    std::filesystem::create_directories(results_dir);

    const phase3a::logical_dag dag                 = make_diamond();
    const phase3a::plan_search_space search_space = make_search_space();
    const phase3a::table_execution_cost_model execution_model = make_execution_model();
    const phase3a::table_transfer_cost_model transfer_model({2.5, 2.0});
    const phase3a::table_dvfs_cost_model dvfs_model({4.5, 0.6});
    const phase3a::linear_materialization_cost_model materialization_model({0.5, 0.1}, {0.8, 0.4});
    const phase3a::plan_cost_models models{
      execution_model, transfer_model, dvfs_model, materialization_model};

    phase3a::exhaustive_plan_enumerator enumerator(dag, search_space);
    const std::vector<phase3a::execution_plan> plans = enumerator.enumerate();
    const phase3a::plan_enumeration_statistics enumeration = enumerator.statistics();
    require(enumeration.set_partitions_considered == 15, "diamond must enumerate all 15 set partitions");
    require(enumeration.acyclic_region_partitions < enumeration.set_partitions_considered,
            "diamond must reject at least one cyclic quotient partition");
    require(!plans.empty() && plans.size() == enumeration.execution_plans,
            "plan enumeration count must match materialized plan vector");

    phase3a::plan_evaluator evaluator(dag, search_space, models);
    const phase3a::execution_plan cyclic_quotient{{0, 1, 1, 0}, {0, 0}, {low_frequency_mhz, low_frequency_mhz}};
    require(!evaluator.is_feasible(cyclic_quotient), "cyclic quotient partition must be infeasible");
    const phase3a::execution_plan empty_region{
      {0, 0, 2, 2}, {0, 0, 0}, {low_frequency_mhz, low_frequency_mhz, low_frequency_mhz}};
    require(!evaluator.is_feasible(empty_region), "a declared empty region must be infeasible");
    const phase3a::execution_plan unsupported_frequency{{0, 0, 0, 0}, {0}, {1234}};
    require(!evaluator.is_feasible(unsupported_frequency), "an unsupported region frequency must be infeasible");

    const minimum_makespan_objective makespan_objective;
    std::ofstream all_plans(results_dir / "all_plans.csv");
    all_plans << std::fixed << std::setprecision(6);
    all_plans
      << "plan_id,task_regions,region_gpus,region_frequencies_mhz,number_of_regions,makespan_us,"
         "total_energy_mj,execution_energy_mj,communication_time_us,communication_energy_mj,"
         "dvfs_transition_time_us,dvfs_transition_energy_mj,materialization_time_us,"
         "materialization_energy_mj,number_of_cross_gpu_transfers,number_of_dvfs_transitions,"
         "critical_path_regions,gpu_orders\n";
    std::size_t schedule_order_combinations = 0;
    std::size_t feasible_schedules          = 0;
    for (std::size_t plan_index = 0; plan_index < plans.size(); ++plan_index)
    {
      const phase3a::plan_evaluation evaluation = evaluator.evaluate(plans[plan_index], makespan_objective);
      schedule_order_combinations += evaluator.last_statistics().gpu_order_combinations;
      feasible_schedules += evaluator.last_statistics().feasible_schedules;
      std::ostringstream orders;
      bool first_gpu = true;
      for (const auto& [gpu, regions] : evaluation.gpu_orders)
      {
        if (!first_gpu)
        {
          orders << ';';
        }
        first_gpu = false;
        orders << 'G' << gpu << ':' << join_regions(regions, '-');
      }
      all_plans << plan_index << ",\"" << join_regions(evaluation.plan.task_regions, '-') << "\",\""
                << join_ints(evaluation.plan.region_gpus, '-') << "\",\""
                << join_frequencies(evaluation.plan.region_frequencies_mhz, '-') << "\","
                << evaluation.plan.region_count() << ',' << evaluation.makespan_us << ','
                << evaluation.total_energy_mj() << ',' << evaluation.execution_energy_mj << ','
                << evaluation.communication_time_us << ',' << evaluation.communication_energy_mj << ','
                << evaluation.dvfs_transition_time_us << ',' << evaluation.dvfs_transition_energy_mj << ','
                << evaluation.materialization_time_us << ',' << evaluation.materialization_energy_mj << ','
                << evaluation.cross_gpu_transfers << ',' << evaluation.dvfs_transitions << ",\""
                << join_regions(evaluation.critical_path_regions, '-') << "\",\"" << orders.str() << "\"\n";
    }

    const phase3a::exhaustive_optimizer optimizer(evaluator);
    const phase3a::minimum_energy_objective energy_objective;
    const phase3a::minimum_edp_objective edp_objective;
    const phase3a::optimization_result best_energy = optimizer.optimize(plans, energy_objective);
    const phase3a::optimization_result best_edp    = optimizer.optimize(plans, edp_objective);
    const double latency_bound_us = best_edp.evaluation.makespan_us * 1.05;
    const phase3a::minimum_energy_under_latency_objective bounded_objective(latency_bound_us);
    const phase3a::optimization_result best_bounded = optimizer.optimize(plans, bounded_objective);

    require(best_energy.evaluation.plan.region_count() > 1
              && best_energy.evaluation.plan.region_count() < dag.tasks().size(),
            "synthetic minimum-energy winner must use a non-trivial intermediate coarsening");
    require(best_bounded.evaluation.makespan_us <= latency_bound_us + epsilon,
            "latency-constrained energy winner must satisfy its bound");

    const phase3a::execution_plan parallel_plan{
      {0, 1, 2, 3},
      {0, 0, 1, 0},
      {high_frequency_mhz, high_frequency_mhz, low_frequency_mhz, high_frequency_mhz}};
    const phase3a::plan_evaluation parallel_evaluation = evaluator.evaluate(parallel_plan, makespan_objective);
    const auto branch_one = region_interval(parallel_evaluation, 1);
    const auto branch_two = region_interval(parallel_evaluation, 2);
    require(branch_one.has_value() && branch_two.has_value() && intervals_overlap(*branch_one, *branch_two),
            "different-GPU diamond branches must overlap in the predicted timeline");
    require(parallel_evaluation.cross_gpu_transfers == 2,
            "parallel reference plan must charge both cross-GPU dependencies");
    require(parallel_evaluation.dvfs_transitions == 1,
            "same-frequency GPU0 regions must avoid unnecessary transitions");
    const std::map<int, std::vector<phase3a::region_id>> fixed_orders{{0, {0, 1, 3}}, {1, {2}}};
    const phase3a::plan_evaluation fixed_evaluation =
      evaluator.evaluate_fixed_gpu_orders(parallel_plan, fixed_orders);
    require(fixed_evaluation.gpu_orders == fixed_orders,
            "fixed-order evaluation must preserve the caller-provided GPU orders");
    require(evaluator.last_statistics().gpu_order_combinations == 1
              && evaluator.last_statistics().feasible_schedules == 1,
            "fixed-order evaluation must examine exactly one feasible schedule");
    const phase3a::optimization_result parallel_result{
      plans.size(), parallel_evaluation.makespan_us, parallel_evaluation};
    write_plan_json(
      results_dir / "parallel_reference_plan.json", makespan_objective.name(), parallel_result, dag);

    const phase3a::execution_plan same_gpu_frequency_plan{
      {0, 1, 2, 3},
      {0, 0, 0, 0},
      {high_frequency_mhz, high_frequency_mhz, low_frequency_mhz, high_frequency_mhz}};
    const phase3a::plan_evaluation same_gpu_evaluation = evaluator.evaluate(
      same_gpu_frequency_plan, makespan_objective);
    for (phase3a::region_id left = 0; left < same_gpu_frequency_plan.region_count(); ++left)
    {
      for (phase3a::region_id right = left + 1; right < same_gpu_frequency_plan.region_count(); ++right)
      {
        require(!intervals_overlap(*region_interval(same_gpu_evaluation, left),
                                   *region_interval(same_gpu_evaluation, right)),
                "same-GPU regions must never overlap");
      }
    }
    require(same_gpu_evaluation.dvfs_transitions >= 2,
            "conflicting same-GPU frequencies must incur modeled transitions");

    write_plan_json(results_dir / "best_energy_plan.json", energy_objective.name(), best_energy, dag);
    write_plan_json(results_dir / "best_edp_plan.json", edp_objective.name(), best_edp, dag);
    write_plan_json(
      results_dir / "best_latency_bounded_energy_plan.json", bounded_objective.name(), best_bounded, dag);

    std::ofstream summary(results_dir / "summary.txt");
    summary << std::fixed << std::setprecision(6);
    summary << "logical_tasks=" << dag.tasks().size() << '\n';
    summary << "logical_edges=" << dag.dependencies().size() << '\n';
    summary << "gpus=2\n";
    summary << "frequencies_per_gpu=2\n";
    summary << "set_partitions_considered=" << enumeration.set_partitions_considered << '\n';
    summary << "acyclic_region_partitions=" << enumeration.acyclic_region_partitions << '\n';
    summary << "execution_plans=" << enumeration.execution_plans << '\n';
    summary << "gpu_order_combinations=" << schedule_order_combinations << '\n';
    summary << "feasible_schedules=" << feasible_schedules << '\n';
    summary << "best_energy_plan_index=" << best_energy.plan_index << '\n';
    summary << "best_energy_regions=" << best_energy.evaluation.plan.region_count() << '\n';
    summary << "best_energy_mj=" << best_energy.evaluation.total_energy_mj() << '\n';
    summary << "best_energy_makespan_us=" << best_energy.evaluation.makespan_us << '\n';
    summary << "best_edp_plan_index=" << best_edp.plan_index << '\n';
    summary << "best_edp_regions=" << best_edp.evaluation.plan.region_count() << '\n';
    summary << "best_edp_mj_us=" << best_edp.evaluation.edp() << '\n';
    summary << "best_edp_makespan_us=" << best_edp.evaluation.makespan_us << '\n';
    summary << "latency_bound_us=" << latency_bound_us << '\n';
    summary << "bounded_energy_plan_index=" << best_bounded.plan_index << '\n';
    summary << "bounded_energy_makespan_us=" << best_bounded.evaluation.makespan_us << '\n';
    summary << "parallel_branch_overlap=true\n";
    summary << "parallel_reference_cross_gpu_transfers=" << parallel_evaluation.cross_gpu_transfers << '\n';
    summary << "same_gpu_frequency_conflicts_serialized=true\n";
    summary << "status=PASS\n";
    std::ofstream(results_dir / "status.txt") << "PASS\n";

    std::cout << "Phase 3A exhaustive oracle PASS\n";
    std::cout << "plans=" << enumeration.execution_plans
              << " best_energy_regions=" << best_energy.evaluation.plan.region_count()
              << " best_edp_regions=" << best_edp.evaluation.plan.region_count() << '\n';
    return 0;
  }
  catch (const std::exception& error)
  {
    std::cerr << "Phase 3A exhaustive oracle FAIL: " << error.what() << '\n';
    return 1;
  }
}
