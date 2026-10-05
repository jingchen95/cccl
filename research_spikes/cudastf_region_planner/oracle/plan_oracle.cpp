//===----------------------------------------------------------------------===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "plan_oracle.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <queue>
#include <set>
#include <sstream>
#include <stdexcept>

namespace cudastf_region_spike::phase3a
{
namespace
{
constexpr double comparison_epsilon = 1.0e-12;

void validate_cost(const cost value, const char* const label)
{
  if (!std::isfinite(value.time_us) || !std::isfinite(value.energy_mj) || value.time_us < 0.0
      || value.energy_mj < 0.0)
  {
    throw std::invalid_argument(std::string(label) + " must contain finite, non-negative values");
  }
}

cost add_cost(const cost left, const cost right)
{
  return {left.time_us + right.time_us, left.energy_mj + right.energy_mj};
}

cost scale_cost(const cost value, const double scale)
{
  return {value.time_us * scale, value.energy_mj * scale};
}

std::size_t partition_region_count(const std::vector<region_id>& task_regions)
{
  if (task_regions.empty())
  {
    return 0;
  }
  return *std::max_element(task_regions.begin(), task_regions.end()) + 1;
}

bool topological_order(
  const std::size_t node_count,
  const std::set<std::pair<region_id, region_id>>& edges,
  std::vector<region_id>* const result)
{
  std::vector<std::vector<region_id>> successors(node_count);
  std::vector<std::size_t> indegrees(node_count, 0);
  for (const auto& [from, to] : edges)
  {
    if (from >= node_count || to >= node_count || from == to)
    {
      return false;
    }
    successors[from].push_back(to);
    ++indegrees[to];
  }

  std::set<region_id> ready;
  for (region_id region = 0; region < node_count; ++region)
  {
    if (indegrees[region] == 0)
    {
      ready.insert(region);
    }
  }

  std::vector<region_id> order;
  order.reserve(node_count);
  while (!ready.empty())
  {
    const region_id region = *ready.begin();
    ready.erase(ready.begin());
    order.push_back(region);
    for (const region_id successor : successors[region])
    {
      if (--indegrees[successor] == 0)
      {
        ready.insert(successor);
      }
    }
  }

  if (order.size() != node_count)
  {
    return false;
  }
  if (result != nullptr)
  {
    *result = std::move(order);
  }
  return true;
}

std::set<std::pair<region_id, region_id>> region_edges(
  const logical_dag& dag, const execution_plan& plan)
{
  std::set<std::pair<region_id, region_id>> result;
  for (const dependency_descriptor& dependency : dag.dependencies())
  {
    const region_id from_region = plan.task_regions[dependency.from];
    const region_id to_region   = plan.task_regions[dependency.to];
    if (from_region != to_region)
    {
      result.emplace(from_region, to_region);
    }
  }
  return result;
}

const device_descriptor* find_device(const plan_search_space& search_space, const int gpu)
{
  const auto found = std::find_if(
    search_space.devices.begin(), search_space.devices.end(), [gpu](const device_descriptor& device) {
      return device.gpu == gpu;
    });
  return found == search_space.devices.end() ? nullptr : &*found;
}

void validate_search_space(const plan_search_space& search_space)
{
  if (search_space.devices.empty())
  {
    throw std::invalid_argument("plan search space must contain at least one GPU");
  }

  std::set<int> gpus;
  for (const device_descriptor& device : search_space.devices)
  {
    if (!gpus.insert(device.gpu).second)
    {
      throw std::invalid_argument("plan search space contains a duplicate GPU");
    }
    if (device.frequencies_mhz.empty())
    {
      throw std::invalid_argument("every GPU must expose at least one supported frequency");
    }
    std::set<unsigned int> frequencies;
    for (const unsigned int frequency : device.frequencies_mhz)
    {
      if (frequency == 0 || !frequencies.insert(frequency).second)
      {
        throw std::invalid_argument("GPU frequencies must be non-zero and unique");
      }
    }
    if (device.initial_frequency_mhz.has_value() && *device.initial_frequency_mhz == 0)
    {
      throw std::invalid_argument("an initial GPU frequency must be non-zero");
    }
  }
}

std::string gpu_order_key(const std::map<int, std::vector<region_id>>& orders)
{
  std::ostringstream output;
  for (const auto& [gpu, regions] : orders)
  {
    output << 'g' << gpu << ':';
    for (const region_id region : regions)
    {
      output << region << '.';
    }
    output << ';';
  }
  return output.str();
}

bool evaluation_is_better(
  const plan_evaluation& candidate,
  const double candidate_score,
  const plan_evaluation& current,
  const double current_score)
{
  if (candidate_score + comparison_epsilon < current_score)
  {
    return true;
  }
  if (current_score + comparison_epsilon < candidate_score)
  {
    return false;
  }
  if (candidate.makespan_us + comparison_epsilon < current.makespan_us)
  {
    return true;
  }
  if (current.makespan_us + comparison_epsilon < candidate.makespan_us)
  {
    return false;
  }
  if (candidate.total_energy_mj() + comparison_epsilon < current.total_energy_mj())
  {
    return true;
  }
  if (current.total_energy_mj() + comparison_epsilon < candidate.total_energy_mj())
  {
    return false;
  }
  return gpu_order_key(candidate.gpu_orders) < gpu_order_key(current.gpu_orders);
}

bool optimization_is_better(
  const plan_evaluation& candidate,
  const double candidate_score,
  const plan_evaluation& current,
  const double current_score)
{
  if (candidate_score + comparison_epsilon < current_score)
  {
    return true;
  }
  if (current_score + comparison_epsilon < candidate_score)
  {
    return false;
  }
  if (candidate.makespan_us + comparison_epsilon < current.makespan_us)
  {
    return true;
  }
  if (current.makespan_us + comparison_epsilon < candidate.makespan_us)
  {
    return false;
  }
  if (candidate.total_energy_mj() + comparison_epsilon < current.total_energy_mj())
  {
    return true;
  }
  if (current.total_energy_mj() + comparison_epsilon < candidate.total_energy_mj())
  {
    return false;
  }
  const std::string candidate_plan = canonical_plan_key(candidate.plan);
  const std::string current_plan   = canonical_plan_key(current.plan);
  if (candidate_plan != current_plan)
  {
    return candidate_plan < current_plan;
  }
  return gpu_order_key(candidate.gpu_orders) < gpu_order_key(current.gpu_orders);
}

std::vector<std::vector<region_id>> permutations(std::vector<region_id> regions)
{
  std::sort(regions.begin(), regions.end());
  std::vector<std::vector<region_id>> result;
  do
  {
    result.push_back(regions);
  } while (std::next_permutation(regions.begin(), regions.end()));
  return result;
}

plan_evaluation evaluate_gpu_orders(
  const logical_dag& dag,
  const plan_search_space& search_space,
  const plan_cost_models& models,
  const execution_plan& plan,
  const std::map<int, std::vector<region_id>>& gpu_orders,
  const std::vector<region_id>& topological_regions)
{
  const std::size_t region_count = plan.region_count();
  std::vector<std::vector<task_id>> region_tasks(region_count);
  for (task_id task = 0; task < plan.task_regions.size(); ++task)
  {
    region_tasks[plan.task_regions[task]].push_back(task);
  }

  std::vector<std::vector<const dependency_descriptor*>> incoming_dependencies(region_count);
  for (const dependency_descriptor& dependency : dag.dependencies())
  {
    const region_id from_region = plan.task_regions[dependency.from];
    const region_id to_region   = plan.task_regions[dependency.to];
    if (from_region != to_region)
    {
      incoming_dependencies[to_region].push_back(&dependency);
    }
  }

  std::vector<std::optional<region_id>> previous_on_gpu(region_count);
  for (const auto& [gpu, order] : gpu_orders)
  {
    static_cast<void>(gpu);
    for (std::size_t index = 1; index < order.size(); ++index)
    {
      previous_on_gpu[order[index]] = order[index - 1];
    }
  }

  plan_evaluation evaluation;
  evaluation.plan       = plan;
  evaluation.gpu_orders = gpu_orders;

  const cost materialization = models.materialization.materialization_cost(plan);
  validate_cost(materialization, "materialization cost");
  evaluation.materialization_time_us   = materialization.time_us;
  evaluation.materialization_energy_mj = materialization.energy_mj;
  evaluation.timeline.push_back(
    {timeline_kind::materialization, 0.0, materialization.time_us, -1, std::nullopt, std::nullopt,
     std::nullopt, std::nullopt, std::nullopt, "whole plan"});

  std::vector<double> starts(region_count, 0.0);
  std::vector<double> ends(region_count, 0.0);
  std::vector<std::optional<region_id>> critical_parents(region_count);

  for (const region_id region : topological_regions)
  {
    const int gpu                    = plan.region_gpus[region];
    const unsigned int frequency_mhz = plan.region_frequencies_mhz[region];
    double dependency_ready_us       = 0.0;
    std::optional<region_id> dependency_parent;

    for (const dependency_descriptor* const dependency : incoming_dependencies[region])
    {
      const region_id from_region = plan.task_regions[dependency->from];
      double ready_us             = ends[from_region];
      if (plan.region_gpus[from_region] != gpu)
      {
        const cost transfer = models.transfer.transfer_cost(
          *dependency, plan.region_gpus[from_region], gpu);
        validate_cost(transfer, "inter-GPU transfer cost");
        evaluation.communication_time_us += transfer.time_us;
        evaluation.communication_energy_mj += transfer.energy_mj;
        ++evaluation.cross_gpu_transfers;
        evaluation.timeline.push_back(
          {timeline_kind::transfer,
           materialization.time_us + ends[from_region],
           materialization.time_us + ends[from_region] + transfer.time_us,
           gpu,
           region,
           dependency->from,
           dependency->to,
           std::nullopt,
           std::nullopt,
           dependency->data_symbol});
        ready_us += transfer.time_us;
      }
      if (ready_us > dependency_ready_us + comparison_epsilon)
      {
        dependency_ready_us = ready_us;
        dependency_parent   = from_region;
      }
    }

    const std::optional<region_id> previous = previous_on_gpu[region];
    const double gpu_available_us            = previous.has_value() ? ends[*previous] : 0.0;
    const device_descriptor* const device    = find_device(search_space, gpu);
    if (device == nullptr)
    {
      throw std::logic_error("validated plan refers to an unknown GPU");
    }
    const std::optional<unsigned int> old_frequency = previous.has_value()
                                                      ? std::optional<unsigned int>(
                                                          plan.region_frequencies_mhz[*previous])
                                                      : device->initial_frequency_mhz;
    double gpu_ready_us = gpu_available_us;
    if (!old_frequency.has_value() || *old_frequency != frequency_mhz)
    {
      const cost transition = models.dvfs.transition_cost(gpu, old_frequency, frequency_mhz);
      validate_cost(transition, "DVFS transition cost");
      evaluation.dvfs_transition_time_us += transition.time_us;
      evaluation.dvfs_transition_energy_mj += transition.energy_mj;
      ++evaluation.dvfs_transitions;
      gpu_ready_us += transition.time_us;
      evaluation.timeline.push_back(
        {timeline_kind::dvfs_transition,
         materialization.time_us + gpu_available_us,
         materialization.time_us + gpu_ready_us,
         gpu,
         region,
         std::nullopt,
         std::nullopt,
         old_frequency,
         frequency_mhz,
         "frequency transition"});
    }

    starts[region] = std::max(dependency_ready_us, gpu_ready_us);
    if (gpu_ready_us >= dependency_ready_us - comparison_epsilon && previous.has_value())
    {
      critical_parents[region] = previous;
    }
    else
    {
      critical_parents[region] = dependency_parent;
    }

    const cost execution = models.execution.region_cost(
      region, region_tasks[region], gpu, frequency_mhz);
    validate_cost(execution, "region execution cost");
    evaluation.execution_energy_mj += execution.energy_mj;
    ends[region] = starts[region] + execution.time_us;
    evaluation.timeline.push_back(
      {timeline_kind::region_execution,
       materialization.time_us + starts[region],
       materialization.time_us + ends[region],
       gpu,
       region,
       std::nullopt,
       std::nullopt,
       frequency_mhz,
       frequency_mhz,
       "region " + std::to_string(region)});
  }

  const auto terminal = std::max_element(ends.begin(), ends.end());
  if (terminal != ends.end())
  {
    evaluation.makespan_us = materialization.time_us + *terminal;
    std::optional<region_id> cursor = static_cast<region_id>(std::distance(ends.begin(), terminal));
    while (cursor.has_value())
    {
      evaluation.critical_path_regions.push_back(*cursor);
      cursor = critical_parents[*cursor];
    }
    std::reverse(evaluation.critical_path_regions.begin(), evaluation.critical_path_regions.end());
  }
  else
  {
    evaluation.makespan_us = materialization.time_us;
  }

  std::sort(
    evaluation.timeline.begin(),
    evaluation.timeline.end(),
    [](const timeline_entry& left, const timeline_entry& right) {
      if (std::abs(left.start_us - right.start_us) > comparison_epsilon)
      {
        return left.start_us < right.start_us;
      }
      if (left.gpu != right.gpu)
      {
        return left.gpu < right.gpu;
      }
      return static_cast<int>(left.kind) < static_cast<int>(right.kind);
    });
  return evaluation;
}
}

logical_dag::logical_dag(
  std::vector<task_descriptor> tasks, std::vector<dependency_descriptor> dependencies)
    : tasks_(std::move(tasks))
    , dependencies_(std::move(dependencies))
{
  for (task_id id = 0; id < tasks_.size(); ++id)
  {
    if (tasks_[id].id != id)
    {
      throw std::invalid_argument("logical DAG task IDs must be dense and zero-based");
    }
  }

  std::set<std::pair<task_id, task_id>> edges;
  for (const dependency_descriptor& dependency : dependencies_)
  {
    if (dependency.from >= tasks_.size() || dependency.to >= tasks_.size() || dependency.from == dependency.to)
    {
      throw std::invalid_argument("logical DAG dependency has an invalid endpoint");
    }
    if (!std::isfinite(dependency.data_units) || dependency.data_units < 0.0)
    {
      throw std::invalid_argument("logical DAG dependency data units must be finite and non-negative");
    }
    if (!edges.emplace(dependency.from, dependency.to).second)
    {
      throw std::invalid_argument("logical DAG contains a duplicate dependency edge");
    }
  }
  static_cast<void>(topological_order());
}

const std::vector<task_descriptor>& logical_dag::tasks() const noexcept
{
  return tasks_;
}

const std::vector<dependency_descriptor>& logical_dag::dependencies() const noexcept
{
  return dependencies_;
}

std::vector<task_id> logical_dag::topological_order() const
{
  std::vector<std::vector<task_id>> successors(tasks_.size());
  std::vector<std::size_t> indegrees(tasks_.size(), 0);
  for (const dependency_descriptor& dependency : dependencies_)
  {
    successors[dependency.from].push_back(dependency.to);
    ++indegrees[dependency.to];
  }

  std::set<task_id> ready;
  for (task_id id = 0; id < tasks_.size(); ++id)
  {
    if (indegrees[id] == 0)
    {
      ready.insert(id);
    }
  }

  std::vector<task_id> result;
  result.reserve(tasks_.size());
  while (!ready.empty())
  {
    const task_id id = *ready.begin();
    ready.erase(ready.begin());
    result.push_back(id);
    for (const task_id successor : successors[id])
    {
      if (--indegrees[successor] == 0)
      {
        ready.insert(successor);
      }
    }
  }

  if (result.size() != tasks_.size())
  {
    throw std::invalid_argument("logical DAG contains a cycle");
  }
  return result;
}

std::size_t execution_plan::region_count() const noexcept
{
  return region_gpus.size();
}

table_execution_cost_model::table_execution_cost_model(const cost per_region_overhead)
    : per_region_overhead_(per_region_overhead)
{
  validate_cost(per_region_overhead_, "per-region execution overhead");
}

void table_execution_cost_model::set(
  const task_id task, const int gpu, const unsigned int frequency_mhz, const cost value)
{
  validate_cost(value, "task execution table entry");
  table_.insert_or_assign({task, gpu, frequency_mhz}, value);
}

cost table_execution_cost_model::task_cost(
  const task_id task, const int gpu, const unsigned int frequency_mhz) const
{
  const auto found = table_.find({task, gpu, frequency_mhz});
  if (found == table_.end())
  {
    throw std::out_of_range("task execution cost is missing from the table");
  }
  return found->second;
}

cost table_execution_cost_model::region_cost(
  const region_id region,
  const std::span<const task_id> tasks,
  const int gpu,
  const unsigned int frequency_mhz) const
{
  static_cast<void>(region);
  cost result = per_region_overhead_;
  for (const task_id task : tasks)
  {
    result = add_cost(result, task_cost(task, gpu, frequency_mhz));
  }
  return result;
}

table_transfer_cost_model::table_transfer_cost_model(const cost per_data_unit)
    : per_data_unit_(per_data_unit)
{
  validate_cost(per_data_unit_, "per-data-unit transfer cost");
}

void table_transfer_cost_model::set(
  const task_id from,
  const task_id to,
  const int source_gpu,
  const int destination_gpu,
  const cost value)
{
  validate_cost(value, "transfer table entry");
  table_.insert_or_assign({from, to, source_gpu, destination_gpu}, value);
}

cost table_transfer_cost_model::transfer_cost(
  const dependency_descriptor& dependency, const int source_gpu, const int destination_gpu) const
{
  if (source_gpu == destination_gpu)
  {
    return {};
  }
  const auto found = table_.find({dependency.from, dependency.to, source_gpu, destination_gpu});
  return found == table_.end() ? scale_cost(per_data_unit_, dependency.data_units) : found->second;
}

table_dvfs_cost_model::table_dvfs_cost_model(const cost default_transition)
    : default_transition_(default_transition)
{
  validate_cost(default_transition_, "default DVFS transition cost");
}

void table_dvfs_cost_model::set(
  const int gpu,
  const std::optional<unsigned int> old_frequency_mhz,
  const unsigned int new_frequency_mhz,
  const cost value)
{
  validate_cost(value, "DVFS transition table entry");
  table_.insert_or_assign({gpu, old_frequency_mhz, new_frequency_mhz}, value);
}

cost table_dvfs_cost_model::transition_cost(
  const int gpu,
  const std::optional<unsigned int> old_frequency_mhz,
  const unsigned int new_frequency_mhz) const
{
  if (old_frequency_mhz.has_value() && *old_frequency_mhz == new_frequency_mhz)
  {
    return {};
  }
  const auto found = table_.find({gpu, old_frequency_mhz, new_frequency_mhz});
  return found == table_.end() ? default_transition_ : found->second;
}

linear_materialization_cost_model::linear_materialization_cost_model(
  const cost fixed_cost, const cost per_region_cost)
    : fixed_cost_(fixed_cost)
    , per_region_cost_(per_region_cost)
{
  validate_cost(fixed_cost_, "fixed materialization cost");
  validate_cost(per_region_cost_, "per-region materialization cost");
}

cost linear_materialization_cost_model::materialization_cost(const execution_plan& plan) const
{
  return add_cost(fixed_cost_, scale_cost(per_region_cost_, static_cast<double>(plan.region_count())));
}

double plan_evaluation::total_energy_mj() const noexcept
{
  return execution_energy_mj + communication_energy_mj + dvfs_transition_energy_mj
       + materialization_energy_mj;
}

double plan_evaluation::edp() const noexcept
{
  return total_energy_mj() * makespan_us;
}

std::optional<double> minimum_energy_objective::score(const plan_evaluation& evaluation) const
{
  return evaluation.total_energy_mj();
}

const char* minimum_energy_objective::name() const noexcept
{
  return "minimum_energy";
}

std::optional<double> minimum_edp_objective::score(const plan_evaluation& evaluation) const
{
  return evaluation.edp();
}

const char* minimum_edp_objective::name() const noexcept
{
  return "minimum_edp";
}

minimum_energy_under_latency_objective::minimum_energy_under_latency_objective(const double latency_bound_us)
    : latency_bound_us_(latency_bound_us)
{
  if (!std::isfinite(latency_bound_us_) || latency_bound_us_ < 0.0)
  {
    throw std::invalid_argument("latency bound must be finite and non-negative");
  }
}

std::optional<double> minimum_energy_under_latency_objective::score(
  const plan_evaluation& evaluation) const
{
  if (evaluation.makespan_us > latency_bound_us_ + comparison_epsilon)
  {
    return std::nullopt;
  }
  return evaluation.total_energy_mj();
}

const char* minimum_energy_under_latency_objective::name() const noexcept
{
  return "minimum_energy_under_latency";
}

exhaustive_plan_enumerator::exhaustive_plan_enumerator(
  const logical_dag& dag, plan_search_space search_space)
    : dag_(dag)
    , search_space_(std::move(search_space))
{
  validate_search_space(search_space_);
}

std::vector<execution_plan> exhaustive_plan_enumerator::enumerate()
{
  statistics_ = {};
  std::vector<execution_plan> plans;
  if (dag_.tasks().empty())
  {
    return plans;
  }

  std::vector<region_id> task_regions(dag_.tasks().size(), 0);
  const std::function<void(std::size_t, region_id)> enumerate_partitions =
    [&](const std::size_t task, const region_id maximum_region) {
      if (task != task_regions.size())
      {
        for (region_id region = 0; region <= maximum_region + 1; ++region)
        {
          task_regions[task] = region;
          enumerate_partitions(task + 1, std::max(maximum_region, region));
        }
        return;
      }

      ++statistics_.set_partitions_considered;
      const std::size_t region_count = partition_region_count(task_regions);
      execution_plan partial;
      partial.task_regions = task_regions;
      partial.region_gpus.resize(region_count);
      partial.region_frequencies_mhz.resize(region_count);
      if (!topological_order(region_count, region_edges(dag_, partial), nullptr))
      {
        return;
      }
      ++statistics_.acyclic_region_partitions;

      const std::function<void(region_id)> enumerate_region_states = [&](const region_id region) {
        if (region == region_count)
        {
          plans.push_back(partial);
          ++statistics_.execution_plans;
          return;
        }
        for (const device_descriptor& device : search_space_.devices)
        {
          for (const unsigned int frequency_mhz : device.frequencies_mhz)
          {
            partial.region_gpus[region]            = device.gpu;
            partial.region_frequencies_mhz[region] = frequency_mhz;
            enumerate_region_states(region + 1);
          }
        }
      };
      enumerate_region_states(0);
    };

  task_regions[0] = 0;
  enumerate_partitions(1, 0);
  return plans;
}

const plan_enumeration_statistics& exhaustive_plan_enumerator::statistics() const noexcept
{
  return statistics_;
}

plan_evaluator::plan_evaluator(
  const logical_dag& dag, const plan_search_space& search_space, const plan_cost_models models)
    : dag_(dag)
    , search_space_(search_space)
    , models_(models)
{
  validate_search_space(search_space_);
}

bool plan_evaluator::is_feasible(const execution_plan& plan) const
{
  if (plan.task_regions.size() != dag_.tasks().size() || plan.region_count() == 0
      || plan.region_frequencies_mhz.size() != plan.region_count())
  {
    return false;
  }

  std::vector<bool> used(plan.region_count(), false);
  for (const region_id region : plan.task_regions)
  {
    if (region >= plan.region_count())
    {
      return false;
    }
    used[region] = true;
  }
  if (std::find(used.begin(), used.end(), false) != used.end())
  {
    return false;
  }

  for (region_id region = 0; region < plan.region_count(); ++region)
  {
    const device_descriptor* const device = find_device(search_space_, plan.region_gpus[region]);
    if (device == nullptr
        || std::find(
             device->frequencies_mhz.begin(),
             device->frequencies_mhz.end(),
             plan.region_frequencies_mhz[region]) == device->frequencies_mhz.end())
    {
      return false;
    }
  }
  return topological_order(plan.region_count(), region_edges(dag_, plan), nullptr);
}

std::vector<plan_evaluation> plan_evaluator::evaluate_all_schedules(const execution_plan& plan) const
{
  if (!is_feasible(plan))
  {
    throw std::invalid_argument("cannot evaluate an infeasible execution plan");
  }

  statistics_ = {};
  std::map<int, std::vector<region_id>> assigned_regions;
  for (region_id region = 0; region < plan.region_count(); ++region)
  {
    assigned_regions[plan.region_gpus[region]].push_back(region);
  }

  std::vector<int> used_gpus;
  std::vector<std::vector<std::vector<region_id>>> order_choices;
  for (auto& [gpu, regions] : assigned_regions)
  {
    used_gpus.push_back(gpu);
    order_choices.push_back(permutations(regions));
  }

  std::vector<plan_evaluation> evaluations;
  std::map<int, std::vector<region_id>> selected_orders;
  const std::set<std::pair<region_id, region_id>> dependencies = region_edges(dag_, plan);
  const std::function<void(std::size_t)> enumerate_orders = [&](const std::size_t device_index) {
    if (device_index != used_gpus.size())
    {
      for (const std::vector<region_id>& order : order_choices[device_index])
      {
        selected_orders[used_gpus[device_index]] = order;
        enumerate_orders(device_index + 1);
      }
      return;
    }

    ++statistics_.gpu_order_combinations;
    std::set<std::pair<region_id, region_id>> augmented_edges = dependencies;
    for (const auto& [gpu, order] : selected_orders)
    {
      static_cast<void>(gpu);
      for (std::size_t index = 1; index < order.size(); ++index)
      {
        augmented_edges.emplace(order[index - 1], order[index]);
      }
    }

    std::vector<region_id> topological_regions;
    if (!topological_order(plan.region_count(), augmented_edges, &topological_regions))
    {
      return;
    }
    ++statistics_.feasible_schedules;
    evaluations.push_back(
      evaluate_gpu_orders(dag_, search_space_, models_, plan, selected_orders, topological_regions));
  };
  enumerate_orders(0);

  if (evaluations.empty())
  {
    throw std::logic_error("a feasible plan produced no feasible GPU order");
  }
  return evaluations;
}

plan_evaluation plan_evaluator::evaluate_fixed_gpu_orders(
  const execution_plan& plan,
  const std::map<int, std::vector<region_id>>& gpu_orders) const
{
  if (!is_feasible(plan))
  {
    throw std::invalid_argument("cannot evaluate an infeasible execution plan");
  }

  statistics_ = {};
  ++statistics_.gpu_order_combinations;
  std::vector<bool> observed(plan.region_count(), false);
  std::set<std::pair<region_id, region_id>> augmented_edges = region_edges(dag_, plan);
  for (const auto& [gpu, order] : gpu_orders)
  {
    if (find_device(search_space_, gpu) == nullptr)
    {
      throw std::invalid_argument("fixed GPU order refers to an unknown GPU");
    }
    for (std::size_t index = 0; index < order.size(); ++index)
    {
      const region_id region = order[index];
      if (region >= plan.region_count() || plan.region_gpus[region] != gpu || observed[region])
      {
        throw std::invalid_argument("fixed GPU orders must contain each region once on its assigned GPU");
      }
      observed[region] = true;
      if (index != 0)
      {
        augmented_edges.emplace(order[index - 1], region);
      }
    }
  }
  if (std::find(observed.begin(), observed.end(), false) != observed.end())
  {
    throw std::invalid_argument("fixed GPU orders do not contain every region");
  }

  std::vector<region_id> topological_regions;
  if (!topological_order(plan.region_count(), augmented_edges, &topological_regions))
  {
    throw std::invalid_argument("fixed GPU orders conflict with the region DAG");
  }
  ++statistics_.feasible_schedules;
  return evaluate_gpu_orders(dag_, search_space_, models_, plan, gpu_orders, topological_regions);
}

plan_evaluation plan_evaluator::evaluate(const execution_plan& plan, const plan_objective& objective) const
{
  std::vector<plan_evaluation> evaluations = evaluate_all_schedules(plan);
  std::optional<plan_evaluation> best;
  double best_score = std::numeric_limits<double>::infinity();
  for (plan_evaluation& evaluation : evaluations)
  {
    const std::optional<double> score = objective.score(evaluation);
    if (!score.has_value())
    {
      continue;
    }
    if (!best.has_value() || evaluation_is_better(evaluation, *score, *best, best_score))
    {
      best       = std::move(evaluation);
      best_score = *score;
    }
  }
  if (!best.has_value())
  {
    throw std::runtime_error(std::string("no schedule satisfies objective ") + objective.name());
  }
  return std::move(*best);
}

const schedule_enumeration_statistics& plan_evaluator::last_statistics() const noexcept
{
  return statistics_;
}

exhaustive_optimizer::exhaustive_optimizer(const plan_evaluator& evaluator)
    : evaluator_(evaluator)
{}

optimization_result exhaustive_optimizer::optimize(
  const std::vector<execution_plan>& plans, const plan_objective& objective) const
{
  std::optional<optimization_result> best;
  for (std::size_t index = 0; index < plans.size(); ++index)
  {
    plan_evaluation evaluation;
    try
    {
      evaluation = evaluator_.evaluate(plans[index], objective);
    }
    catch (const std::runtime_error&)
    {
      continue;
    }
    const std::optional<double> score = objective.score(evaluation);
    if (!score.has_value())
    {
      continue;
    }
    if (!best.has_value()
        || optimization_is_better(evaluation, *score, best->evaluation, best->objective_score))
    {
      best = optimization_result{index, *score, std::move(evaluation)};
    }
  }
  if (!best.has_value())
  {
    throw std::runtime_error(std::string("no execution plan satisfies objective ") + objective.name());
  }
  return std::move(*best);
}

std::string canonical_plan_key(const execution_plan& plan)
{
  std::ostringstream output;
  output << "tasks=";
  for (const region_id region : plan.task_regions)
  {
    output << region << '.';
  }
  output << ";regions=";
  for (region_id region = 0; region < plan.region_count(); ++region)
  {
    output << region << '@' << plan.region_gpus[region] << ':' << plan.region_frequencies_mhz[region] << '.';
  }
  return output.str();
}

const char* to_string(const timeline_kind kind) noexcept
{
  switch (kind)
  {
    case timeline_kind::materialization:
      return "materialization";
    case timeline_kind::dvfs_transition:
      return "dvfs_transition";
    case timeline_kind::transfer:
      return "transfer";
    case timeline_kind::region_execution:
      return "region_execution";
  }
  return "unknown";
}
}
