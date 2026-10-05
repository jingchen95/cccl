//===----------------------------------------------------------------------===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef CUDASTF_REGION_PLANNER_ORACLE_PLAN_ORACLE_HPP
#define CUDASTF_REGION_PLANNER_ORACLE_PLAN_ORACLE_HPP

#include <cstddef>
#include <functional>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace cudastf_region_spike::phase3a
{
using task_id   = std::size_t;
using region_id = std::size_t;

struct cost
{
  double time_us   = 0.0;
  double energy_mj = 0.0;
};

struct task_descriptor
{
  task_id id = 0;
  std::string symbol;
};

struct dependency_descriptor
{
  task_id from = 0;
  task_id to   = 0;
  std::string data_symbol;
  double data_units = 1.0;
};

class logical_dag
{
public:
  logical_dag(std::vector<task_descriptor> tasks, std::vector<dependency_descriptor> dependencies);

  [[nodiscard]] const std::vector<task_descriptor>& tasks() const noexcept;
  [[nodiscard]] const std::vector<dependency_descriptor>& dependencies() const noexcept;
  [[nodiscard]] std::vector<task_id> topological_order() const;

private:
  std::vector<task_descriptor> tasks_;
  std::vector<dependency_descriptor> dependencies_;
};

struct device_descriptor
{
  int gpu = 0;
  std::vector<unsigned int> frequencies_mhz;
  std::optional<unsigned int> initial_frequency_mhz;
};

struct plan_search_space
{
  std::vector<device_descriptor> devices;
};

struct execution_plan
{
  std::vector<region_id> task_regions;
  std::vector<int> region_gpus;
  std::vector<unsigned int> region_frequencies_mhz;

  [[nodiscard]] std::size_t region_count() const noexcept;
};

class execution_cost_model
{
public:
  virtual ~execution_cost_model() = default;

  [[nodiscard]] virtual cost task_cost(task_id task, int gpu, unsigned int frequency_mhz) const = 0;
  [[nodiscard]] virtual cost region_cost(
    region_id region,
    std::span<const task_id> tasks,
    int gpu,
    unsigned int frequency_mhz) const = 0;
};

class transfer_cost_model
{
public:
  virtual ~transfer_cost_model() = default;

  [[nodiscard]] virtual cost transfer_cost(
    const dependency_descriptor& dependency, int source_gpu, int destination_gpu) const = 0;
};

class dvfs_cost_model
{
public:
  virtual ~dvfs_cost_model() = default;

  [[nodiscard]] virtual cost transition_cost(
    int gpu, std::optional<unsigned int> old_frequency_mhz, unsigned int new_frequency_mhz) const = 0;
};

class materialization_cost_model
{
public:
  virtual ~materialization_cost_model() = default;

  [[nodiscard]] virtual cost materialization_cost(const execution_plan& plan) const = 0;
};

struct plan_cost_models
{
  const execution_cost_model& execution;
  const transfer_cost_model& transfer;
  const dvfs_cost_model& dvfs;
  const materialization_cost_model& materialization;
};

class table_execution_cost_model final : public execution_cost_model
{
public:
  explicit table_execution_cost_model(cost per_region_overhead = {});

  void set(task_id task, int gpu, unsigned int frequency_mhz, cost value);
  [[nodiscard]] cost task_cost(task_id task, int gpu, unsigned int frequency_mhz) const override;
  [[nodiscard]] cost region_cost(
    region_id region,
    std::span<const task_id> tasks,
    int gpu,
    unsigned int frequency_mhz) const override;

private:
  std::map<std::tuple<task_id, int, unsigned int>, cost> table_;
  cost per_region_overhead_;
};

class table_transfer_cost_model final : public transfer_cost_model
{
public:
  explicit table_transfer_cost_model(cost per_data_unit);

  void set(task_id from, task_id to, int source_gpu, int destination_gpu, cost value);
  [[nodiscard]] cost transfer_cost(
    const dependency_descriptor& dependency, int source_gpu, int destination_gpu) const override;

private:
  std::map<std::tuple<task_id, task_id, int, int>, cost> table_;
  cost per_data_unit_;
};

class table_dvfs_cost_model final : public dvfs_cost_model
{
public:
  explicit table_dvfs_cost_model(cost default_transition);

  void set(
    int gpu,
    std::optional<unsigned int> old_frequency_mhz,
    unsigned int new_frequency_mhz,
    cost value);
  [[nodiscard]] cost transition_cost(
    int gpu, std::optional<unsigned int> old_frequency_mhz, unsigned int new_frequency_mhz) const override;

private:
  std::map<std::tuple<int, std::optional<unsigned int>, unsigned int>, cost> table_;
  cost default_transition_;
};

class linear_materialization_cost_model final : public materialization_cost_model
{
public:
  linear_materialization_cost_model(cost fixed_cost, cost per_region_cost);

  [[nodiscard]] cost materialization_cost(const execution_plan& plan) const override;

private:
  cost fixed_cost_;
  cost per_region_cost_;
};

enum class timeline_kind
{
  materialization,
  dvfs_transition,
  transfer,
  region_execution
};

struct timeline_entry
{
  timeline_kind kind = timeline_kind::region_execution;
  double start_us    = 0.0;
  double end_us      = 0.0;
  int gpu            = -1;
  std::optional<region_id> region;
  std::optional<task_id> from_task;
  std::optional<task_id> to_task;
  std::optional<unsigned int> old_frequency_mhz;
  std::optional<unsigned int> new_frequency_mhz;
  std::string label;
};

struct plan_evaluation
{
  execution_plan plan;
  double makespan_us                 = 0.0;
  double execution_energy_mj         = 0.0;
  double communication_time_us       = 0.0;
  double communication_energy_mj     = 0.0;
  double dvfs_transition_time_us     = 0.0;
  double dvfs_transition_energy_mj   = 0.0;
  double materialization_time_us     = 0.0;
  double materialization_energy_mj   = 0.0;
  std::size_t cross_gpu_transfers    = 0;
  std::size_t dvfs_transitions       = 0;
  std::vector<region_id> critical_path_regions;
  std::map<int, std::vector<region_id>> gpu_orders;
  std::vector<timeline_entry> timeline;

  [[nodiscard]] double total_energy_mj() const noexcept;
  [[nodiscard]] double edp() const noexcept;
};

class plan_objective
{
public:
  virtual ~plan_objective() = default;

  [[nodiscard]] virtual std::optional<double> score(const plan_evaluation& evaluation) const = 0;
  [[nodiscard]] virtual const char* name() const noexcept = 0;
};

class minimum_energy_objective final : public plan_objective
{
public:
  [[nodiscard]] std::optional<double> score(const plan_evaluation& evaluation) const override;
  [[nodiscard]] const char* name() const noexcept override;
};

class minimum_edp_objective final : public plan_objective
{
public:
  [[nodiscard]] std::optional<double> score(const plan_evaluation& evaluation) const override;
  [[nodiscard]] const char* name() const noexcept override;
};

class minimum_energy_under_latency_objective final : public plan_objective
{
public:
  explicit minimum_energy_under_latency_objective(double latency_bound_us);

  [[nodiscard]] std::optional<double> score(const plan_evaluation& evaluation) const override;
  [[nodiscard]] const char* name() const noexcept override;

private:
  double latency_bound_us_;
};

struct plan_enumeration_statistics
{
  std::size_t set_partitions_considered = 0;
  std::size_t acyclic_region_partitions = 0;
  std::size_t execution_plans           = 0;
};

struct schedule_enumeration_statistics
{
  std::size_t gpu_order_combinations = 0;
  std::size_t feasible_schedules      = 0;
};

class exhaustive_plan_enumerator
{
public:
  exhaustive_plan_enumerator(const logical_dag& dag, plan_search_space search_space);

  [[nodiscard]] std::vector<execution_plan> enumerate();
  [[nodiscard]] const plan_enumeration_statistics& statistics() const noexcept;

private:
  const logical_dag& dag_;
  plan_search_space search_space_;
  plan_enumeration_statistics statistics_;
};

class plan_evaluator
{
public:
  plan_evaluator(const logical_dag& dag, const plan_search_space& search_space, plan_cost_models models);

  [[nodiscard]] bool is_feasible(const execution_plan& plan) const;
  [[nodiscard]] std::vector<plan_evaluation> evaluate_all_schedules(const execution_plan& plan) const;
  [[nodiscard]] plan_evaluation evaluate_fixed_gpu_orders(
    const execution_plan& plan,
    const std::map<int, std::vector<region_id>>& gpu_orders) const;
  [[nodiscard]] plan_evaluation evaluate(const execution_plan& plan, const plan_objective& objective) const;
  [[nodiscard]] const schedule_enumeration_statistics& last_statistics() const noexcept;

private:
  const logical_dag& dag_;
  const plan_search_space& search_space_;
  plan_cost_models models_;
  mutable schedule_enumeration_statistics statistics_;
};

struct optimization_result
{
  std::size_t plan_index = 0;
  double objective_score = 0.0;
  plan_evaluation evaluation;
};

class exhaustive_optimizer
{
public:
  explicit exhaustive_optimizer(const plan_evaluator& evaluator);

  [[nodiscard]] optimization_result optimize(
    const std::vector<execution_plan>& plans, const plan_objective& objective) const;

private:
  const plan_evaluator& evaluator_;
};

[[nodiscard]] std::string canonical_plan_key(const execution_plan& plan);
[[nodiscard]] const char* to_string(timeline_kind kind) noexcept;
}

#endif // CUDASTF_REGION_PLANNER_ORACLE_PLAN_ORACLE_HPP
