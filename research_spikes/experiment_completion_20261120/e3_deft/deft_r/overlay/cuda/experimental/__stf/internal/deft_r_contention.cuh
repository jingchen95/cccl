// DEFT-R (2026-11-28): OUR adaptation of DEFT (Chen and Pericas, ICS 2026), Sec. 3.2.1-3.2.2 and Eq. (8).
// Pure C++ (no CUDA), so it can be unit-tested on a CPU.
//
// Paper: "we monitor runtime contention by tracking the instantaneous number of ready tasks relative to the number of
// available GPUs"; when the number of ready tasks exceeds the number of GPUs,
//   dT(t_i, d*, f) <= min{ Slack(t_i), kappa * T_baseline(i, d*) },  kappa = 2%.
// The DEFT working tree (scheduler.cuh facb4f5e) instead triggers on the static number of DAG entry nodes.
//
// CUDASTF calls the scheduler when a task is submitted, before execution, so the only observable "instant" is the
// scheduler's own model time line. DEFT-R evaluates the ready count at the decision point of task i: its earliest start
// time on the selected device d* (model ms). Counted as ready at time t:
//   - schedulable tasks (placed by this scheduler, i.e. with an energy profile), including task i itself,
//   - that have not started by t (tasks already scheduled with model start <= t are running or done), and
//   - whose schedulable predecessors have all finished by t (model finish <= t). Explicitly placed, unprofiled
//     predecessors (Cholesky INIT) count as available at time 0. Tasks not yet submitted count only when all of
//     their schedulable predecessors are already scheduled and finish by t.
#pragma once

#include <algorithm>
#include <map>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace deft_r
{
struct contention_state
{
  std::unordered_map<int, std::vector<int>> predecessors; // DOT node id -> predecessor ids
  std::unordered_set<int> schedulable; // DOT node ids placed by the scheduler (profiled symbols)
  std::unordered_map<int, double> start_ms, finish_ms; // model time of tasks already scheduled
};

inline int ready_count(const contention_state& s, int self, double t_ms)
{
  int count = 0;
  for (const int v : s.schedulable)
  {
    if (v != self)
    {
      const auto st = s.start_ms.find(v);
      if (st != s.start_ms.end() && st->second <= t_ms)
      {
        continue;
      }
    }
    bool ready = true;
    const auto p = s.predecessors.find(v);
    if (p != s.predecessors.end())
    {
      for (const int u : p->second)
      {
        if (!s.schedulable.count(u))
        {
          continue;
        }
        const auto f = s.finish_ms.find(u);
        if (f == s.finish_ms.end() || f->second > t_ms)
        {
          ready = false;
          break;
        }
      }
    }
    count += ready ? 1 : 0;
  }
  return count;
}

inline bool cap_active(int ready, int num_devices)
{
  return ready > num_devices;
}

inline double effective_slack(double slack_ms, double baseline_ms, bool cap, double kappa)
{
  return cap ? std::min(slack_ms, kappa * baseline_ms) : slack_ms;
}

enum class rejection
{
  none,
  slack, // dT > Slack(t_i)
  cap // Slack(t_i) >= dT > kappa * T_baseline (rejected only because of the contention cap)
};

inline rejection classify(double delta_t_ms, double slack_ms, double effective_slack_ms)
{
  if (delta_t_ms <= effective_slack_ms)
  {
    return rejection::none;
  }
  return delta_t_ms <= slack_ms ? rejection::cap : rejection::slack;
}
} // namespace deft_r
