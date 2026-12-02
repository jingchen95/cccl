#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""DEFT-R (2026-11-28): our adaptation of DEFT (ICS'26) Eq. (8), applied to the DEFT working-tree scheduler.cuh
(sha256 facb4f5e..., the tree that built the 281793 binary). Minimal changes, every anchor must match exactly once:
  1  include the pure-C++ contention header (overlay/.../deft_r_contention.cuh)
  2  members: kappa = 0.02, contention state, decision log, rank-fallback counter, helpers
  3  remove the static entry-node trigger that was evaluated per device in the device loop
  4  after device selection: ready count at the task's earliest start on d* (model time) -> cap -> effective slack
     with T_baseline of d* (Eq. 8)
  5  per candidate frequency: classify (feasible / rejected by slack / rejected only by the cap)
  6  on commit: record model start/finish of the task, push the decision record
  7  constructor: build the contention state after the DAG ranks
  8  count uses of the rank fallback (global_avg, unchanged value 0)
  9  destructor: summary to stderr, decision CSV if CUDASTF_DEFT_R_DECISION_LOG is set
Objective (pow(E, w_E) * pow(T, w_T)), short-task / transition rules, Phase-3 selection order, HEFT, heft_oracle_global
and heft_oracle_pertask are untouched.
  usage: make_deft_r_patch.py BASE_scheduler.cuh OUT_scheduler.cuh"""
import sys
from pathlib import Path

BASE_SHA = "facb4f5e8ba93212c399b84e3ea875caa3f1b5ba51aa45f958c8492a508e6660"

R = []
R.append(("#include <algorithm> // std::max_element\n",
          "#include <algorithm> // std::max_element\n"
          "#include <cuda/experimental/__stf/internal/deft_r_contention.cuh> // DEFT-R (2026-11-28, our adaptation)\n"))
R.append(("  double avg_dag_parallelism = 1.0;  // Average DAG parallelism = total_work / critical_path\n",
          "  double avg_dag_parallelism = 1.0;  // Average DAG parallelism = total_work / critical_path\n"
          "  // DEFT-R (2026-11-28, our adaptation of DEFT Eq. (8)): ready-task-count trigger, decision log\n"
          "  double deft_r_kappa = 0.02;\n"
          "  deft_r::contention_state deft_r_state;\n"
          "  struct deft_r_decision\n"
          "  {\n"
          "    unsigned int id = 0;\n"
          "    ::std::string symbol;\n"
          "    int device = -1;\n"
          "    double decision_ms = 0.0; // earliest start of the task on the selected device (model time)\n"
          "    int ready = 0;\n"
          "    bool cap = false;\n"
          "    double slack_ms = 0.0, baseline_ms = 0.0, effective_slack_ms = 0.0;\n"
          "    int candidates = 0, feasible = 0, rejected_slack = 0, rejected_cap = 0;\n"
          "    int previous_mhz = -1, chosen_mhz = -1;\n"
          "    bool chosen_feasible = false;\n"
          "    double start_ms = 0.0, finish_ms = 0.0;\n"
          "  };\n"
          "  ::std::vector<deft_r_decision> deft_r_log;\n"
          "  mutable ::std::map<::std::string, int> deft_r_rank_fallback_hits; // task type -> rank fallback uses\n"
          "\n"
          "  bool deft_r_has_profile(const ::std::string& symbol) const\n"
          "  {\n"
          "    const auto& stats = task_energy_statistics::instance();\n"
          "    if (!stats.is_ready()) return false;\n"
          "    if (!stats.get_profiles_by_symbol(symbol, 0).empty()) return true;\n"
          "    ::std::string task_type = symbol;\n"
          "    const size_t underscore = symbol.find('_');\n"
          "    if (underscore != ::std::string::npos)\n"
          "    {\n"
          "      const ::std::string suffix = symbol.substr(underscore + 1);\n"
          "      if (!suffix.empty() && ::std::isdigit(static_cast<unsigned char>(suffix[0]))) task_type = symbol.substr(0, underscore);\n"
          "    }\n"
          "    return !stats.get_profiles_by_symbol(task_type, 0).empty();\n"
          "  }\n"
          "\n"
          "  void deft_r_build_state()\n"
          "  {\n"
          "    for (const auto& [node, symbol] : task_id_to_symbol)\n"
          "    {\n"
          "      if (deft_r_has_profile(symbol)) deft_r_state.schedulable.insert(node);\n"
          "    }\n"
          "    for (const auto& [node, preds] : predecessor_map) deft_r_state.predecessors[node] = preds;\n"
          "    fprintf(stderr, \"DEFT-R: Eq. (8) trigger = model-time ready-task count > %d GPUs, kappa = %.3f; %zu schedulable of %zu DAG nodes\\n\",\n"
          "            num_devices, deft_r_kappa, deft_r_state.schedulable.size(), task_id_to_symbol.size());\n"
          "  }\n"
          "\n"
          "  void deft_r_write_log() const\n"
          "  {\n"
          "    int cap_on = 0;\n"
          "    ::std::map<int, int> chosen;\n"
          "    for (const auto& r : deft_r_log) { cap_on += r.cap ? 1 : 0; ++chosen[r.chosen_mhz]; }\n"
          "    fprintf(stderr, \"DEFT-R: %zu decisions, cap active in %d; chosen MHz:\", deft_r_log.size(), cap_on);\n"
          "    for (const auto& [f, n] : chosen) fprintf(stderr, \" %d x%d\", f, n);\n"
          "    fprintf(stderr, \"\\nDEFT-R: rank fallback uses:\");\n"
          "    for (const auto& [s, n] : deft_r_rank_fallback_hits) fprintf(stderr, \" %s x%d\", s.c_str(), n);\n"
          "    fprintf(stderr, \"\\n\");\n"
          "    const char* path = getenv(\"CUDASTF_DEFT_R_DECISION_LOG\");\n"
          "    if (!path) return;\n"
          "    ::std::ofstream out(path);\n"
          "    out << \"id,symbol,device,decision_ms,ready,cap,slack_ms,baseline_ms,effective_slack_ms,candidates,feasible,\"\n"
          "           \"rejected_slack,rejected_cap,previous_mhz,chosen_mhz,chosen_feasible,start_ms,finish_ms\\n\";\n"
          "    for (const auto& r : deft_r_log)\n"
          "    {\n"
          "      out << r.id << ',' << r.symbol << ',' << r.device << ',' << r.decision_ms << ',' << r.ready << ',' << r.cap << ','\n"
          "          << r.slack_ms << ',' << r.baseline_ms << ',' << r.effective_slack_ms << ',' << r.candidates << ',' << r.feasible << ','\n"
          "          << r.rejected_slack << ',' << r.rejected_cap << ',' << r.previous_mhz << ',' << r.chosen_mhz << ','\n"
          "          << r.chosen_feasible << ',' << r.start_ms << ',' << r.finish_ms << '\\n';\n"
          "    }\n"
          "    ::std::ofstream fallback(::std::string(path) + \".rank_fallback.csv\");\n"
          "    fallback << \"task_type,uses\\n\";\n"
          "    for (const auto& [s, n] : deft_r_rank_fallback_hits) fallback << s << ',' << n << '\\n';\n"
          "  }\n"))
R.append(("      // TODO: avg_dag_parallelism calculation?\n"
          "      bool throughput_bound = (avg_dag_parallelism > num_devices);\n"
          "      double throughput_cap = 0.0;\n"
          "      if (throughput_bound) {\n"
          "          throughput_cap = exec_time_baseline * 0.02; // Allow at most 2% slowdown if throughput-bound\n"
          "          effective_slack = ::std::min(task_slack, throughput_cap);\n"
          "      }\n"
          "      STF_DEBUG(\"DEBUG_SCHEDULE_TASK:   - effective_slack = %.3f ms (throughput_bound=%s)\\n\",\n"
          "                effective_slack, throughput_bound ? \"true\" : \"false\");\n",
          "      // DEFT-R: the working tree's static entry-node trigger (evaluated here, per device) is removed; the Eq. (8)\n"
          "      // cap is applied after device selection with T_baseline of the selected device d*\n"))
R.append(("    double transfer_energy = device_info[selected_device].transfer_energy;\n",
          "    double transfer_energy = device_info[selected_device].transfer_energy;\n"
          "\n"
          "    // DEFT-R: Eq. (8) at the decision point = earliest start of this task on d* (model time)\n"
          "    deft_r_decision deft_r_rec{};\n"
          "    deft_r_rec.id = static_cast<unsigned int>(t.get_mapping_id());\n"
          "    deft_r_rec.symbol = t.get_symbol();\n"
          "    deft_r_rec.device = selected_device;\n"
          "    deft_r_rec.decision_ms = device_info[selected_device].earliest_start_time;\n"
          "    deft_r_rec.ready = deft_r::ready_count(deft_r_state, static_cast<int>(deft_r_rec.id), deft_r_rec.decision_ms);\n"
          "    deft_r_rec.cap = deft_r::cap_active(deft_r_rec.ready, num_devices);\n"
          "    deft_r_rec.slack_ms = task_slack;\n"
          "    deft_r_rec.baseline_ms = exec_time_baseline;\n"
          "    effective_slack = deft_r::effective_slack(task_slack, exec_time_baseline, deft_r_rec.cap, deft_r_kappa);\n"
          "    deft_r_rec.effective_slack_ms = effective_slack;\n"
          "    deft_r_rec.previous_mhz = last_gpu_freq_mhz[selected_device];\n"))
R.append(("        bool slack_feasible = (delta_t_ms <= effective_slack);\n",
          "        bool slack_feasible = (delta_t_ms <= effective_slack);\n"
          "        ++deft_r_rec.candidates;\n"
          "        switch (deft_r::classify(delta_t_ms, task_slack, effective_slack))\n"
          "        {\n"
          "          case deft_r::rejection::none: ++deft_r_rec.feasible; break;\n"
          "          case deft_r::rejection::slack: ++deft_r_rec.rejected_slack; break;\n"
          "          case deft_r::rejection::cap: ++deft_r_rec.rejected_cap; break;\n"
          "        }\n"))
R.append(("    gpu_loads[best_device] = best_finish_time;  // Update gpu_loads AFTER getting old_sys_finish\n",
          "    gpu_loads[best_device] = best_finish_time;  // Update gpu_loads AFTER getting old_sys_finish\n"
          "    deft_r_state.start_ms[static_cast<int>(t.get_mapping_id())] = best_start_time;\n"
          "    deft_r_state.finish_ms[static_cast<int>(t.get_mapping_id())] = best_finish_time;\n"
          "    deft_r_rec.chosen_mhz = best_gpu_frequency;\n"
          "    deft_r_rec.chosen_feasible = best_slack_feasible;\n"
          "    deft_r_rec.start_ms = best_start_time;\n"
          "    deft_r_rec.finish_ms = best_finish_time;\n"
          "    deft_r_log.push_back(::std::move(deft_r_rec));\n"))
R.append(("      parse_dot_file(dag_file);\n      initialize_ranks_from_dot();\n",
          "      parse_dot_file(dag_file);\n      initialize_ranks_from_dot();\n      deft_r_build_state();\n"))
R.append(("        static double global_avg = 0; //get_global_average();\n",
          "        static double global_avg = 0; //get_global_average();\n"
          "        ++deft_r_rank_fallback_hits[task_type]; // DEFT-R: record that the rank fallback is used\n"))
R.append(("    fprintf(stderr, \"Final makespan: %.3f ms\\n\", last_system_finish_time);\n",
          "    fprintf(stderr, \"Final makespan: %.3f ms\\n\", last_system_finish_time);\n"
          "    deft_r_write_log();\n"))


def main():
    import hashlib
    base, out = Path(sys.argv[1]), Path(sys.argv[2])
    data = base.read_bytes()
    if hashlib.sha256(data).hexdigest() != BASE_SHA:
        sys.exit("base scheduler.cuh is not the working-tree facb4f5e")
    text = data.decode()
    for old, new in R:
        n = text.count(old)
        if n != 1:
            sys.exit(f"anchor matched {n} times, expected 1:\n{old}")
        text = text.replace(old, new)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(f"wrote {out}: {len(R)} replacements")


if __name__ == "__main__":
    main()
