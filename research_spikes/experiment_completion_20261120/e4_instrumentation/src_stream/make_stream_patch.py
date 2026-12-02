#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Apply the opt-in --phase-log instrumentation to a COPY of planned_gcn_stf.cu (stream path, E4). Every replacement must
match exactly once; the base file is never modified. usage: make_stream_patch.py  (in this directory)"""
from pathlib import Path

base = Path("planned_gcn_stf.base.cu").read_text()
s = base


def rep(old, new):
    global s
    assert s.count(old) == 1, (s.count(old), old[:80])
    s = s.replace(old, new)


# 1 option
rep('''  std::filesystem::path output = "planned_gcn_stf_out";
};''', '''  std::filesystem::path output = "planned_gcn_stf_out";
  bool phase_log = false; // --phase-log (E4, opt-in): contiguous wall/NVML-energy phases in phases.csv; the legacy
                          // window, its counter reads and every legacy output are unchanged
};''')
rep('''    else if (a == "--checksum") o.checksum = true;''', '''    else if (a == "--checksum") o.checksum = true;
    else if (a == "--phase-log") o.phase_log = true;''')

# 2 logger class after nvml_session
rep('''private:
  std::map<int, nvmlDevice_t> handles_;
  std::map<int, std::string> uuid_;
  std::string name_;
};
''', '''private:
  std::map<int, nvmlDevice_t> handles_;
  std::map<int, std::string> uuid_;
  std::string name_;
};

// E4 --phase-log: each mark() samples system_clock and the NVML total-energy counter of every plan GPU once; the sample
// closes the current phase and opens the next, so phases are contiguous and nothing is counted twice. Disabled: mark()
// returns before sampling and the constructor samples nothing. NOTE: the counter steps every ~100 ms on some GPUs (L40S),
// so the energy of a phase shorter than a few hundred ms is not resolved; its wall time is.
class phase_logger
{
public:
  phase_logger(bool enabled, const nvml_session& nvml, std::vector<int> gpus)
      : enabled_(enabled), nvml_(nvml), gpus_(std::move(gpus))
  {
    if (enabled_)
    {
      last_ = sample();
      process_start_ns_ = last_.wall_ns;
    }
  }
  void mark(const std::string& phase, long long iteration)
  {
    if (!enabled_) return;
    edge next = sample();
    rows_.push_back({phase, iteration, last_, next});
    last_ = std::move(next);
  }
  void write(const std::filesystem::path& file, const std::string& plan_name) const
  {
    if (!enabled_) return;
    const bool fresh = !std::filesystem::exists(file) || std::filesystem::file_size(file) == 0;
    std::ofstream out(file, std::ios::app);
    if (fresh)
    {
      out << "plan,process_start_wall_ns,phase,iteration,start_wall_ns,end_wall_ns,duration_ms,total_gpu_energy_mj";
      for (const int g : gpus_) out << ",gpu" << g << "_energy_mj";
      out << '\\n';
    }
    for (const auto& r : rows_)
    {
      long long total = 0;
      for (const int g : gpus_) total += static_cast<long long>(r.end.energy_mj.at(g) - r.start.energy_mj.at(g));
      out << plan_name << ',' << process_start_ns_ << ',' << r.phase << ',' << r.iteration << ',' << r.start.wall_ns << ',' << r.end.wall_ns << ','
          << std::setprecision(17) << (r.end.wall_ns - r.start.wall_ns) / 1.0e6 << ',' << total;
      for (const int g : gpus_) out << ',' << static_cast<long long>(r.end.energy_mj.at(g) - r.start.energy_mj.at(g));
      out << '\\n';
    }
    if (!out) throw std::runtime_error("failed to write " + file.string());
  }

private:
  struct edge
  {
    long long wall_ns = 0;
    std::map<int, unsigned long long> energy_mj;
  };
  struct row
  {
    std::string phase;
    long long iteration;
    edge start, end;
  };
  edge sample() const
  {
    edge e;
    e.wall_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
    for (const int g : gpus_) e.energy_mj[g] = nvml_.energy_mj(g);
    return e;
  }
  bool enabled_;
  const nvml_session& nvml_;
  std::vector<int> gpus_;
  long long process_start_ns_ = 0;
  edge last_;
  std::vector<row> rows_;
};
''')

# 3 replay signature and per-replay marks
rep('''run_result replay(const options& o, const plan_file& plan, std::map<int, gpu_state>& gpus, dag_buffers& buf, nvml_session& nvml,
                  bool timed)
{''', '''run_result replay(const options& o, const plan_file& plan, std::map<int, gpu_state>& gpus, dag_buffers& buf, nvml_session& nvml,
                  bool timed, phase_logger& phases, long long iteration)
{''')
rep('''    for (const auto& [g, mhz] : current) nvml.set_clock(g, mhz);
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }
''', '''    for (const auto& [g, mhz] : current) nvml.set_clock(g, mhz);
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }
  phases.mark("clock_set_and_settle", iteration); // from the previous mark (previous replay end or process setup)
''')
rep('''  std::map<int, unsigned long long> e0;
  for (const int g : plan.gpus) e0[g] = nvml.energy_mj(g);''', '''  std::map<int, unsigned long long> e0;
  phases.mark("checksum_reset_context_and_registration", iteration); // memsets + sync, stream_ctx, logical data, trace events
  for (const int g : plan.gpus) e0[g] = nvml.energy_mj(g);''')
rep('''    result.energy_total_mj += result.energy_mj[g];
  }
  if (o.checksum)
  {''', '''    result.energy_total_mj += result.energy_mj[g];
  }
  // contains the legacy window [e0, energy reads]: init/shared_pull extras, compute, ctx.finalize(), device sync
  phases.mark("window", iteration);
  if (o.checksum)
  {''')
rep('''  P_CHECK(cudaSetDevice(buf.home));
  static_cast<void>(timed);
  return result;''', '''  P_CHECK(cudaSetDevice(buf.home));
  phases.mark("post_window_readback", iteration); // --checksum readback, --trace event readout (empty otherwise)
  static_cast<void>(timed);
  return result;''')

# 4 process-level marks in main
rep('''    nvml_session nvml;
    std::map<int, gpu_state> gpus;''', '''    nvml_session nvml;
    // --phase-log: NVML handles are taken before the per-GPU setup so that it can be measured (add() is repeated, idempotent)
    if (o.phase_log)
      for (const int g : plan.gpus) nvml.add(g);
    phase_logger phases(o.phase_log, nvml, plan.gpus);
    std::map<int, gpu_state> gpus;''')
rep('''      gpus.emplace(g, std::move(st));
    }
''', '''      gpus.emplace(g, std::move(st));
    }
    phases.mark("gpu_state", -1); // contexts, green contexts, cuSPARSE/cuBLAS handles, checksum buffers
''')
rep('''      for (int k = 0; k < K_work; ++k) P_CHECK(cudaMalloc(&st.work[k], std::max<std::size_t>(buf.work_bytes, 1)));
    }
    P_CHECK(cudaSetDevice(buf.home));
''', '''      for (int k = 0; k < K_work; ++k) P_CHECK(cudaMalloc(&st.work[k], std::max<std::size_t>(buf.work_bytes, 1)));
    }
    P_CHECK(cudaSetDevice(buf.home));
    if (o.phase_log)
      for (const int g : plan.gpus)
      {
        P_CHECK(cudaSetDevice(g));
        P_CHECK(cudaDeviceSynchronize()); // phase-log only: close the phase after the initialisation kernels
      }
    P_CHECK(cudaSetDevice(buf.home));
    phases.mark("dag_buffers", -1); // memory check, slot/graph/W allocation and initialisation, SpMM workspaces
''')
rep('''    for (int w = 0; w < o.warmup; ++w) replay(o, plan, gpus, buf, nvml, false);
    std::vector<run_result> results;
    for (int r = 0; r < o.repeats; ++r) results.push_back(replay(o, plan, gpus, buf, nvml, true));
    if (o.allow_clocks)
      for (const int g : plan.gpus) nvml.set_clock(g, 0);''', '''    long long replay_index = 0; // phases.csv: iterations 0..warmup-1 are warm-up replays
    for (int w = 0; w < o.warmup; ++w) replay(o, plan, gpus, buf, nvml, false, phases, replay_index++);
    std::vector<run_result> results;
    for (int r = 0; r < o.repeats; ++r) results.push_back(replay(o, plan, gpus, buf, nvml, true, phases, replay_index++));
    if (o.allow_clocks)
      for (const int g : plan.gpus) nvml.set_clock(g, 0);
    phases.mark("clock_reset", -1);''')
rep('''    std::cout << "PLANNED_GCN_STF_PASS plan="''', '''    phases.mark("result_export", -1);
    phases.write(o.output / "phases.csv", o.plan_name);
    std::cout << "PLANNED_GCN_STF_PASS plan="''')

Path("planned_gcn_stf.cu").write_text(s)
print("patched", len(base.splitlines()), "->", len(s.splitlines()), "lines")
