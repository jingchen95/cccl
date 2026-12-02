#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""E3 option (a), 2026-11-21: minimal opt-in --window-stamps for planned_cholesky (graph path).

Records, for every replay window, the epoch time (std::chrono::system_clock = CLOCK_REALTIME, the clock of the external
gpu_monitor.py's time.time()) right after each of the two existing steady_clock edges of the legacy window, plus those
steady_clock edges themselves (same domain as clock_requests.csv posted_ns). Values are kept in the in-memory
run_measurement records and written to window_stamps.csv after the last replay, next to raw_runs.csv.

Deliberately NOT the E4 --phase-log path: that path samples the NVML energy counter of every GPU at every phase edge
(about 4 edges per replay) and its 'window' phase edges lie outside the legacy edges (before the legacy energy_before
read, after the legacy energy_after read). Here: no NVML call, no synchronisation, no I/O and no change in submission or
clock-control order; with the flag off the added code is one branch per edge and per output block.

  usage: make_window_stamps_patch.py BASE_SOURCE OUT_SOURCE      (every replacement must match exactly once)"""
import sys
from pathlib import Path

REPLACEMENTS = [
    # 1. epoch helper next to the existing steady_clock timestamp_ns()
    (
        "    std::chrono::duration_cast<std::chrono::nanoseconds>(steady_clock::now().time_since_epoch()).count());\n}\n",
        "    std::chrono::duration_cast<std::chrono::nanoseconds>(steady_clock::now().time_since_epoch()).count());\n}\n"
        "\n"
        "//! --window-stamps (E3, 2026-11-21): epoch ns of system_clock (CLOCK_REALTIME), the external monitor's time domain\n"
        "long long epoch_ns()\n"
        "{\n"
        "  return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::system_clock::now().time_since_epoch()).count();\n"
        "}\n",
    ),
    # 2. option
    (
        "  std::size_t warmup_iterations = 1;\n",
        "  std::size_t warmup_iterations = 1;\n"
        "  bool window_stamps = false; // --window-stamps (E3, 2026-11-21): window_stamps.csv with the epoch time of the legacy window\n"
        "                              // edges; two clock reads per window, held in memory, written after the last replay\n",
    ),
    # 3. parser
    (
        '    else if (argument == "--warmup" && index + 1 < argc)\n',
        '    else if (argument == "--window-stamps")\n'
        "    {\n"
        "      result.window_stamps = true;\n"
        "    }\n"
        '    else if (argument == "--warmup" && index + 1 < argc)\n',
    ),
    # 4. measurement record
    (
        "  std::size_t transition_count = 0;\n",
        "  std::size_t transition_count = 0;\n"
        "  long long steady_start_ns = 0, steady_end_ns = 0; // --window-stamps only: the legacy steady_clock window edges\n"
        "  long long wall_start_ns = 0, wall_end_ns = 0; // --window-stamps only: epoch ns read right after each edge\n",
    ),
    # 5. start edge: read right after the legacy start (after energy_before, before the first replay's events)
    (
        "      const auto start = steady_clock::now();\n",
        "      const auto start = steady_clock::now();\n"
        "      const long long wall_start_ns = parsed.window_stamps ? epoch_ns() : 0;\n",
    ),
    # 6. end edge: read right after the legacy end (after executor.wait(false), before energy_after)
    (
        "      const auto end = steady_clock::now();\n",
        "      const auto end = steady_clock::now();\n"
        "      const long long wall_end_ns = parsed.window_stamps ? epoch_ns() : 0;\n",
    ),
    # 7. keep them in the record (after the window and after the clock-request drain)
    (
        "      measurement.batch_repetitions = batch_repetitions;\n",
        "      measurement.batch_repetitions = batch_repetitions;\n"
        "      if (parsed.window_stamps)\n"
        "      {\n"
        "        measurement.steady_start_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(start.time_since_epoch()).count();\n"
        "        measurement.steady_end_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(end.time_since_epoch()).count();\n"
        "        measurement.wall_start_ns = wall_start_ns;\n"
        "        measurement.wall_end_ns = wall_end_ns;\n"
        "      }\n",
    ),
    # 8. output, after raw_runs.csv (after every replay, the clock reset and the diagnostics)
    (
        '    std::ofstream summary(parsed.results_dir / "summary.txt");\n',
        "    if (parsed.window_stamps)\n"
        "    {\n"
        '      std::ofstream stamps(parsed.results_dir / "window_stamps.csv");\n'
        '      stamps << "iteration,warmup,batch_repetitions,steady_start_ns,steady_end_ns,wall_start_ns,wall_end_ns,makespan_ms\\n";\n'
        "      for (const run_measurement& measurement : measurements)\n"
        "      {\n"
        "        stamps << measurement.iteration << ',' << measurement.warmup << ',' << measurement.batch_repetitions << ','\n"
        "               << measurement.steady_start_ns << ',' << measurement.steady_end_ns << ',' << measurement.wall_start_ns << ','\n"
        "               << measurement.wall_end_ns << ',' << std::setprecision(17) << measurement.makespan_ms << '\\n';\n"
        "      }\n"
        "    }\n"
        "\n"
        '    std::ofstream summary(parsed.results_dir / "summary.txt");\n',
    ),
]


def main():
    base, out = Path(sys.argv[1]), Path(sys.argv[2])
    text = base.read_text()
    for old, new in REPLACEMENTS:
        count = text.count(old)
        if count != 1:
            sys.exit(f"anchor matched {count} times, expected 1:\n{old}")
        text = text.replace(old, new)
    out.write_text(text)
    print(f"wrote {out}: {len(REPLACEMENTS)} replacements")


if __name__ == "__main__":
    main()
