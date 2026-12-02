# E4: minimal reuse instrumentation (CPU preparation, 2026-11-20)

The [A100 short-run entry](short_run/README.md) now connects both patches to the existing plan and validation paths. It prepares the paired flag-on/off diagnostic and retains the original per-phase counters and process wall time. The short run is prepared locally and awaits the A100 builds and allocation.

| path | state |
|---|---|
| Graph path: `planned_cholesky` (QR/Cholesky) | **implemented as an opt-in patch, compile-checked; not run on a GPU, not deployed** |
| Stream path: `planned_gcn_stf` (GCN) | **implemented as an opt-in patch (2026-11-20 evening), compile-checked; not run on a GPU, not deployed** (`src_stream/`, section below) |

No shared source, binary or freeze was modified.

## Graph path: `--phase-log` patch

- **Base:** `cholesky_phase3b/src/planned_cholesky.cu`, sha256 `1984182719a93cde803f858841f8d1d924e29d855eb60c5c999a5f11d0fa552a`. The same sha is on Minerva (`/data/users/chjing/cccl-cudastf-region-spike-d10a88a/...`).
- **Patched source:** `src/planned_cholesky.cu`, sha256 `7522d8e7d54da824fb14081caef7481e48c30fe40dd958eecb0ea4bce5891245`.
- **Diff:** `planned_cholesky_phaselog.patch`, sha256 `cd4ac72e1211101eb2d9d9225d1ae162b0bba4d3cd04ea573d479c1aef108bef`.
- **Compile check:**
  - Done on the Minerva login node: nvcc 12.4, the `build-minerva-qr` flags (sm_89, c++20), rc 0, 75 s. The log is `compile_check_minerva.log`.
  - Only three pre-existing "declared but never referenced" warnings appear.
  - The object was written to `/data/users/chjing/claude_scratch/e4_phaselog_20261120/`, a new path. Nothing was linked or run.
- **Behaviour without the flag:**
  - No extra NVML call or clock read, and no output: `mark()` returns before sampling when disabled, and the constructor samples only when enabled.
  - The only additions on the disabled path are a boolean test per mark and an empty `phase_logger` object.
  - The legacy `raw_runs.csv`, `summary.txt` and `region_runs.csv` are unchanged.
- **With `--phase-log`:** writes `phases.csv` with columns `phase, iteration, start_wall_ns, end_wall_ns, duration_ms, total_gpu_energy_mj, gpu<d>_energy_mj`.
  - Wall time is `system_clock` epoch ns, so it can be aligned with external monitors.
  - Energy is the NVML total-energy counter of every plan GPU.
  - Phases are contiguous: each edge is sampled once, closes one phase and opens the next, so nothing is double-counted.

| phase (iteration -1 = once per process) | recurrence | content |
|---|---|---|
| `library_handles` | process | cuBLAS/cuSOLVER handles per GPU |
| `context_and_input_buffers` | process | `planned_graph_ctx`, tiled matrix and pristine replicas |
| `task_submission` | process | logical task submission (+ QR workspaces) |
| `logical_dag_check_and_export` | process | DAG checks + `logical_*.csv` |
| `materialize_regions` | process | region graph capture + instantiation (= legacy `materialization_ms`) |
| `structure_export_and_executor_setup` | process | metadata/graph files, clock controller, executor, events |
| `restore_before_window` | per replay | input restore (+ verification copy clear) |
| `window` | per replay | **contains the legacy window**, plus the two legacy counter reads at its edges |
| `drain_after_window` | per replay | clock-request drain |
| `bookkeeping_and_verification_after_window` | per replay | measurement bookkeeping, verification when `--verify` |
| `clock_reset` | process | reset clocks |
| `result_export` | process | diagnostics and CSV/summary writing |

- **Not covered:**
  - option and plan parsing before the first edge;
  - destructors after `result_export` (graph, buffer, handle and NVML teardown);
  - process launch.

  The runner's wall stamps around the process can bound them. Each mark adds one NVML read per GPU (cost visible in the per-phase durations). The legacy window is untouched, so legacy results reconcile directly.
- **Remaining before a GPU run:**
  - build in a new directory, `build-minerva-qr-phaselog`;
  - run one verification replay with and without `--phase-log`, to check the instrumentation overhead against the legacy window (a matched control);
  - then freeze repetition counts after a single-replay cost probe.

## Stream path (`planned_gcn_stf/src/planned_gcn_stf.cu`): design (implemented below)

Its legacy window has a different boundary from the graph path's. In `replay()` (586-860):

- `e0`/`t0` are read after the `stream_ctx` is created and the logical data are registered (lines 613-690).
- The window then covers task submission, `init` (batch-reset) and `shared_pull` extras, compute, **`ctx.finalize()` (context teardown)** and device synchronisation, ending at line 846-851.
- The clock set plus a 100 ms settle sleep (lines ~595-601) come before the context.

Proposed marks, using the same `phase_logger` class copied into the driver:

1. `clock_set_and_settle`: replay entry → before `stream_ctx ctx` (per replay)
2. `context_and_registration`: → before `e0` (per replay)
3. `window_legacy`: `e0` → after the energy reads at 851 (per replay; contains init, pull, compute, finalize)
4. `post_window_readback`: checksum readback (per replay, `--checksum` only)
5. process-level: options/plan, `gpu_state` (handles, green contexts), `dag_buffers` allocation and initialisation (main 915-1093), and result export after 1096.

The stream path's `init`, `shared_pull` and `finalize` recur **inside** its legacy window, unlike the graph path, where restore and drain are outside. A common recurring boundary must therefore be defined as the union **[before context creation, after finalize/sync]** for the stream path and **[restore start, drain end]** for the graph path. Report both the legacy and the common figures.

- **Estimate:** 0.5 day CPU to implement and compile-check, plus one verification run.

## E4 measurement plan (after both builds exist; not frozen)

- **Graph:** A100 QR `heft_k4_uniform_1260` vs `heft_k4_uniform_1410`.
- **Stream:** A100 large GCN, frozen 1140 MHz pick vs `default_k4`.
- **Process pattern:** one persistent process per strategy. Choose repetition counts after a single-replay probe (QR is about 7 s per replay; candidates 1/10/50), and fix a wall cap before formal timing.
- **Formula:** `E_p(N,M) = C_off,p + M*C_proc,p + N*e_rec,p` on the allocated-GPU boundary.
  - CPU or full-node energy stays missing unless measured, and is never estimated from TDP.
  - Offline planning costs are CPU time from `planning_cost_ledger_20261027.md`, reported as time, not joules.

## Stream path: `--phase-log` patch (implemented 2026-11-20 evening)

- **Base:** `planned_gcn_stf/src/planned_gcn_stf.cu`, sha256 `358342a29ef0879884453f48abda6ddf7517dbd9e460064aeb390ccd606e73a7`, copied to `src_stream/planned_gcn_stf.base.cu`.
  - The deployed Minerva binary `planned_gcn_stf/build-minerva/planned_gcn_stf` (sha256 prefix `9f25ca46982d4408`) is untouched.
- **Patched source:** `src_stream/planned_gcn_stf.cu`, sha256 `f77b9a60cf12db05c3efba95ddff4ac5a975b59e4f9516ef16b20ee8fe49556a`. It is generated by `src_stream/make_stream_patch.py`; every replacement must match exactly once.
- **Diff:** `src_stream/planned_gcn_stf_phaselog.patch`, sha256 `c446422557739b980d46d0fd3c8d0a253214dc5b2cdfe7550432fc0a592fe141`.
- **Compile check:**
  - Done on the Minerva login node with the exact `build-minerva` nvcc command (nvcc 12.4, sm_89, c++20, `--extended-lambda`): rc 0, 56 s. The log is `src_stream/compile_check_minerva.log`.
  - Only one pre-existing "declared but never referenced" warning appears (`nvml_session::uuid`).
  - The object was written to the new path `/data/users/chjing/claude_scratch/e4_phaselog_stream_20261120/`. Nothing was linked or run.
- **Behaviour without `--phase-log`:**
  - No extra NVML call, clock read, synchronisation or output.
  - The additions on the disabled path are a boolean test per mark, two extra `replay()` arguments and an empty logger.
  - `raw_runs.csv`, `switches.csv`, the checksums and the metadata are unchanged.
- **With `--phase-log`:**
  - NVML handles are taken before the per-GPU setup so that the setup can be measured; `add()` is idempotent.
  - One `cudaDeviceSynchronize` per GPU closes `dag_buffers` after its initialisation kernels.
  - Output: `phases.csv` in the output directory, appended like the other CSVs, with columns `plan, process_start_wall_ns, phase, iteration, start_wall_ns, end_wall_ns, duration_ms, total_gpu_energy_mj, gpu<d>_energy_mj`.
  - Replay iterations `0..warmup-1` are the warm-ups; `-1` marks a process-level phase.

| phase | recurrence | content |
|---|---|---|
| `gpu_state` | process | contexts, green contexts, cuSPARSE/cuBLAS handles, checksum buffers |
| `dag_buffers` | process | memory check, slot/graph/W allocation and initialisation, SpMM workspaces, optional host move |
| `clock_set_and_settle` | per replay | from the previous mark: initial clock set + 100 ms settle |
| `checksum_reset_context_and_registration` | per replay | checksum memsets + sync, `stream_ctx`, logical-data registration, trace events |
| `window` | per replay | **contains the legacy window** `[e0, energy reads]`: init/shared_pull extras, compute, `ctx.finalize()`, device sync |
| `post_window_readback` | per replay | checksum readback, trace readout (empty in measurement mode) |
| `clock_reset` | process | locked clocks reset |
| `result_export` | process | CSV and metadata writing |

- **Not covered:**
  - option/plan parsing, `cuInit` and NVML init before the first edge;
  - destructors after `result_export`;
  - process launch.

### Measurement caveat for both paths (found during the E3 pre-check, 2026-11-20)

- On L40S the NVML total-energy counter changes only every ~100 ms (`../e3_deft/timeline_check/counter_resolution_281793.csv`).
- Phase **energies** of phases much shorter than ~1 s are therefore not resolved. Their wall times are.
- For E4, report energy only for phases or sums of phases of ≥ ~1 s, or aggregate over many replays. A100 and H100 counter periods must be checked on their own traces before use.

### Remaining before a GPU run (both paths)

- Build each path in a new directory (`build-minerva-qr-phaselog`, `build-minerva-phaselog`).
- Run one verification replay with and without `--phase-log`, as a matched overhead control against the legacy window.
- Then freeze repetition counts after a single-replay cost probe.

**Common recurring boundary:**

- graph path: `restore_before_window` + `window` + `drain_after_window`;
- stream path: `checksum_reset_context_and_registration` + `window`. This matches the design boundary [before context creation, after finalize/sync]; `clock_set_and_settle` is reported separately, as the graph path's initial clock set is outside its window.

Report both the legacy windows and these unions.
