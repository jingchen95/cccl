# Phase 3B DEFT reuse map

This audit treats the sibling `DEFT_Code` checkout as prior research code, not as measured truth for this experiment. Phase 3B reuses only mechanisms that are compatible with the retained CUDASTF logical DAG and the Phase 2A–D runtime.

## Reuse directly

No DEFT source file is copied or linked unchanged. The paths, device assumptions, scheduler integration, and clock APIs make a direct transplant unsafe. The existing Cholesky task names (`POTRF`, `TRSM`, `SYRK`, and `GEMM`) are retained as a common vocabulary only.

## Reuse with adaptation

| DEFT source | Reusable idea | Phase 3B adaptation |
|---|---|---|
| `../DEFT_Code/cudax/examples/stf/linear_algebra/NCU_metrics.sh` | NVTX-scoped, task-type-specific Nsight Compute collection | Keep as an optional follow-up diagnostic. Phase 3B primary timing uses CUDA events and does not require privileged profiler counters. Paths, metric set, and executable names must be parameterized. |
| `../DEFT_Code/cudax/examples/stf/linear_algebra/gpu_monitor.py` | NVML cumulative-energy and power queries, timestamped samples, signal-safe cleanup | Use `nvmlDeviceGetTotalEnergyConsumption` around synchronized repeated batches. Replace deprecated Applications Clocks control, remove the memory-clock parameter, and map devices through PCI identity. |
| `../DEFT_Code/cudax/examples/stf/linear_algebra/cholesky_power.sh` | One monitor per participating GPU and a bounded measurement window | Sum cumulative-energy deltas over the exact participating GPUs. Separate initialization, materialization, warm-up, first launch, and replay windows. |
| `../DEFT_Code/cudax/examples/stf/linear_algebra/cholesky_calibration.sh` | Automating a frequency sweep and retaining per-point raw files | Query the actual L40S supported set, select ten real core clocks, shard independent configurations over four GPUs, add same-GPU spot checks, and leave memory at its default. |
| `../DEFT_Code/cudax/examples/stf/linear_algebra/idlePower_freq.py` | Supported-frequency discovery and cleanup after each run | Retain only discovery/cleanup concepts. Phase 3B does not alter the memory clock and does not substitute sampled idle power for cumulative task energy. |

## Do not reuse

| DEFT source/artifact | Reason |
|---|---|
| `../DEFT_Code/cudax/include/cuda/experimental/__stf/frequency/GpuFrequencyTuner.cuh` | Calls deprecated `nvmlDeviceSetApplicationsClocks` and couples graphics and memory clocks. Phase 3B uses locked GPU core clocks and always resets them. |
| Clock-changing paths in `gpu_monitor.py` and `idlePower_freq.py` | They use Applications Clocks or `nvidia-smi -lmc`; memory-clock optimization is explicitly out of scope. |
| `../DEFT_Code/cudax/include/cuda/experimental/__stf/internal/scheduler.cuh` | Contains DEFT scheduling/search logic, model assumptions, MSI-like data state, and hard-coded transfer bandwidth (`208 * 1e5` bytes/ms). Phase 3B evaluates fixed candidate plans using measured L40S costs. |
| `../DEFT_Code/cudax/include/cuda/experimental/__stf/internal/msir.cuh` | A second coherence/data-state mechanism would conflict with the requirement that CUDASTF `logical_data` remain authoritative. |
| DEFT learned/model files, fitted equations, paper predictions, and prior L4/L40S result tables | They are not ground truth for this checkout, driver, CUDA toolkit, tile size, or execution path. Phase 3B records new raw measurements and does not fit or import a learned model. |
| Modified DEFT Cholesky application and scheduler integration wholesale | Phase 3B preserves the upstream 20-task algorithm and application submission structure, changing only context injection, eager library handles, plan materialization, and measurement boundaries. |

## Decision

The useful DEFT contribution is experimental-method scaffolding: task labels, sweep orchestration, cumulative-energy monitoring, and optional counter diagnostics. CUDASTF region formation, placement, DVFS ordering, data coherence, graph handles, and execution remain the already validated Phase 2A–D mechanisms. No DEFT optimizer, model, cache protocol, or memory-clock policy enters Phase 3B.
