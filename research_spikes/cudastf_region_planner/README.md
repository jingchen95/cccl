# CUDASTF joint region and placement spike

This directory validates the experimental `planned_graph_ctx` through Phase
2D and contains the Phase 3A reference exhaustive plan oracle. The runtime
planner owns `task -> region`, `region -> exec_place`, and an optional
`region -> target GPU core clock`; regions can be materialized either into one
whole-plan graph or as reusable, independently launchable execution handles.

One unchanged `submit_application()` function creates the diamond for every
run. Only the selected `region_planner` changes:

- A: `{T1}`, `{T2,T3}`, `{T4}`, all on GPU 0;
- B: `{T1,T2,T3}`, `{T4}`, all on GPU 0;
- P0: `{T1,T2,T3}` on GPU 0, `{T4}` on GPU 1;
- P1: `{T1,T2,T3}` on GPU 1, `{T4}` on GPU 0.
- C: `{T1}`, `{T2}`, `{T3}`, `{T4}` as four handles, with T2 and T3 on
  different GPUs.
- D: the same four handles, with R0/R1 on GPU 0 HIGH, R2 on GPU 1 LOW,
  and R3 on GPU 0 LOW.

The validator writes the logical DAG, task-to-region and region-to-device
mappings, derived region data semantics, native CUDA Graph DOT, detected
transfer nodes, task construction devices, handle ownership, executor launch
records, clock transitions/resets, CUDA-to-NVML PCI/UUID mappings, and two
replay iterations. P0/P1/C/D are reported as `SKIP`, not `PASS`, when fewer
than two GPUs are visible. Plan D reports `SKIP_DVFS` if locked-clock
permission is unavailable.

## Local GPU build and run

```bash
source /path/to/conda/etc/profile.d/conda.sh  # if CUDA is in a conda env
conda activate cuda-env
BUILD_DIR=build CUDA_ARCHITECTURES=native ./scripts/build.sh Release
BUILD_DIR=build RESULTS_DIR=results/local \
HIGH_CLOCK_MHZ=<supported-high-MHz> LOW_CLOCK_MHZ=<supported-low-MHz> \
./scripts/run.sh
```

## Two-GPU Minerva run

The isolated Minerva checkout used by this spike is
`/data/users/chjing/cccl-cudastf-region-spike-d10a88a`. From the checkout root:

```bash
ssh minerva
cd /data/users/chjing/cccl-cudastf-region-spike-d10a88a
sbatch --export=ALL,HIGH_CLOCK_MHZ=1980,LOW_CLOCK_MHZ=810 \
  research_spikes/cudastf_region_planner/scripts/minerva_phase2d.sbatch
sbatch research_spikes/cudastf_region_planner/scripts/minerva_nearby_tests.sbatch
```

The Slurm scripts source
`/data/users/chjing/miniforge3/etc/profile.d/conda.sh` and activate
`cuda-env`; they do not depend on an interactive `.bashrc`. The Phase 2D job
requests two L40S GPUs and builds for `sm_89`.

See `PHASE2D_REPORT.md` for the frequency-plan representation, injectable
clock controller, per-GPU state machine, permission result, and replay
evidence.

## Phase 3A exhaustive oracle

The isolated host-side oracle enumerates acyclic task partitions, region GPU
placements, and supported region frequencies for small retained DAGs. It uses
pluggable execution, transfer, DVFS, and materialization cost interfaces and
enumerates legal per-GPU region orders instead of assuming that all regions
serialize. A thin adapter converts CUDASTF `logical_task_graph` into the
oracle DAG and converts an oracle winner back into `region_plan`.

The host-only validator does not need CUDA:

```bash
BUILD_DIR=build-phase3a-host ./scripts/build_phase3a_host.sh
BUILD_DIR=build-phase3a-host RESULTS_DIR=results/phase3a_local \
  ./scripts/run_phase3a.sh
```

The full Minerva validation also compiles and runs the CUDASTF adapter:

```bash
ssh minerva
cd /data/users/chjing/cccl-cudastf-region-spike-d10a88a/research_spikes/cudastf_region_planner
sbatch scripts/minerva_phase3a.sbatch
```

See `PHASE3A_REPORT.md` for the search space, synthetic costs, exact schedule
model, objective winners, and remaining limitations. Phase 3A is an oracle
for small DAGs; no scalable heuristic or learned model is included.
