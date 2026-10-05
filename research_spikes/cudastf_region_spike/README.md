# CUDASTF region substrate spike

This isolated spike evaluates the checked-out CUDASTF as a task/data frontend and CUDA Graph region substrate. It does not implement a scheduler, coarsening algorithm, DVFS, or CUDASTF library changes.

The deterministic DAG used throughout is:

```text
          T1: X[i] = i + 1
             /             \
T2: Y = 2X + 3       T3: Z = X * X
             \             /
          T4: O = Y + Z
```

Every executable verifies `O[i] == X[i]^2 + 2*X[i] + 3`.

## What each executable tests

- `system_probe`: CUDA runtime/driver, visible devices, names, compute capability, and PCI bus IDs.
- `s1_graph_visibility`: public parent `cudaGraph_t`, nodes/edges/types/DOT, supported submission, public `cudaGraphExec_t`, and numerical correctness.
- `s2_task_graph_mapping`: low-level per-task child graphs, explicit marker-based mapping to parent child nodes, raw-handle comparison, and the absence of a public complete logical-DAG accessor.
- `s3_region_materialization`: valid Plan A `{T1}`, `{T2,T3}`, `{T4}` and Plan B `{T1,T2,T3}`, `{T4}` using the same task/kernel helpers, with region graph/exec access and replay.
- `s4_placement_variants`: fixed logical regions under P0 (A→GPU A, B→GPU B) and P1 (A→GPU B, B→GPU A), simultaneous whole-variant lifetime, selection, replay, and construction-device evidence. Fewer than two visible GPUs produces `SKIP_INSUFFICIENT_DEVICES`.

## Requirements

- This exact CCCL checkout.
- CMake 3.21 or newer and Ninja.
- A CUDA Toolkit with `nvcc` in `PATH`.
- A CUDA-capable GPU for runtime validation; two visible GPUs for S4.
- A host compiler supported by the selected CUDA Toolkit.

The CMake project adds this checkout with `add_subdirectory`, enables `CCCL::cudax`, and disables CCCL tests/examples/cuFile. It does not fetch or use another CCCL installation.

## Build

From this directory:

```bash
./scripts/build.sh
```

Choose a build type and architecture explicitly when desired:

```bash
CUDA_ARCHITECTURES=90 ./scripts/build.sh RelWithDebInfo
```

`BUILD_DIR` may override the default `./build`. `CUDA_ARCHITECTURES` accepts CMake's CUDA architecture syntax and defaults to `native`.

## Run

```bash
./scripts/run_spike.sh
```

Select the two devices and replay count:

```bash
./scripts/run_spike.sh --device-a 0 --device-b 1 --repetitions 20
```

An alternate build directory is supported:

```bash
./scripts/run_spike.sh --build-dir /path/to/build --device-a 0 --device-b 1
```

The runner creates `results/run_<UTC timestamp>/`, captures stdout and stderr separately, continues after safe test-level failures, and writes `spike_summary.csv` and `spike_summary.md`. It returns 1 only when an executable has overall status `FAIL`; `PARTIAL` and `SKIP` are expected substrate outcomes.

## Package results

Package the most recent run:

```bash
./scripts/package_results.sh
```

Or package a specific run:

```bash
./scripts/package_results.sh results/run_20260821T120000Z
```

The archive contains only reports, version metadata, CSV/JSONL results, logs, and DOT files—never binaries or the CCCL source tree.

## Chalmers Minerva Slurm commands

The login node does not expose the CUDA toolchain used by the compute nodes. The checked Minerva environment is
`cuda-env`, with CUDA 12.4 and Ninja. Its CMake is installed once, in an isolated directory under this checkout:

```bash
source /data/users/chjing/miniforge3/etc/profile.d/conda.sh
conda activate cuda-env
cd /path/to/cccl
python -m pip install --target .minerva-tools cmake==3.30.3
cd research_spikes/cudastf_region_spike
sbatch scripts/minerva_s1_s4.sbatch
```

The batch script requests two L40S GPUs, loads the conda environment non-interactively, builds for `sm_89`, runs the
suite, and packages a successful run. Do not run the build or GPU executables on the login node. `source ~/.bashrc`
is insufficient in a non-interactive Slurm shell because this account's `.bashrc` returns before its conda block;
source `conda.sh` directly as the script does.

The L40S path is the validated reference. An explicit L4 control can be submitted with:

```bash
sbatch --gres=gpu:L4:2 scripts/minerva_s1_s4.sbatch
```

On the audited Minerva configuration, the L4 control fails S4 cross-device numerical verification despite reporting
bidirectional peer access. See the substrate report and retained result package; use L40S for the reference run.

## Interpretation guardrails

- S2's marker is deliberate diagnostic instrumentation. It proves a robust mapping can be carried through a low-level child graph, not that CUDASTF provides an intrinsic task↔node association.
- Parent graph support/transfer/allocation nodes are not logical tasks.
- S3 rebuilds task descriptions under new boundaries. It tests planned rematerialization, not post-hoc coarsening.
- S4 keeps whole P0/P1 graphs alive in separate stackable contexts. It does not claim that sibling region handles coexist in one context or share one `async_resources_handle`.
- Latency is control-path telemetry only, with correctness and abstraction boundaries taking priority.
