# CUDASTF Phase 2D: region-aware GPU DVFS control

## Result

Phase 2D extends the opt-in planned CUDASTF path from:

```text
task -> region
region -> GPU
```

to:

```text
task -> region
region -> GPU
region -> optional target GPU core clock in MHz
```

The application `submit_application()` function is unchanged. Plans A, B,
P0, P1, and C omit clocks and retain their Phase 2A/2B/2C behavior. Plan D
uses the four independently launchable Phase 2C handles and adds a fixed
frequency plan.

The generic CUDASTF path does not include NVML. It exposes a small injectable
clock-controller interface; the spike validator supplies the NVML
implementation.

The Slurm job correctly reported `SKIP_DVFS`, not `PASS`, because its ordinary
user process received `Insufficient Permissions` from
`nvmlDeviceSetGpuLockedClocks`. A subsequent direct run on the idle `neptune`
node used the same executable under passwordless sudo and completed with
`clock_controller=NVML`, `clocks_reset=true`, and `status=PASS`. Five
additional clean-process repetitions also passed, for six consecutive real
NVML passes.

One earlier direct sudo attempt produced `Z[0]=0` and failed numerical
verification. Its transition CSV had not yet been emitted when verification
threw, and the failure was not reproduced after an explicit pre-run clock
reset. This is retained as an unresolved intermittent observation rather than
silently discarded or presented as a diagnosed CUDASTF defect.

No optimizer, scheduling search, energy model, Mustard integration,
memory-clock control, or cache policy was added.

## Files changed in Phase 2D

Core experimental path:

- `cudax/include/cuda/experimental/__stf/graph/logical_task_graph.cuh`
  adds the optional region target-core-clock field and accessors.
- `cudax/include/cuda/experimental/__stf/graph/planned_graph_ctx.cuh`
  propagates the target into each execution handle, defines the injectable
  controller, and adds the per-GPU DVFS state machine and diagnostics to the
  fixed-plan executor.

Spike validation:

- `test/nvml_clock_controller.cuh` implements CUDA-logical-device to NVML
  mapping and locked-clock control.
- `test/region_planner_validation.cu` adds Plan D, command-line clocks,
  transition/reset checks, mapping output, permission handling, and the
  explicitly labelled dry-run fallback.
- `CMakeLists.txt` links the validator to `CUDA::nvml`.
- `scripts/run.sh` retains A/B/P0/P1/C and adds D.
- `scripts/minerva_phase2d.sbatch` supplies the two-GPU Phase 2D run.
- `scripts/minerva_nearby_tests.sbatch` uses a fresh Phase 2D build infix.
- `README.md` documents Plan D and the new command line.

## Frequency-plan representation

`region_plan` now supports:

```cpp
plan.target_core_clock_mhz(region, frequency_mhz);
std::optional<unsigned int> frequency = plan.target_core_clock_mhz(region);
```

The setting is deliberately separate from `exec_place`: placement identifies
where a region executes, while frequency is mutable execution state of the
selected physical GPU.

The plan validator rejects a frequency attached to an unused region and a
zero-MHz target. A region may omit the value, so all older plans remain valid.
An independently materialized `region_execution_handle` retains and exposes
the optional value through `target_core_clock_mhz()`; graph construction and
instantiation are otherwise unchanged.

## Clock-controller interface

The generic interface contains only three operations:

```cpp
observed_core_clock_mhz(cuda_device)
set_core_clock_mhz(cuda_device, frequency_mhz)
reset_core_clock(cuda_device)
```

`region_dag_executor` accepts a shared controller when a frequency plan is
used. A frequency-bearing handle without a controller is rejected. Existing
frequency-free executor construction remains source compatible.

The validation adapter uses only the non-deprecated locked-GPU-clock APIs:

```text
nvmlDeviceSetGpuLockedClocks(device, f, f)
nvmlDeviceResetGpuLockedClocks(device)
```

It observes the SM clock with `nvmlDeviceGetClockInfo(..., NVML_CLOCK_SM, ...)`.
No Application Clocks or memory-clock API is used.

### CUDA-to-NVML mapping

CUDA logical IDs are not treated as NVML indices. For every CUDA device used
by the plan, the adapter:

1. obtains the PCI bus ID with `cudaDeviceGetPCIBusId`;
2. resolves the NVML device with `nvmlDeviceGetHandleByPciBusId_v2`;
3. records the returned NVML UUID and device name.

The successful direct sudo run recorded:

| CUDA logical device | PCI bus ID | NVML UUID | Name |
| --- | --- | --- | --- |
| 0 | `0000:4A:00.0` | `GPU-35fd1bf9-5849-1263-ccc4-a5ccc837400f` | NVIDIA L40S |
| 1 | `0000:61:00.0` | `GPU-a59fb458-a10d-49e3-c7e2-39daba72a66d` | NVIDIA L40S |

This remains correct when `CUDA_VISIBLE_DEVICES` reorders logical devices.

## Per-GPU frequency state machine

The executor maintains, per CUDA device:

- the last requested frequency, if any;
- region completion events submitted since the last transition or plan wait;
- whether the controller modified that GPU and therefore owes a reset.

For each topologically ready region:

1. enqueue only its normal Phase 2C predecessor event waits;
2. inspect the region's optional target frequency;
3. if it equals the device's current requested frequency, launch immediately;
4. if it differs, synchronize only the recorded region completion events for
   that CUDA device;
5. call the controller to change that device's core clock;
6. launch the existing region graphExec and record its completion event.

The transition does not call `cudaDeviceSynchronize` and does not synchronize
events belonging to other GPUs. Completed events may remain in the recorded
set until the next transition; synchronizing them again is harmless and keeps
the state representation conservative.

An omitted frequency means “make no frequency transition.” If a preceding
region has locked that GPU, an omitted region inherits the current execution
state. Plan D supplies a frequency for every region.

## Reset and error ownership

`reset_clocks()` first completes outstanding planned work, then resets every
GPU marked as modified. The executor destructor calls the same path, so normal
scope exit and exceptions restore clocks. If `execute()` throws after partial
submission, it synchronizes the recorded work and resets modified devices
before rethrowing.

The NVML adapter independently tracks every device on which a lock call
succeeded. Its destructor attempts to reset any remaining entries before
`nvmlShutdown`, providing a second ownership boundary. A reset failure after
a successful lock is treated as an error, not a permission skip.

## Plan D validation

The unchanged logical diamond is assigned as follows:

```text
       T1 / R0 / GPU0 / HIGH
          /                \
 T2 / R1 / GPU0 / HIGH   T3 / R2 / GPU1 / LOW
          \                /
       T4 / R3 / GPU0 / LOW
```

The clocks are command-line inputs. The final L40S run used supported values
`HIGH=1980 MHz` and `LOW=810 MHz`.

### Real NVML result

The direct sudo run initialized NVML, mapped both devices by PCI bus ID,
executed every physical lock/reset call successfully, and recorded
`controller_mode=NVML`. Across two iterations it recorded five necessary
transitions:

| Iteration | Trigger | GPU | Old state | New target | Recorded same-GPU regions | Incomplete same/other GPU |
| --- | --- | --- | --- | --- | ---: | --- |
| 0 | R0 | 0 | initial observed 2520 | 1980 | 0 | 0 / 0 |
| 0 | R2 | 1 | initial observed 2520 | 810 | 0 | 0 / 1 |
| 0 | R3 | 0 | 1980 | 810 | 2 | 1 / 1 |
| 1 | R0 | 0 | 810 | 1980 | 0 | 0 / 0 |
| 1 | R3 | 0 | 1980 | 810 | 2 | 1 / 1 |

There is no R1 transition in either iteration because R0 and R1 both request
HIGH. At each R3 transition, one GPU0 branch event and one other-GPU branch
event were still incomplete before the executor waited only for GPU0. This
demonstrates that R1 and R2 were concurrently in flight and that the
frequency barrier did not synchronize GPU1.

For both iterations, the HIGH-to-LOW controller call ended before the R3
graphExec launch timestamp. R3 retained its ordinary wait on both R1 and R2.

The executor issued one physical reset for each participating GPU. An
independent post-process `nvidia-smi` query observed both devices back at the
210 MHz idle/default clock. Immediate NVML current-clock observations around
a lock can still show the previous active/idle value; the transition CSV
therefore records both the requested state machine value and the observed
value without asserting that observation changes synchronously with the API
return.

The initial sudo run and five additional fresh-process repetitions all
reported `PASS`, yielding six consecutive successful real-NVML validations.

### Non-privileged Slurm result

The ordinary Slurm job could map and observe both NVML devices, but its first
lock call returned `Insufficient Permissions`. It correctly reported
`SKIP_DVFS` and continued with rows explicitly marked
`controller_mode=DRY_RUN`. That path also passed the state-machine,
concurrency, replay, numerical, and reset-bookkeeping checks, but it is not
counted as physical clock-control evidence.

### Correctness and replay

The validator retained four distinct graphs, graphExecs, and completion
events with one shared resource owner. All 256 X/Y/Z/O values passed after
both iterations. Every handle reached `launch_count == 2`, with no
rematerialization or re-instantiation. The independent graphs retained six
memcpy nodes, including the two expected cross-GPU transfers.

## Regression evidence

The final validation used source commit
`d10a88a945caa4ea63dd2a909cf789c6dbe085a4` plus the localized Phase 2A-D
patch, NVCC 12.4.131, GCC 13.3.0, CMake 3.30.3, Ninja, and `sm_89` on node
`neptune`.

- Phase 2D job `254696`: `COMPLETED 0:0`.
- A, B, P0, P1, and C: `PASS`.
- Non-privileged D: `SKIP_DVFS`; dry-run state machine and numerical replay:
  `PASS`.
- Direct sudo D on idle Neptune GPUs 0/1: real NVML `PASS`, followed by five
  additional real-NVML repetitions with `PASS`.
- Native CUDA multi-device graph control: `PASS`.
- Nearby CUDASTF job `254695`: `COMPLETED 0:0`;
  `cudax.test.stf.graph.graph_ctx_low_level` and
  `cudax.test.stf.graph.static_graph_ctx` both passed.

Artifacts are under `results/minerva_phase2d_254696/`.
The privileged real-NVML artifacts are under
`results/neptune_phase2d_nvml_20260822_01/`.
The five successful clean-process repetitions are archived under
`results/neptune_phase2d_nvml_repeats_20260822/`. The unreproduced initial
failure is retained under `results/neptune_phase2d_nvml_failed_20260822/`;
its `iteration_0/values.csv` records `Z[0]=0`, while X and Y are correct.
The corresponding Slurm logs are `minerva-phase2d-254696.{stdout,stderr}.log`
and `minerva-nearby-254695.{stdout,stderr}.log` alongside this report.

## Remaining limitations before a joint optimizer

- One earlier direct sudo attempt produced `Z[0]=0` and was not reproduced in
  six subsequent real-NVML runs. Failure-path transition logs should be
  emitted before numerical verification to make any recurrence diagnosable.
- Frequency state is local to one executor. Multiple independent executors
  controlling the same physical GPU require a shared arbitration layer.
- GPU clocks are device-global and can affect unrelated processes; production
  use needs exclusive ownership or cluster integration.
- A region without a target inherits the current clock state; no automatic
  default-state transition is inferred.
- Transition latency is recorded but not optimized or used as a cost.
- Pipelined iterations and graph parameter updates remain unsupported.
- Independent materialization retains the Phase 2C single-terminal-region
  restriction.
- There is no placement/frequency optimizer, scheduling search, energy model,
  memory-clock optimization, Mustard integration, or cache policy.

No optimizer work has started.

## Exact two-GPU Minerva commands

After synchronizing the patch into the isolated checkout:

```bash
ssh minerva
cd /data/users/chjing/cccl-cudastf-region-spike-d10a88a

sbatch --export=ALL,HIGH_CLOCK_MHZ=1980,LOW_CLOCK_MHZ=810 \
  research_spikes/cudastf_region_planner/scripts/minerva_phase2d.sbatch

sbatch research_spikes/cudastf_region_planner/scripts/minerva_nearby_tests.sbatch
```

For the privileged physical-DVFS validation on an idle Neptune node, use the
node-local `/tmp` because the shared `/data/users` filesystem root-squashes
sudo processes:

```bash
ssh minerva
ssh neptune
source /data/users/chjing/miniforge3/etc/profile.d/conda.sh
conda activate cuda-env
cd ~/cccl-cudastf-region-spike-d10a88a/research_spikes/cudastf_region_planner

tmp_results="$(mktemp -d /tmp/chjing_phase2d_nvml.XXXXXX)"
sudo -n nvidia-smi -i 0,1 --reset-gpu-clocks
sudo -n env \
  CUDA_VISIBLE_DEVICES=0,1 \
  LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:/lib/x86_64-linux-gnu" \
  "${PWD}/build-minerva/region_planner_validation" \
    --plan d --device-a 0 --device-b 1 \
    --high-clock-mhz 1980 --low-clock-mhz 810 \
    --results-dir "${tmp_results}"
sudo -n nvidia-smi -i 0,1 --reset-gpu-clocks
sudo -n cat "${tmp_results}/summary.txt"
```

The selected frequencies are supported by the Minerva L40S nodes used for
this run. For another GPU model, replace them with two values reported by:

```bash
nvidia-smi -q -d SUPPORTED_CLOCKS
```

The Slurm script sources
`/data/users/chjing/miniforge3/etc/profile.d/conda.sh`, activates `cuda-env`,
and builds for `sm_89`; an interactive `.bashrc` is not required.
