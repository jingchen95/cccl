# Focused DVFS break-even / P2P recalibration

This study extends the existing GNN fixture with real chained GEMMs and an
optional trailing SpMM. It does not modify CUDASTF core or its measurement
loop, add an optimizer, or rerun the historical sweep.

## Protocol

- Fixed two independent partitions for both one- and two-GPU mappings.
- Per partition: 131072 rows, 32 nonzeros/row, FP32 width 512.
- HIGH work: 1, 2, 4, 8, 16, 32 chained GEMMs; actual CUDA-event durations
  determine the x-axis, not nominal duration targets.
- Two real application patterns: SpMM→GEMMs, and SpMM→GEMMs→SpMM.
- Matched uniform requested 720/1500/2520 MHz versus requested
  SpMM720/GEMM2520 MHz. Only policy differs within each comparison.
- 48 one-GPU plans, then 24 two-GPU plans at short / first observed crossover
  (or medium if absent) / long work amounts. No four-GPU GNN plans.
- Separate numerical verification run; measured graphs have no validation
  tasks. Five independent >=1 s whole-participating-GPU energy batches.
- LOW→HIGH repeated execution incurs HIGH→LOW at the next replay start.
  Both transitions are charged. There is no one-switch-only batched energy
  claim; API latency and event-wait time remain separate.
- Default fixture smoke test, injected error-path clock-reset test,
  content-verified 12-direction P2P audit, and repaired accounting gate.
- P2P calibration: sources 1/2/3→destination0, 32/64/128 MiB, unlocked and
  requested1500/1755 MHz. Host and CUDA-event timings both recorded.
  Endpoint clock samples are not represented as sustained mean clocks.
- Validate new1755 MHz edge lookup against the existing job272179 DLRM
  copy-duration sums. This is not an independent placement prediction.

## Commands

On Minerva (existing cuda-env / remote checkout):

```bash
source /data/users/chjing/miniforge3/etc/profile.d/conda.sh
conda activate cuda-env
repo=/data/users/chjing/cccl-cudastf-region-spike-d10a88a
cmake -S "$repo/research_spikes/gnn_dlrm_full_dag" \
  -B "$repo/research_spikes/dvfs_break_even/build-minerva" -GNinja \
  -DCCCL_SOURCE_DIR="$repo" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build "$repo/research_spikes/dvfs_break_even/build-minerva" \
  --target planned_mixed_dags dvfs_p2p_probe -j4
mkdir -p "$repo/research_spikes/dvfs_break_even/results"
sbatch "$repo/research_spikes/dvfs_break_even/uranus_break_even.sbatch"
```

The script requires exclusive Uranus allocation and sudo for clock control.
It preserves privileged `/tmp` raw directories and copies their contents as
the user, avoiding root-squash on `/data`. All result and derived directories
are newly created; existing raw data is never edited. Source/binary hashes
are captured by the job, and analysis hashes its inputs before and after.

Final conclusions require completed hardware measurements. Do not interpret
successful compilation or host tests as a GPU validation result.
