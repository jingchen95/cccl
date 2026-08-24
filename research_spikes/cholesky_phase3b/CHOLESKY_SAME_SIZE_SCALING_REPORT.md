# Same-size tiled Cholesky scaling on Uranus L40S

Date: 2026-08-24  
Status: **COMPLETE**  
CCCL base commit: `d10a88a945caa4ea63dd2a909cf789c6dbe085a4`  
Transport: `DIRECT_P2P`

## Result

Smaller 2048 tiles expose measurably more useful four-GPU parallelism for the
same 32768×32768 Cholesky problem. At the task-level, 16×16/2048 is 13.67%
faster than 8×8/4096 on four GPUs and scales 2.96× from its task-level one-GPU
endpoint, versus 2.36× for 8×8/4096. The two-GPU difference is small; most of
the extra benefit appears when all four GPUs are used.

Race-to-idle does **not** win the energy objective. The measured
minimum-energy plan for both tilings is panel-coarse on one GPU at 2010 MHz.
The best two-GPU energy is 16.58–16.72% higher, and the best four-GPU energy is
35.53% higher for 16×16/2048 and 50.30% higher for 8×8/4096. More GPUs reduce
time, but the summed participating-GPU power increases faster than execution
time falls.

The winning granularity category does not change between the two cases:

- minimum time: task-level, four GPUs, 2520 MHz;
- minimum energy: panel-coarse, one GPU, 2010 MHz;
- minimum EDP: task-level, four GPUs, 2520 MHz.

The relative granularity gaps do change. At four GPUs and 2520 MHz, task-level
is only 2.66% faster than structured-output-tile for 16×16/2048, but 13.49%
faster for 8×8/4096. The finer DAG makes the 136-region structured plan nearly
as effective as the 816-region endpoint; the coarser DAG benefits more from
splitting 36 structured regions into 120 task regions.

## Primary winners

Time is median replay makespan. Energy is median NVML whole-GPU energy summed
over every GPU participating in the plan. EDP is their product. Average power
is derived as energy/time and includes active, communication, wait, and idle
power during the replay interval.

| Case | Objective | Plan | Regions / GPUs / MHz | Time (s) | Energy (MJ) | EDP (10⁹ mJ·ms) | Avg. power (W) | Actual P2P |
|---|---|---|---|---:|---:|---:|---:|---:|
| 16×16 / 2048 | time | `task_level_4gpu_f2520` | 816 / 4 / 2520 | **3.650** | 1.620 | **5.914** | 443.9 | 316 / 10.603 GB |
| 16×16 / 2048 | energy | `panel_coarse_1gpu_f2010` | 16 / 1 / 2010 | 12.221 | **1.105** | 13.500 | 90.4 | 0 / 0 |
| 16×16 / 2048 | EDP | `task_level_4gpu_f2520` | 816 / 4 / 2520 | **3.650** | 1.620 | **5.914** | 443.9 | 316 / 10.603 GB |
| 8×8 / 4096 | time | `task_level_4gpu_f2520` | 120 / 4 / 2520 | **4.228** | 1.837 | **7.766** | 434.4 | 64 / 8.590 GB |
| 8×8 / 4096 | energy | `panel_coarse_1gpu_f2010` | 8 / 1 / 2010 | 12.216 | **1.133** | 13.845 | 92.8 | 0 / 0 |
| 8×8 / 4096 | EDP | `task_level_4gpu_f2520` | 120 / 4 / 2520 | **4.228** | 1.837 | **7.766** | 434.4 | 64 / 8.590 GB |

The winner ranges across five replays were tight. The fine task-level winner
spanned 3.650070–3.650213 s and 1.604–1.623 MJ; the coarse task-level winner
spanned 4.216674–4.253162 s and 1.830–1.843 MJ. The two energy winners varied
by less than 0.9% in energy.

## Controlled workloads and DAGs

Both configurations contain the same number of matrix elements, use double
precision, and therefore perform the same global Cholesky problem. The
retained logical DAG provides the structural measurements below.

| Case | Global matrix | Tasks | Edges | POTRF / TRSM / SYRK / GEMM | Critical path | Exact antichain width |
|---|---:|---:|---:|---|---:|---:|
| 16×16 / 2048 | 32768² | 816 | 2040 | 16 / 120 / 120 / 560 | 46 | 120 |
| 8×8 / 4096 | 32768² | 120 | 252 | 8 / 28 / 28 / 56 | 22 | 28 |

The fine case exposes 6.8× as many tasks and a 4.29× larger exact antichain.
The equality of the high-clock monolithic results—9.764 s fine versus 9.770 s
coarse—confirms that the primary comparison holds global work approximately
constant. Differences in the independently launched plans therefore reflect
granularity, scheduling opportunity, and communication rather than a larger
matrix.

## Plan family

The unchanged Cholesky submission routine was materialized under 40 plans per
case:

| Granularity | Fine regions | Coarse regions | GPU counts tested | Meaning |
|---|---:|---:|---|---|
| monolithic | 1 | 1 | 1 | one region is inherently placed on one GPU |
| panel-coarse | 16 | 8 | 1, 2, 4 | one region per panel; multi-GPU round-robin is a communication-heavy chain control |
| structured-output-tile | 136 | 36 | 1, 2, 4 | keep all updates to an output tile together |
| task-level | 816 | 120 | 1, 2, 4 | one independently launchable region per logical task |

Each structural/GPU choice was tested at uniform 1500, 2010, 2265, and
2520 MHz. A monolithic 2/4-GPU plan is not representable because one region has
exactly one placement; the other three granularities cover all requested GPU
counts. All 80 quotient region DAGs are acyclic.

## Multi-GPU scaling

The task-level high-clock endpoint shows where the additional DAG parallelism
is useful:

| Case | 1 GPU | 2 GPUs | 1→2 speedup | 4 GPUs | 1→4 speedup |
|---|---:|---:|---:|---:|---:|
| 16×16 / 2048 | 10.801 s | 6.013 s | 1.80× | 3.650 s | **2.96×** |
| 8×8 / 4096 | 9.990 s | 6.054 s | 1.65× | 4.228 s | **2.36×** |

At two GPUs the fine task-level plan is only 0.69% faster than the coarse
one. At four GPUs it is 13.67% faster. The structured four-GPU difference is
larger: 3.747 s versus 4.798 s, so the fine case uses 21.91% less time.

This improvement occurs despite more data movement. The fine four-GPU
task-level plan performs 316 runtime coherence copies totaling 10.603 GB; the
coarse plan performs 64 totaling 8.590 GB. CUDASTF logical data remains the
authority for these copies. Static region-edge cut counts are conservative,
so the result CSV retains both planned cuts/bytes and actual materialized
deferred copies/bytes.

Panel round-robin is the negative control. Its region DAG width is one, so
moving successive panels between devices adds communication without overlap.
For example, fine panel-coarse at 2010 MHz changes from 12.221 s / 1.105 MJ on
one GPU to 13.237 s / 2.075 MJ on two GPUs. GPU count alone does not create
parallelism.

## Uniform-frequency energy result

The table reports the lowest measured energy among granularities for each
case/GPU/frequency cell. All entries are real whole-participating-GPU replay
energy in MJ, not model predictions.

| Case | GPUs | 1500 MHz | 2010 MHz | 2265 MHz | 2520 MHz | Row minimum |
|---|---:|---:|---:|---:|---:|---|
| 16×16 / 2048 | 1 | 1.336 | **1.105** | 1.122 | 1.221 | panel, 2010 |
| 16×16 / 2048 | 2 | 1.567 | **1.288** | 1.295 | 1.394 | structured, 2010 |
| 16×16 / 2048 | 4 | 1.831 | **1.497** | 1.506 | 1.620 | task, 2010 |
| 8×8 / 4096 | 1 | 1.365 | **1.133** | 1.146 | 1.256 | panel, 2010 |
| 8×8 / 4096 | 2 | 1.605 | **1.323** | 1.340 | 1.443 | task, 2010 |
| 8×8 / 4096 | 4 | 2.086 | 1.719 | **1.704** | 1.837 | task, 2265 |

Relative to each case's one-GPU minimum, the best two-GPU configuration uses
16.58% more energy for fine tiles and 16.72% more for coarse tiles. The best
four-GPU configuration uses 35.53% and 50.30% more, respectively. Average
summed GPU power rises from 90.4 to 331.3 W in the fine case and from 92.8 to
367.5 W in the coarse case. The speedups are useful for latency and EDP, but
not sufficient to overcome that power increase for energy alone.

The 1500 MHz point is not energy-optimal even on one GPU: extending execution
from about 12.22 to 16.3 seconds costs more whole-GPU energy than it saves in
dynamic power. Conversely, maximum clock minimizes EDP, because the extra
energy is more than offset by the shorter makespan.

## Measurement protocol and audit

The content-verified P2P audit was rerun first. Every one of the 12 directed
GPU pairs copied a distinct 8 MiB pattern with peer access enabled, CUDA
success, and zero mismatches. The main experiment therefore used the explicit
`DIRECT_P2P` transport path.

Each plan was materialized once, launched once as a warm-up/first-use sample,
and replayed five times with the same region graphExec handles. Each energy
sample spans one complete 32768² factorization and sums NVML total-energy
deltas over exactly the GPUs named by the plan. Replay timing includes region
launching, computation, CUDASTF coherence copies, dependencies, waits, and
idle gaps; materialization is recorded separately rather than folded into
replay EDP.

The final mechanical audit reports:

- 80/80 plan rows and 400 replay samples;
- 160/160 verification/measurement modes with `status=PASS`;
- maximum sampled scaled residual `1.6263032587282567e-19`;
- `DIRECT_P2P` for every plan;
- the requested clock recorded once per participating GPU, with zero replay
  DVFS transitions because every plan uses one uniform frequency;
- `graph_exec_reused=true` and `clocks_reset=true` for every plan;
- no residual process, and all four GPUs returned to their normal 2520 MHz
  maximum-clock state after the job.

Materialization is visible but small compared with replay time. It is
230.3 ms for the 816-region fine latency winner and 106.8 ms for the 120-region
coarse latency winner. Their first-use totals are 3.921 and 4.312 s,
respectively.

### Clock readback qualification

All `nvmlDeviceSetGpuLockedClocks(device, f, f)` calls returned success, and
the runtime transition records contain the requested target on every
participating GPU. The replay curves respond strongly and monotonically to
the requested frequency: for example, fine task-level/four-GPU time falls
from 5.977 s at 1500 MHz to 3.650 s at 2520 MHz.

The immediate `nvmlDeviceGetClockInfo` performed directly after the set call,
before useful work is launched, still returned the previous 2520 MHz current
clock for all 60 sub-maximum plans. Only the 20 maximum-clock plans had an
immediate exact match. This field is therefore retained in the result CSV as
`immediate_observed_clock_*` but is not presented as under-load telemetry.
The experiment demonstrates distinct successful frequency requests and their
measured response; it does not claim per-sample under-load clock traces.

## Execution note: 4096-tile TRSM capture

A single 4096×4096 `cublasDtrsm` child capture returned
`cudaErrorNotSupported` on this CUDA/cuBLAS stack. A focused capture probe
showed that 2048×4096 row blocks capture successfully. The validation path now
splits the rows of a 4096-tile TRSM into two independent 2048-row cuBLAS calls
inside the same logical TRSM task. Right-side TRSM rows are mathematically
independent, so this does not change the logical DAG, task count, region plan,
or application submission structure. The coarse plans all passed numerical
verification.

The application also skips per-region DOT emission for this scaling sweep and
allocates the 8 GiB host factor copy only during verification. Logical-DAG,
region, copy, launch, and correctness metadata remain enabled.

## Isolation and contamination handling

The direct run began while Uranus was idle. Case A and the first clean Case B
points completed before another user's four Slurm jobs started at
2026-08-24 10:35:57 node time. Four modes that overlapped that boundary were
moved, without deletion, to `same_size/contaminated_20260824T103557/` and are
excluded from every result above.

The resumable completion was submitted as Slurm job `254933` with all four
L40S GPUs and `--exclusive`. Slurm allocated the full node from 12:38:36 to
13:44:41; the job completed with `ExitCode=0:0`, empty stderr, and final
`status=PASS`. It skipped confirmed-clean modes and reran every quarantined or
missing mode. No contaminated row enters `cholesky_same_size_results.csv`.

## Artifacts

- `cholesky_same_size_results.csv`: canonical 80-plan measured table;
- `same_size/winners.csv`: time/energy/EDP winners;
- `same_size/granularity_gpu_summary.csv`: best frequency within each
  workload/granularity/GPU group;
- `same_size/plans/`: 80 CSV/JSON plans plus DAG and candidate summaries;
- `same_size/p2p_audit/`: content-verified all-pair P2P evidence;
- `same_size/end_to_end/`: raw verification and five-replay evidence;
- `same_size/audit.txt`: mechanical completeness result;
- `same_size/slurm-254933.{stdout,stderr}.log`: exclusive completion logs.

The implementation adds no optimizer, learned model, DEFT prediction,
Mustard integration, or new scheduling heuristic.

## Exact Uranus reproduction commands

```bash
ssh minerva
ssh uranus
cd /data/users/chjing/cccl-cudastf-region-spike-d10a88a
source ~/.bashrc
conda activate cuda-env

bash research_spikes/cholesky_phase3b/scripts/build.sh \
  research_spikes/cholesky_phase3b/build-minerva

bash research_spikes/cholesky_phase3b/scripts/audit_uranus_p2p.sh \
  research_spikes/cholesky_phase3b/build-minerva \
  research_spikes/cholesky_phase3b/same_size/p2p_audit

python3 research_spikes/cholesky_phase3b/scripts/generate_same_size_plans.py \
  --output-dir research_spikes/cholesky_phase3b/same_size/plans \
  --frequencies 1500,2010,2265,2520

sbatch research_spikes/cholesky_phase3b/scripts/uranus_same_size_scaling.sbatch
```

After completion:

```bash
cd research_spikes/cholesky_phase3b
python3 scripts/analyze_same_size_results.py \
  --results-dir same_size/end_to_end \
  --candidate-summary same_size/plans/candidate_summary.csv \
  --output cholesky_same_size_results.csv
python3 scripts/summarize_same_size_results.py \
  --results cholesky_same_size_results.csv \
  --output same_size/winners.csv
python3 scripts/summarize_same_size_groups.py \
  --results cholesky_same_size_results.csv \
  --output same_size/granularity_gpu_summary.csv
python3 scripts/audit_same_size_results.py \
  --results cholesky_same_size_results.csv
```
