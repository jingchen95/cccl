# LU/QR DVFS task-type screening on Uranus L40S

Date: 2026-09-04  
Status: **COMPLETE**  
CCCL checkpoint: `c6b17c093e5afab191ff05feb9bc3251cda8fc25`  
Recommendation: **NEITHER — MOVE TO A MORE HETEROGENEOUS WORKLOAD**

## Result

Neither tiled LU nor tiled QR exposes DVFS diversity clearly stronger than the
existing tiled Cholesky result at tile size 1024. LU is especially uniform:
GETRF, TRSM, and GEMM all minimize measured task energy at 2010 MHz and EDP at
2520 MHz. QR has one adjacent-step energy distinction—GEQRF at 2265 MHz versus
ORMQR at 2010 MHz—but both minimize EDP at 2520 MHz and their 210-to-2520 MHz
speedups differ by only 1.3% relative.

The requested early-stop rule therefore applies. No complete LU or QR DAG was
ported into CUDASTF, and no optimizer or learned model was implemented.

| Benchmark | Classification | Reason |
|---|---|---|
| LU | **WEAK / NOT USEFUL** | All three task types select the same energy and EDP clocks; normalized speedups span only 11.13–11.98×. |
| QR | **WEAK / NOT USEFUL** | Energy optima differ by one supported clock step, but EDP optima coincide and speedups are 11.38× and 11.53×. This is not stronger than Cholesky. |

The full machine-readable curves are in `lu_task_frequency.csv` and
`qr_task_frequency.csv`. Compact log-scale visualizations are in
`lu_dvfs_curves.svg` and `qr_dvfs_curves.svg`.

## Existing CUDASTF benchmark audit

A case-insensitive search of the current checkout's `cudax/`, `examples/`, and
`benchmarks/` trees for tiled LU/QR and the `getrf`, `geqrf`, and `ormqr`
symbols found no suitable CUDASTF LU or QR example or benchmark. The same
search finds the existing CUDASTF tiled Cholesky and POTRI sources, including
`cudax/examples/stf/linear_algebra/07-cholesky.cu`, which confirms that the
search covered the expected linear-algebra location.

Following the fallback requested for this study, the implementation is a
standalone task-type profiler rather than a new tiled DAG:

| Benchmark task type | Real primitive | Role represented |
|---|---|---|
| `LU_GETRF` | `cusolverDnDgetrf` | panel factorization |
| `LU_TRSM` | `cublasDtrsm` | triangular solve |
| `LU_GEMM` | `cublasDgemm` | trailing update |
| `QR_GEQRF` | `cusolverDnDgeqrf` | panel factorization |
| `QR_ORMQR` | `cusolverDnDormqr`, left/transposed | reflector application/update |

These are the actual library calls measured; task behavior was not inferred
from names or represented by synthetic kernels.

## Graph-capture and tile-size screening

The capture smoke test captures one real primitive into a CUDA child graph,
adds that child to a parent graph, instantiates the parent, launches it, and
synchronizes it. This mirrors the child-graph compatibility needed by the
experimental planned-region path without claiming that a full LU/QR DAG was
integrated.

| Task | tile 1024 | tile 2048 |
|---|---|---|
| LU GETRF | PASS | PASS |
| LU TRSM | PASS | UNSUPPORTED at `cudaGraphAddChildGraphNode` |
| LU GEMM | PASS | PASS |
| QR GEQRF | PASS | PASS |
| QR ORMQR | PASS | PASS |

Tile 1024 was retained because all five tasks capture, instantiate, and launch
there. At 2520 MHz the measured medians range from 1.522 ms (LU TRSM) to
10.876 ms (QR GEQRF), which gives stable millisecond-scale samples without the
2048 LU-TRSM child-graph limitation. The authoritative capture matrix and raw
logs are under `results/capture/`. An initial precheck made without the CUDA
runtime library path is retained only under
`results/discarded_missing_ld_library_path/` and is excluded from all results.
The early high-clock prescreen predating explicit solver `devInfo` validation
is likewise retained under `results/discarded_pre_devinfo_validation/` and is
not used; the reported full sweep was rerun after that validation was added.

## Measurement protocol

Uranus has four NVIDIA L40S GPUs, driver 595.71.05; the profiler was built with
CUDA 12.4.131. GPUs 0 and 1 were occupied by the user's VLLM workload. The
study used physically idle GPUs 2 and 3 only:

| Physical GPU | PCI bus ID | UUID |
|---:|---|---|
| 2 | `0000:CA:00.0` | `GPU-486e3468-ebed-0ab2-d394-075b52e54509` |
| 3 | `0000:E1:00.0` | `GPU-cf1b5b7d-8763-6525-9981-6475b78f93ef` |

The run was direct rather than inside an exclusive Slurm allocation because
the submitted debug jobs could not be scheduled around the existing
allocation. Process checks before and after the sweep showed no compute
process on GPUs 2 or 3. Each worker exposed one physical GPU as CUDA device 0,
and CUDA-to-NVML identity was resolved by PCI bus ID rather than assuming that
CUDA and NVML indices matched. Energy is the selected GPU's NVML total-energy
delta; no other GPU is included.

For every one of 5 task types × 10 clocks, the retained protocol is:

- clocks 210, 465, 720, 975, 1230, 1500, 1755, 2010, 2265, and 2520 MHz;
- 5 warm-up executions;
- 25 CUDA-event latency samples;
- 5 energy batches, adaptively sized to approximately 500 ms;
- median latency and median energy per operation;
- EDP = median task energy × median task latency;
- NVML graphics-clock polling every 2 ms while the batch is in flight;
- `devInfo == 0` checked outside the measured interval for GETRF, GEQRF, and
  ORMQR; and
- locked clocks reset on normal and error paths.

All 50 points completed, all 50 observed-clock minima and maxima exactly match
the request, every stdout log reports PASS, and all stderr logs are empty.
The two devices were also crossed at 2010 MHz: every task was rerun on the
opposite L40S. The maximum latency difference was 0.108% and maximum energy
difference was 1.012%, supporting use of the sharded two-GPU sweep. The
mechanical audit is in `results/audit.txt`, and the device comparison is in
`results/device_spotcheck_2010/summary.csv`.

## LU frequency curves

Each cell is `latency ms / energy mJ / EDP mJ·ms`.

| MHz | GETRF | TRSM | GEMM |
|---:|---:|---:|---:|
| 210 | 50.177 / 3023.6 / 151715 | 17.740 / 1051.6 / 18654 | 22.855 / 1380.4 / 31549 |
| 465 | 22.831 / 1470.4 / 33571 | 8.041 / 509.7 / 4099 | 10.323 / 667.0 / 6885 |
| 720 | 14.862 / 997.3 / 14822 | 5.214 / 356.5 / 1859 | 6.668 / 459.4 / 3064 |
| 975 | 11.110 / 779.7 / 8663 | 3.866 / 275.7 / 1066 | 4.925 / 357.2 / 1759 |
| 1230 | 8.915 / 659.6 / 5880 | 3.079 / 232.4 / 716 | 3.906 / 297.7 / 1163 |
| 1500 | 7.427 / 573.1 / 4256 | 2.538 / 200.9 / 510 | 3.203 / 259.3 / 831 |
| 1755 | 6.400 / 518.0 / 3315 | 2.175 / 181.1 / 394 | 2.738 / 233.2 / 639 |
| 2010 | 5.609 / **476.7** / 2674 | 1.904 / **165.7** / 315 | 2.391 / **214.3** / 512 |
| 2265 | 4.999 / 492.0 / 2459 | 1.699 / 166.5 / 283 | 2.123 / 222.5 / 472 |
| 2520 | 4.507 / 526.8 / **2374** | 1.522 / 181.8 / **277** | 1.908 / 237.7 / **453** |

| Task | Min-energy clock | Min-EDP clock | 210→2520 speedup | Energy penalty below optimum | Energy penalty above optimum |
|---|---:|---:|---:|---:|---:|
| GETRF | 2010 | 2520 | 11.13× | +8.66% at 1755 | +3.20% at 2265 |
| TRSM | 2010 | 2520 | 11.66× | +9.28% at 1755 | +0.49% at 2265 |
| GEMM | 2010 | 2520 | 11.98× | +8.83% at 1755 | +3.80% at 2265 |

All LU tasks have the same optimum choices. TRSM has the flattest upper side
of the energy basin, but its 0.49% penalty at 2265 MHz is a sensitivity
difference, not a distinct optimum or a useful opposing DVFS preference.

## QR frequency curves

Each cell is `latency ms / energy mJ / EDP mJ·ms`.

| MHz | GEQRF | ORMQR |
|---:|---:|---:|
| 210 | 123.725 / 7237.2 / 895421 | 51.584 / 3017.6 / 155660 |
| 465 | 56.277 / 3462.1 / 194837 | 23.430 / 1463.7 / 34294 |
| 720 | 36.633 / 2340.9 / 85754 | 15.210 / 1020.7 / 15526 |
| 975 | 27.280 / 1783.1 / 48642 | 11.310 / 794.7 / 8988 |
| 1230 | 21.811 / 1536.7 / 33517 | 9.018 / 664.1 / 5989 |
| 1500 | 18.045 / 1301.6 / 23487 | 7.453 / 575.6 / 4290 |
| 1755 | 15.505 / 1153.6 / 17887 | 6.391 / 516.4 / 3300 |
| 2010 | 13.579 / 1062.0 / 14421 | 5.592 / **476.6** / 2665 |
| 2265 | 12.082 / **1048.7** / 12671 | 4.971 / 490.0 / 2436 |
| 2520 | 10.876 / 1129.5 / **12284** | 4.475 / 524.8 / **2348** |

| Task | Min-energy clock | Min-EDP clock | 210→2520 speedup | Energy penalty below optimum | Energy penalty above optimum |
|---|---:|---:|---:|---:|---:|
| GEQRF | 2265 | 2520 | 11.38× | +1.27% at 2010 | +7.71% at 2520 |
| ORMQR | 2010 | 2520 | 11.53× | +8.35% at 1755 | +2.81% at 2265 |

QR therefore has modest energy-basin diversity: GEQRF favors one clock step
higher. It does not provide the sought contrast in performance sensitivity;
the complete low-to-high curves and speedups are nearly parallel.

## Comparison with Cholesky and interpretation limits

The existing Uranus/Phase-3B Cholesky tile-1024 optima were:

| Cholesky task | Min-energy clock | Min-EDP clock | 210→2520 speedup |
|---|---:|---:|---:|
| GEMM | 2010 | 2520 | 11.97× |
| POTRF | 2265 | 2265 | 11.92× |
| SYRK | 2265 | 2520 | 11.96× |
| TRSM | 2010 | 2520 | 11.77× |

LU is less diverse than this baseline. QR reproduces the same adjacent
2010/2265-MHz energy split but does not strengthen it, and both QR tasks still
choose 2520 MHz for EDP.

Nsight Compute is not installed on Uranus (`ncu: command not found`), so the
optional achieved-FLOP, memory-throughput, and SM-utilization counters could
not be collected. Consequently this report does **not** label any task
compute-bound or memory-bound. The primary measured evidence—the full
time/energy/EDP curves—does not show the contrasting frequency sensitivities
needed to justify a full integration.

## Implementation and retained artifacts

The patch is isolated to `research_spikes/lu_qr_dvfs_screening/`:

- `src/task_profiler.cu`: real cuBLAS/cuSOLVER task profiler with CUDA-event
  timing, NVML energy/clock measurement, PCI-bus device mapping, and RAII
  clock reset;
- `test/graph_capture_smoke.cu`: child-graph capture/instantiate/launch test;
- `scripts/run_profiles.sh`: warm-up, adaptive batching, clock reset, and the
  50-point sweep;
- `scripts/analyze_profiles.py`: medians, EDP, optima, speedups, and neighboring
  energy sensitivity;
- `scripts/audit_results.py`: completeness, clock, capture, log, and
  cross-device checks; and
- `scripts/plot_profiles.py`: dependency-free SVG curve renderer.

Raw measurements and logs are retained under `results/full/`. The required
aggregate CSVs contain 30 LU rows and 20 QR rows, one per task/frequency point,
including sample counts, dispersion, observed clocks, batch sizes, UUID/PCI
identity, and measurement methods.

## Reproduction on Uranus

From the login environment, copy or pull this checkout to Uranus, then:

```bash
ssh -J minerva uranus
cd /data/users/chjing/cccl-cudastf-region-spike-d10a88a
source /data/users/chjing/miniforge3/etc/profile.d/conda.sh
conda activate cuda-env

bash research_spikes/lu_qr_dvfs_screening/scripts/build.sh

# Use only GPUs confirmed idle. This run used physical GPUs 2 and 3.
export SCREEN_PHYSICAL_GPUS=2,3
bash research_spikes/lu_qr_dvfs_screening/scripts/run_profiles.sh \
  full \
  research_spikes/lu_qr_dvfs_screening/results/full \
  1024

python3 research_spikes/lu_qr_dvfs_screening/scripts/audit_results.py
python3 research_spikes/lu_qr_dvfs_screening/scripts/plot_profiles.py
```

For an exclusive Slurm rerun when resources are available:

```bash
cd /data/users/chjing/cccl-cudastf-region-spike-d10a88a
sbatch research_spikes/lu_qr_dvfs_screening/scripts/uranus_screening.sbatch
```

The profiler needs passwordless permission for NVML locked-clock operations;
the Uranus `sudo` setup supplied that permission. Clocks are reset by both the
profiler and the runner's exit trap.

## Final recommendation

**NEITHER — MOVE TO A MORE HETEROGENEOUS WORKLOAD.**

The one-step QR energy distinction is real but no stronger than Cholesky and
is paired with almost identical frequency scaling. It is not sufficient
scientific justification for spending the next phase on complete LU/QR
CUDASTF DAG integration.
