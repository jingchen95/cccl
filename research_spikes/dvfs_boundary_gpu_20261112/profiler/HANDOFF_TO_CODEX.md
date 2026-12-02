# Operator profiler for the phase-boundary experiment: handoff to Codex

Date: 2026-11-12. Task: `research_spikes/CLAUDE_BOUNDARY_PROFILER_TASK_20261112.txt`.

**Status: `CPU_IMPLEMENTATION_COMPILED_SM80_NOT_GPU_VALIDATED`.**

**What was not done.** The application was never run, no GPU was used and no job was submitted. Nothing was written
outside `dvfs_boundary_gpu_20261112/profiler/` and four new private Lille front-end directories. The following are
unchanged: `executor/`, `model/`, `analysis/`, the old CPU study, the Blackwell directories, the shared simulator and
drivers, CRITERIA and the paper.

## Delivered

| Path | Content |
|---|---|
| `src/operator_profiler.cu` (sha f4d08d22…) | Standalone CUDA / cuBLAS / cuSPARSE / NVML profiler; no CUDASTF. |
| `src/build_sm80.sh` (c3349d0f…) | Compile only. Compiles the source sha into the binary; records `-M` dependencies, nvcc version, nvcc's real host compiler (from `--dryrun`), ELF list and NEEDED / RUNPATH. |
| `tools/reference_ops.py` | Independent single-operator row-major reference and dump comparator. |
| `tools/parse_profile.py` | Integrity gate and exporter for a raw run. |
| `tools/budget.py`, `tools/budget_*.txt` | Budget composition. |
| `tests/test_profiler.py`, `tests/fixtures.py` | 40 CPU tests on SYNTHETIC fixtures that reproduce the binary's exact file formats; last log in `tests/last_run_20261112.log`. |
| `INTERFACE.md` | CLI, procedure, output schema, units and the per-op rule. |
| `upstream/` + `UPSTREAM_SOURCES.sha256` | Read-only copies, with hashes, of the executor's `phase_boundary.cu` (7e221c1d…), `reference.py` (aeec63e9…) and `INTERFACE.md`; hashes of `PROTOCOL_DRAFT.md` and `calibration_requirements.json`. |
| `NEW_SOURCES.json` | Hashes of every file in this directory. |
| `build_evidence/` | sm_80 build receipt and the returned build files. |

## Implementation identity (task items 1–3)

**Operators.** One counted op is one real call, identical to the executor's task body:

| Operator | Call |
|---|---|
| `spmm` | cuSPARSE CSR int32 base 0, ROW-order dense ld=F, `NON_TRANSPOSE` twice, `ALG_DEFAULT`, alpha 1, beta 0, FP32. Descriptors and `cusparseSetStream` per call; workspace from the actual `bufferSize` query. |
| `gemm` | `cublasSgemm(N, N, F, N, F, W, F, X, F, Y, F)` computing row-major Y = X W, with `CUBLAS_PEDANTIC_MATH` and `cublasSetStream` per call. |
| `init` | The executor's `initialize_input<<<ceil(N*F/256), 256>>>`. |

**Generators.** `initialize_graph`, `initialize_weights`, `initialize_input` and `harmonic` are copied verbatim, and a
test compares their text with the executor's. The build uses `--fmad=false`. Each operator has its own input and output
buffers; nothing is cancelled, skipped or reused.

**Identity checking.** `identity.txt` records the call / math / layout / shape / initializer identity, the executor
source sha, the profiler source sha (compiled in), the PCI bus and the NVML UUID. CUDA PCI ids are mapped to NVML. The
parser requires these strings exactly; a test checks that the binary's literals equal them.

**Frequencies.**

- Default: the 63-point grid 480–1410 MHz in 15 MHz steps; an explicit list is also accepted.
- Unsupported requests are recorded as `UNSUPPORTED_FREQUENCY` and are never rounded or measured.
- `--unlocked` is a separately named point. No end-of-window clock stands in for it.
- No old energy_scale or curve factor is used anywhere.

**Per unit (operator × point).** Outside every window: lock (or reset) the clock, apply the declared settle wait, run
the warm-up. Then a doubling pilot fixes ops = ceil(target / pilot per-op). Then W measured windows run with that fixed
op count. Defaults: target 2.5 s, W = 3, pilot 300 ms, minimum window 1 s; all are configurable on the CLI.

**Schedule.** The order of all units is a splitmix64 shuffle seeded by `--seed`. It is written to `schedule.csv` before
collection. The parser recomputes it and STOPs on any difference. Nothing is reordered or removed by energy.

**Recorded measurements.**

- CUDA-event operator time, host window and raw NVML energy counter at both ends (a decreasing counter is a FAIL);
- temperatures and throttle reasons;
- the actual SpMM workspace query and memory total / free;
- CUDA runtime / driver, cuBLAS, cuSPARSE, NVML and driver versions;
- supported memory and graphics clocks.

**Per-op normalisation.** Declared in `execution.txt`: `per_op_ms = event / ops`; `per_op_mj = window energy / ops`,
whole card.

**Clock samples (item 4).** Graphics and SM clocks are sampled every 10 ms, only in measured windows, from a pre-created
thread with bounded storage. The parser reports the fraction of samples within ±15 MHz of the request; this is not a
PASS. No wait is hidden inside a window.

## Numerical check (item 5)

**Reference design.** `reference_ops.py` takes the data from the executor's `reference.py` (hash enforced) but
implements the single-operator row-major mathematics independently. Its spmm-then-gemm composition equals the executor's
chain reference exactly.

**Comparison of a `--verify-only` dump:**

- identity metadata;
- sizes;
- finite, nonzero output;
- spmm / gemm within 2e-5 × reference RMS (the executor's gate);
- init bit-exact in FP32. Double rounding is innocuous for these operations, so an exact match is expected; a GPU
  mismatch would be evidence to report.

**Negative controls.** Each must STOP or FAIL, and does:

| Group | Controls |
|---|---|
| Identity | column-major layout; the old screen's GEMM (m,n,k)=(N,F,F); default math mode; another SpMM algorithm; another shape; another profiler source |
| Schedule and coverage | schedule not from the seed; a scheduled unit without a record; a snapped request; a supported clock reported unsupported |
| Windows | duplicate / missing measured window number; non-finite value; wrong unit header (`energy_j`); counter going backwards; differing op counts; per-op not window / ops; an op count not fixed from the pilot; a pilot continuing past `pilot_ms`; a short window labelled MEASURED |
| Evidence | clock-sample count mismatch; all-zero outputs; overwriting an export |
| Reference | transposed W; the old column-major reinterpretation; transposed A; a skipped operator (output = input); a 1-ulp init change; wrong size; wrong operand-order identity |

**Accepted paths:**

- missing grid points are exported as `MISSING`, never filled;
- capped short windows are exported as `SHORT_WINDOW`, not as valid points;
- unsupported points are exported as such;
- `unlocked` is exported separately.

The export is a new directory, bound to raw-file hashes and identities. `model_loadable` is always false; nothing
updates the platform or the model.

## Build (item 6)

`build_evidence/sm80_final/RECEIPT.json`:

| Field | Value |
|---|---|
| Private directory | `lille:/home/jchen/g5k/operator_profiler_20261112_d117f46bc10b` |
| Toolkit | `module load cuda-toolkit/12.9.1`, nvcc 12.9.86 |
| Host compiler (from nvcc's `--dryrun`) | Guix gcc 13.3.0, not `/usr/bin/g++` 14.2 |
| Architecture | sm_80 (two sm_80 cubins) |
| Warnings | none |
| Include dependencies | 382, hashed |
| Binary sha256 | `e5812bf76ad437cb1f6bbf50b92702898b292ad84fbf5c6dc0022833a5c293f5` |
| Source sha256 | f4d08d22…, identical locally, remotely and compiled in |

**Runtime libraries.** RUNPATH points into `/gnu/store` (glibc 2.41, gcc-13.3 lib). cuBLAS, cuSPARSE and NVML are
resolved at run time, so the node must provide them, as for the executor.

**Earlier private directories.** None is read by any job.

| Suffix | Outcome |
|---|---|
| `…bc52102cd28d` | Compile error (macro shadowing); fixed. |
| `…f4d08d220d91` | Same source, earlier build script. |
| `…73e3c3116a22` | Recorded the host compiler wrongly; superseded, evidence kept in `build_evidence/sm80_superseded_wrong_host_record/`. |

## Budget (`tools/budget.py`; composition, not walltime)

**Units.** 63 points × 3 operators = 189 units (192 with `--unlocked`); 567 measured windows.

**Per unit:**

- one lock call, plus the 100 ms settle outside the windows;
- 3 warm-up calls;
- a pilot that totals at most about twice its last window (≥ 300 ms);
- 3 × ceil(2500 / t) calls, where t is the per-op time.

**Totals.** For t between 0.5 and 45 ms, a unit occupies about 8.2–8.5 s, so all units take about 26–27 min.

**Not included:**

- process start-up: about 10 GiB of allocation, generators, workspace query, NVML / CUDA initialisation;
- the tiny `--verify-only` runs;
- I/O.

t is unknown until the run.

## Still to verify on a real GPU

1. A `--verify-only` run, compared with `reference_ops.py --compare`:
   - `rows=64, nnz=4, F=8` (fast);
   - `rows=1024, nnz=16, F=256` (campaign degree and width; about a minute of CPU reference).
2. The supported-clock list on the A100 node, and whether each grid request is accepted.
3. Real ops/window, window lengths, NVML counter granularity, sample counts and clock attainment.
4. The schedule recomputation against a real `schedule.csv`. The C++ and Python splitmix64 implementations have not yet
   been cross-checked on real output; any difference STOPs the parser rather than passing silently.
5. Whether the clock locks and resets behave under `sudo-g5k` or the job's permissions. The profiler calls NVML
   directly; the runner must provide the privilege.

## Points for Codex's integration

- The profiler isolates operator cost. CUDASTF task, token and submission overhead, shared pulls and both switching
  directions remain Codex's components, as the task file states.
- The `spmm` / `gemm` inputs are the batch-reset values. Later executor steps read diffused values in the same bounded
  range; any value-dependent power difference is unmodelled and declared.
- `per_op_mj` attributes all whole-card window energy to the operator, including launch gaps; this is declared in
  `execution.txt`. How the energy is split into operator and idle shares is the calibration step's decision.
- The phase-boundary parameters were not changed: K ∈ {8, 16, 32}, dense = 2K, slack 5 / 10 %, mu 0 / 0.02. No point
  is selected or removed by expected gain.

## H100 and file state

- **H100 4259873.** Waiting at the 21:57 CET poll. The watcher continues and only fetches. No resubmission or queue
  change was made.
- **File state.** No process reads `profiler/`. Writing in this block is stopped.
