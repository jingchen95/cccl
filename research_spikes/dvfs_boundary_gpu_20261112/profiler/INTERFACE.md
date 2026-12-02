# Operator profiler: interface and output schema

Status: **compiled for sm_80 on a private Lille front end, never run.** No GPU numerical, timing or energy evidence exists.

The profiler measures the boundary executor's three per-batch operators at static, locked clocks. Source:
`src/operator_profiler.cu`. Its copied executor code is pinned to the executor source (sha256 7e221c1d…),
which is copied read-only into `upstream/`.

## Identity: matched to the executor, checked by `tests/test_profiler.py`

The graph, weight and input generators and the `harmonic` normaliser are the executor's code, verbatim; a test compares
the text. Only the launch stream differs: the profiler uses its own non-blocking stream.

| Operator | One counted op |
|---|---|
| `spmm` | `cusparseSetStream`; create the CSR (int32, base 0) and two row-major `CUSPARSE_ORDER_ROW` dense descriptors with ld=F; `cusparseSpMM(NON_TRANSPOSE, NON_TRANSPOSE, alpha=1, beta=0, CUDA_R_32F, CUSPARSE_SPMM_ALG_DEFAULT, queried workspace)`; destroy the descriptors. This is the executor's task body. |
| `gemm` | `cublasSetStream`; `cublasSgemm(N, N, m=F, n=N, k=F, W, ld F, X, ld F, Y, ld F)` with `CUBLAS_PEDANTIC_MATH`. This computes row-major Y = X W. |
| `init` | `initialize_input<<<ceil(N*F/256), 256>>>(buffer, N*F, batch)`. |

- **Defaults:** N = 2^21, degree 16, F = 256, batch 0. Build with `--fmad=false`, as the executor's build.
- **Buffers:** each operator has its own input and output buffers. `spmm` and `gemm` inputs are `initialize_input(batch)`.
- **Declared approximation:** later executor steps read diffused values in the same bounded range. Value-dependent
  power differences are not modelled.
- `identity.txt` writes these strings. `tools/reference_ops.IDENTITY` is the exact expectation.

## CLI

```
operator_profiler --output NEW_DIR [--gpu ORDINAL] [--rows N --nnz-per-row D --features F --batch B]
                  [--operators spmm,gemm,init] [--frequencies 480:1410:15 | a,b,c] [--unlocked] [--seed S]
                  [--windows 3] [--warmup-ops 3] [--settle-ms 100] [--clock-sample-ms 10]
                  [--target-window-ms 2500] [--pilot-ms 300] [--min-window-ms 1000] [--max-ops 1000000]
operator_profiler --output NEW_DIR --verify-only --rows 64 --nnz-per-row 4 --features 8 [--operators ...]
```

- **Default frequencies:** the declared 63-point grid, 480–1410 MHz in 15 MHz steps.
- **Unsupported requests:** a request absent from NVML's supported graphics clocks (at the current memory clock) is
  recorded as `UNSUPPORTED_FREQUENCY` and not measured. It is never rounded.
- **`--unlocked`:** adds a separately named `unlocked` point (`requested_mhz=0`, clocks reset). Its in-window samples are
  reported; no end-of-window reading stands in for its frequency.
- **`--gpu`:** a CUDA ordinal. The profiler maps the CUDA PCI bus id to an NVML handle and UUID; it never assumes the
  NVML index equals the CUDA index.
- **Output directory:** must not exist.
- **`--verify-only`:** requires rows × features ≤ 1,000,000 and takes no frequency point. It runs `warmup_ops + 1` calls per
  operator, then dumps `output_<op>.f32`. The independent check is `tools/reference_ops.py --compare DIR`.

## Measurement procedure (profile mode)

1. **Declared schedule.** Build units = points × operators (points in the given order, `unlocked` last). Shuffle them with
   a splitmix64 Fisher–Yates using `--seed`. Write `schedule.csv` before any collection. Nothing is reordered or dropped
   afterwards.
2. **Per unit, outside every window:**
   - lock the clock (`nvmlDeviceSetGpuLockedClocks(f, f)`), or reset it for `unlocked`, and record the call's return time;
   - sleep the declared `settle_ms`;
   - run one warm-up window of `warmup_ops` calls.
3. **Pilot.** Run windows of 1, 2, 4, … calls (capped at `max_ops`) until the first window reaches `pilot_ms`. Then
   ops = min(max_ops, ceil(target / last pilot per-op time)), fixed for every measured window of the unit. Pilot data
   only calibrate the op count.
4. **Measured window `w` = 0 … W−1.** In order:
   1. synchronize;
   2. read temperature and the NVML total-energy counter (mJ);
   3. start the clock sampler;
   4. record the start event, enqueue `ops` identical calls, record the end event;
   5. wait on the end event;
   6. read the energy counter;
   7. stop the sampler;
   8. read temperature and throttle reasons.

   A counter that decreases is a FAIL. A window shorter than `min_window_ms` gives the unit status `SHORT_WINDOW`,
   which is not a valid curve point; no window is added afterwards.
5. **After the measured windows.** Copy 64 indexed output values to `output_samples.csv` (evidence that the calls
   produced finite, nonzero results).

No settle wait or sleep occurs inside any window. There is no per-op switching inside a unit.

## Output files

All times are in ms, energies in mJ, clocks in MHz.

| File | Content |
|---|---|
| `command.txt` | Exact argv. |
| `execution.txt` | `status` (`EXECUTION_COMPLETE` / `FAIL`), mode, units, per-op rule. This is not a numerical or clock PASS. |
| `identity.txt` | Call / math / layout / shape / initializer identity; profiler source sha256 (compiled in); executor source sha256; PCI bus; NVML UUID. |
| `environment.txt` | Device, driver, NVML / CUDA runtime / driver / cuBLAS / cuSPARSE versions, enforced power limit, memory clock, supported memory and graphics clocks, memory total / free before and after allocation, known data bytes, queried SpMM workspace, every window parameter. |
| `schedule.csv` | `index,point,requested_mhz,operator`, the declared order. |
| `units.csv` | `unit,point,requested_mhz,operator,status,lock_return_ms,settle_ms,pilot_per_op_ms,ops_per_window,detail`. Status is `MEASURED`, `SHORT_WINDOW` or `UNSUPPORTED_FREQUENCY`. |
| `windows.csv` | `unit,point,requested_mhz,operator,role,window,ops,event_ms,host_ms,energy_start_mj,energy_end_mj,energy_mj,per_op_ms,per_op_mj,temperature_start_c,temperature_end_c,throttle_reasons_end,clock_samples`. Roles are warmup / pilot / measured; raw NVML counter values are kept. |
| `clock_samples.csv` | `unit,role,window,begin_ms,end_ms,graphics_mhz,sm_mhz`: in-window samples with query begin / end. |
| `output_samples.csv` | `unit,operator,sample,index,value`. |
| `dump.csv`, `output_<op>.f32` | `--verify-only` only. |

**Per-op normalisation:**

- `per_op_ms` = CUDA-event window / ops.
- `per_op_mj` = whole-card NVML energy over the host window / ops. All card energy during the window is attributed to
  the operator, including idle and launch gaps.

## CPU tools

| Tool | Purpose |
|---|---|
| `tools/reference_ops.py --compare DUMP_DIR` | Independent row-major single-operator reference. The data come from `upstream/reference.py` (hash checked); the mathematics are written separately. `spmm` / `gemm` must be within 2e-5 × reference RMS (the executor's tiny gate); `init` must match exactly in FP32. |
| `tools/parse_profile.py RAW_DIR --out NEW_DIR [--binary-sha] [--source-sha] [--numerical-receipt] [--expect-grid] [--expect-unlocked]` | Integrity checks (see its docstring) first, then export of `profile_table.csv` and `profile_receipt.json`. Each (operator, expected point) is `VALID` / `SHORT_WINDOW` / `UNSUPPORTED_FREQUENCY` / `MISSING`. `model_loadable` is always false. |
| `tools/budget.py` | Unit, window and pilot composition as a function of the unknown per-op time. Not a walltime. |
