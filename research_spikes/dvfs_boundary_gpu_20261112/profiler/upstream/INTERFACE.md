# Propagation–dense boundary executor preparation

Status: **source and CPU numerical-gate preparation only**. No local `nvcc`, remote build, GPU execution, calibration,
real freeze, or job submission was performed by this work block.

## Data and exact arithmetic identity

- Each batch executes `K` consecutive CSR SpMM operations followed by `M` consecutive dense products. Every operation
  writes the alternate one of exactly two activation buffers per slot. The graph, weights, task count, order, placement,
  and slot assignment are identical for all frequency policies. No sleeps, omitted work or artificial wait kernels.
- Activation is row-major `N × F` throughout. Sparse arithmetic is `Y = A X`, `CUDA_R_32F`,
  `CUSPARSE_SPMM_ALG_DEFAULT`, CSR int32 and dense row-major leading dimension `F`.
- Dense arithmetic is `Y = X W`, implemented through column-major cuBLAS as
  `(m,n,k)=(F,N,F)`, operands `W` then `X`, `lda=ldb=ldc=F`, `CUBLAS_OP_N` for both,
  FP32 storage and **`CUBLAS_PEDANTIC_MATH`**. The full SGEMM is always called.
- This differs from the old screen's `(N,F,F)` SGEMM call and flat-buffer reinterpretation. Its old GEMM curve and
  positive gains are **nominal diagnostics**, not the calibrated predictions for this new implementation. The actual
  per-kind task spans and control cost must be calibrated before selecting and freezing a real experiment.
- CSR lane zero reads the same row with coefficient `0.95`; remaining neighbors use
  `(row + lane * 8191) mod N` and total weight `0.05`, distributed as a normalized harmonic sequence. Degree one is the
  identity debugging case. Weights are a dense circulant stochastic mix of total weight `0.01` plus `0.99 I`. All declared
  NNZ and all dense arithmetic are retained. This controlled lazy diffusion preserves detectable nontrivial changes
  through deep chains; these coefficients were changed to make omitted-task negative controls detectable, not to tune gain.
- Each batch starts inside the window from
  `0.01*(1+batch/64) + 0.002*((flat_index*17+11+batch*7919) mod 251)/251`, evaluated in FP32. The build explicitly disables
  FMA contraction in the generator; library arithmetic retains its own implementation. Long-chain outputs remain finite,
  nonzero and distinguishable by batch. This is a controlled mechanism workload, not a standard SGC application.

## Plan and execution contract

Exact CSV header:

```
task_id,kind,batch,step,slot,gpu,lane,region_id,frequency_mhz,rows,nnz,features
```

`task_id = batch*(K+M)+step`; steps cover `0..K+M-1`, first `K` kinds are `spmm`, remaining `gemm`.
The GPU is fixed at `batch % gpus`; lane is zero. A batch has one immutable global slot and one region per phase.
Each GPU's batches must be completely submitted in increasing batch order. A region cannot span batches, phases or
frequencies. Shapes match CLI, each GPU appears, and distinct slots per GPU cannot exceed `--slots-per-gpu`.
The root exporter uses global slot `gpu*2+(batch//gpus)%2`; storage is keyed by `(gpu,slot)`.

Every compute/init/prologue task takes a per-GPU ordering token **read-write**, serializing work on that GPU even across
different slots. Real data reads/writes also enforce ping-pong and slot reuse. Different GPUs have independent tokens.
There are no green contexts or daemon mode. Changing frequency creates a dependent host task that drains the GPU,
calls NVML synchronously, logs the return/observed clock and then releases subsequent tasks. No hidden per-switch
settling sleep is added. Initial clocks and the declared 100ms initial wait occur before the window.

The process allocates local immutable graph/weight storage on each GPU. Every replay has an explicit peer-copy prologue
from GPU0 to the other GPUs, inside the window, on their own serial lane. This deliberate path is the same with trace on
and off, but is not assumed equal to the older CUDASTF-managed shared-data path; calibrate its actual span.

NVML mapping resolves CUDA PCI bus IDs to handles and records UUIDs; it never assumes NVML device index equals CUDA
visible index. Clocks touched by the process are reset on normal completion; an RAII fallback attempts reset on C++
exceptions. SIGKILL/node loss cannot run cleanup; the allocation runner still needs its own final cleanup/status gate.
Failure while reading an existing output directory does not overwrite the old evidence. Outputs require a new directory.

## Memory, windows and outputs

Memory preflight uses actual `cudaMemGetInfo`, exact two-buffer data and graph/weights, a 3GiB reserve, and then each
GPU's own `cusparseSpMM_bufferSize` result before per-slot workspace allocation. The query, workspace, slots and UUIDs
are recorded in `memory.csv`. These are source-level checks until an actual node runs them.

Preparation, library handles/buffers, context registration, events, sampler thread/storage, initial clocks and waits are
outside the window. The window includes shared pulls, every batch init, task submission, kernels, synchronous clock
control, finalization and completion synchronization. Counter endpoints cover every allocated GPU. Warm-ups are logged
explicitly, then excluded by analysis. Verification copies/reductions are verification-only work; their windows are not
formal timing. Post-window file I/O/readback is excluded.

- `raw_runs.csv`: exact iteration and warm-up flag, wall time, total/per-GPU mJ, executed switch count, end clock.
- `switches.csv`: iteration, GPU/task, from/to, observed return clock, host begin/end and call duration.
- `task_trace.csv`: event spans for compute, init and pull; events are created before counters.
- `trace_origins.csv`: host-time bracket around each pre-window GPU base event, relative to window start. This records
  synchronization uncertainty rather than claiming exact host/GPU clock alignment.
- `clock_samples.csv`: in-window samples at default 10ms intervals, with query begin/end timestamps. Thread and bounded
  vector capacity exist before counters; overflow/query failure is FAIL. Same sampling applies to every policy. `0`
  disables sampling only for explicitly separate diagnostics; missing coverage never establishes clock residency.
- `verification.csv`, `samples.csv`: fixed-tree moments, min/max and 64 indexed values for **every** batch after its last
  task. Fixed block/grid reduction plus host-ordered accumulation avoids cross-block atomic nondeterminism. No full-size
  per-batch output allocation: only small reduction/sample arrays. Tiny `--dump-full` snapshots are allowed only for at
  most 1,000,000 total output floats and are read back outside the window.
- `execution.txt`: status is `EXECUTION_COMPLETE`, **not numerical PASS**. The independent comparison gate is separate.
  Shape, math mode, task ordering, trace/sampling flags and recurrence boundaries are recorded. Binary/plan/source hashes
  still need an external strict runner contract.

The clock sampler and post-call observations do not by themselves establish the requested clock throughout a phase.
Coverage and clock lag must be analyzed, and missing/late application reported. No policy or outcome is filtered by
predicted energy gain, model MAPE or a safety margin inside the driver.

## Build and tiny reference usage (not executed here)

```
bash build_sm80.sh /absolute/cccl /absolute/NEW_BUILD
/absolute/NEW_BUILD/phase_boundary --plan /absolute/tiny_k2_m4_g2.csv \
  --output /absolute/NEW_TINY_OUTPUT --rows 64 --nnz-per-row 4 --features 8 \
  --batches 8 --gpus 2 --slots-per-gpu 2 --propagation-steps 2 --dense-steps 4 \
  --warmup 1 --repeats 2 --verify --dump-full --no-clocks --clock-sample-ms 0
python3 reference.py --compare /absolute/NEW_TINY_OUTPUT --output /absolute/NEW_REFERENCE_RECEIPT.json
```

Tiny reference accumulates actual row-major mathematics in float64 from the generated FP32 coefficients/input. It checks
every value at `2e-5 × reference RMS`, verifies metadata, complete iteration/batch coverage, moments/output agreement,
finite/nonzero output and distinguishable batches. This supports tiny full-field accuracy only. Campaign-size moments
and samples across policies/replays support consistency, not an independent full-size accuracy claim.

CPU validation: `python3 -B -m unittest -v test_reference.py`; `bash -n build_sm80.sh`. The explicit deep-chain negative
control requires omission of either the last SpMM or last GEMM at `N=64,d=4,F=8,K=32,M=64` to exceed the same tolerance.

Remaining gates: actual sm80 compilation, source/header/binary identity capture, tiny GPU full-field checks, actual node
memory/transport and clock-transition effectiveness, calibrated costs for this exact math/control identity, strict runner
integration and real predictions/freeze. No GPU job is prepared/submitted by this executor-only work block.
