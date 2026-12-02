# Boundary executor private preparation handoff

**CPU preparation complete; source ownership released to root. No compilation or GPU evidence.**

Exclusive writes were confined to this `executor/` directory. No shared driver/header/model, Claude directory, queued
input, remote file, GPU job, frozen prediction or paper was changed. Local `nvcc` is absent.

## Delivered

- `phase_boundary.cu`: new standalone CUDASTF stream driver for K SpMM then M SGEMM per batch, exactly two buffers/slot,
  fixed batch GPU/slot, validated phase CSV, explicit serial per-GPU ordering, independent GPU tokens, synchronous drain
  clock tasks, inside-window batch reset and peer-pull prologue, actual per-GPU queried cuSPARSE workspace and 3GiB
  reserve, PCI-bus-to-NVML/UUID mapping, default10ms bounded precreated sampler, raw/switch/task-trace/trace-origin/clock
  evidence, warm-ups recorded, fresh-output guard, finite/nonzero verification and deterministic moments/samples.
- `reference.py`: independent tiny full-field row-major float64 reference from generated FP32 operands, exact metadata
  and iteration/batch coverage, moments/output consistency, finite/nonzero fields and batch discrimination. Passing this
  gate says tiny numerical accuracy only. Campaign-size checksums/samples still require separate consistency analysis.
- `build_sm80.sh`: explicit new-build-only script using known STF C++20/relaxed-constexpr/extended-lambda flags,
  pedantic-FP32 SGEMM source and `--fmad=false` for generator rounding; records compiler/config/dependency file/binary
  hashes. CUDA/NVML paths are explicit and no runtime RPATH to stubs is inserted. It does not upload or run anything.
- `INTERFACE.md`: exact math/data/plan/window identity and remaining gates.
- `PREPARATION_MANIFEST.json`, `cpu_validation.json`: source hashes and CPU test evidence, no false binary/GPU identities.

## Scientific identity changes ordered by root

Both operators use row-major activations; SGEMM is `(F,N,F)`, operands W then X and `CUBLAS_PEDANTIC_MATH`.
This differs from the old screen's flat reinterpretation and `(N,F,F)` GEMM call, so old curve predictions are nominal
only. New actual-call calibration must precede model re-score, selection and freeze.

The numerical generators use controlled lazy diffusion (CSR95% self /5% real neighbors, dense99% identity /1% full dense
circulant stochastic mix). All NNZ and SGEMM arithmetic are still executed. This revision avoids a deep-chain final-field
check that could accept omitted operations after excessive mixing. Tiny K32/M64 tests now reject omission of either one
SpMM or one dense step at the same `2e-5*reference RMS` criterion; exact CPU sensitivity is in `cpu_validation.json`.

## Validation actually performed

- `python3 -B -m unittest -v test_reference.py`: **11/11 CPU tests PASS**, including full-fixture acceptance, independent
  row-major product, long-chain bounded/batch-distinct values, missing-work sensitivity, wrong batch/NaN/metadata,
  duplicate/missing verification records, wrong warm-up flag and fabricated moment rejection.
- `bash -n build_sm80.sh`: PASS.
- No C++/CUDA compile, runtime plan-parse execution, GPU numerical verification, calibration or measurement performed.
  Synthetic/reference fixtures are not application evidence. The source needs real compilation/API validation.

## Next owner/root checks

1. Compile only in a new private sm80 front-end tree; bind actual source/header dependencies and binary. Root may now
   edit these files for compilation fixes; I have stopped writes.
2. Run the existing `model/fixtures/tiny_k2_m4_g2.csv` with the exact tiny command in `INTERFACE.md`, collect full output,
   then independent reference. Include trace-on equivalence and explicit tiny omission controls before campaign runs.
3. Inspect real memory/transport and supported clocks. The explicit peer prologue differs from old managed copies;
   measure its actual span. Sampler observations require coverage/lag analysis, not an unconditional clock-PASS field.
4. Calibrate actual pedantic `(F,N,F)` calls and bidirectional switching. Driver adds no hidden settling wait; returned
   observed clocks do not prove the following phase ran at that clock. All policies share sampling instrumentation.
5. Strict runner still must bind binary/source/plan hashes, all CSV/sidecar identities, process exit code, numerical
   comparison receipt and completed block set. `EXECUTION_COMPLETE` is deliberately not numerical PASS.

The current driver has only execution/reset checks on normal/C++ exception paths; an allocation runner needs signal/node
loss handling and explicit cleanup evidence. No job/walltime budget is asserted by this executor block.
