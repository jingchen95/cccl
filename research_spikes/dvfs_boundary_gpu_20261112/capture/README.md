# First boundary capture in one allocation

Status: **CPU implementation/wiring checks only; no GPU/remote/job executed**.

The entry reuses the existing allocated-node helper, driver process collector,
profiler collector, independent references, evidence gate and raw operator
adapter. It collects the first real data without requiring a complete component
model in advance. It never selects, freezes or performs formal candidate timing.

## Fixed sequence

1. Query four whole A100-SXM4-40GB GPUs; bind ordinal→PCI→UUID, actual capacities,
   supported clocks and the live OAR allocation.
2. Profiler numerical checks at `(N,degree,F)=(64,4,8)` and `(1024,16,256)`, all
   three operators, full outputs recomputed independently.
3. Driver tiny checks at K8/16/32, dense depth2K,12 batches,4 GPUs,2 slots/GPU:
   static1410 then dynamic1005/1410, one warmup plus two repeats, trace and full
   dumps. Independent reference and static/dynamic output-equivalence must pass.
   Tiny verification disables in-window clock sampling because very short
   kernels may finish before a sampling tick; switch logs are still checked.
4. Full operator profile:63 locked points480..1410/15 plus independent unlocked,
   all three operators, three2.5s target windows after the declared pilot. Raw
   collector evidence passes the actual adapter; output remains
   `OPERATOR_COMPONENTS_PENDING_AUXILIARY`.
5. Full-shape current-driver static1410 trace for K8/16/32, then dynamic1005/1410
   trace for K8: N2^21, degree16, F256,64 batches,4 GPUs,2 slots/GPU. Each has one
   warmup plus two measured **calibration** repeats. Both request directions and
   shared pulls remain in the raw output for the auxiliary reader.

Plan CSVs use the existing exporter order (GPU, increasing local batch, step),
canonical slots and one region per phase. Static and dynamic differ only in
frequency. The dynamic diagnostic is fixed now; it is not called a selected
winner. Tiny verification supports only its own small-shape accuracy; full
calibration runs do not claim independent full-size accuracy.

## CLI

Preview requires no bindings, creates no output and never queries/invokes GPU:

```sh
python3 -B research_spikes/dvfs_boundary_gpu_20261112/capture/run_capture.py
```

Execute only on an already allocated node with a new output directory:

```text
--execute --output NEW_DIR
--driver-binding FILE --driver-binding-sha256 FULL_SHA
--profiler-binding FILE --profiler-binding-sha256 FULL_SHA
--probe-binding FILE --probe-binding-sha256 FULL_SHA
--nvidia-smi ABSOLUTE_FILE --nvidia-smi-sha256 FULL_SHA
--profiler-root ABSOLUTE_RUNTIME_V2_TREE
--allocation-budget-seconds 7200
```

These paths refer to actual on-node files after explicit hash-exact deployment.
The profiler binding's source must be `profiler-root/src/operator_profiler.cu`.
The driver source must be accompanied by its independent `reference.py`.
Original build receipts remain unchanged; relocation uses the existing binding
maps. The process must have NVML lock/reset permission and preserve actual
OAR/CUDA/loader environment; this script introduces no hidden sudo command.

The default7200s is a **hard capture budget, not a predicted runtime**. Application
timeout ceilings sum to6840s across13 processes; the nominal profiler measurement
portion is26–27min plus initialization, tiny checks, driver traces and CPU
references. Each child gets the smaller of its ceiling and actual remaining
budget minus9s grace. Node receipt lifetime is bounded to that same allocation
budget; collectors recheck the live job/hostname and keep their own cleanup.
The parent allocation walltime must cover the declared capture budget.

## Evidence and failure behavior

`schedule.json` fixes the sequence before collection. `capture_status.json`
records each step and its process/evidence paths, and the first failure is
retained as `CAPTURE_FAILED`; later steps do not run. Existing collectors own
actual child exit/signal/timeout and selected allocated-UUID clock resets.

Successful output is only `CAPTURED_NOT_FROZEN`, with `formal_result=false` and
`real_campaign_freeze=false`. It explicitly leaves auxiliary energy/idle/dispatch
acceptance, complete calibrated selection/freeze and five formal paired blocks
outstanding. No missing component is filled by a legacy cost or synthetic row.

The small CPU test suite validates all fixed plans against both existing readers,
the full profiler config, preview no-execution, exact orchestration order and
fail-fast behavior for child, numerical and evidence failures. Orchestration
tests inject explicit in-memory CPU fixtures, not GPU observations or formal
evidence. Existing collectors/readers keep their own previously completed tests.
