# Boundary run evidence gate

This package reads evidence from **one completed process**. It cannot designate
a campaign or a result as formal. The only successful run status is
`VALID_RUN_EVIDENCE`, always with `formal_result: false`. CPU fixtures are
explicitly `synthetic: true`; they are not GPU observations.

The implementation reads the private driver's actual CSV and `execution.txt`
schemas. It does not import the mutable simulator or trust a manifest's PASS
label as numerical verification. No approved driver hash is hardcoded: the
coordinator supplies the approved source/binary identities for the current
private build, including any replacement of the original compiled build.

## API

```python
import validate_evidence as evidence
receipt = evidence.validate_run(run_dir, expected)
```

`run_dir` is the process wrapper directory. The wrapper must retain
`argv.json`, `exit_code.txt`, `contract.json`, `invocation.json`,
`process_result.json`, `plan.csv`, and the driver's `application/` directory.
Referenced runtime binding, node receipt, source and binary files must still
be readable with their bound hashes. The plan path below is the wrapper's
**executed copy**, rather than its original selection input.

The trusted coordinator supplies `expected`:

```json
{
  "stage": "calibration",
  "synthetic": false,
  "contract_sha256": "FULL_64_HEX_SHA256",
  "binary_path": "/absolute/approved_binary",
  "binary_sha256": "FULL_64_HEX_SHA256",
  "source_path": "/absolute/phase_boundary.cu",
  "source_sha256": "FULL_64_HEX_SHA256",
  "plan_path": "/absolute/run_dir/plan.csv",
  "plan_sha256": "FULL_64_HEX_SHA256",
  "config": {
    "propagation_steps": 2,
    "dense_steps": 4,
    "rows": 32,
    "nnz_per_row": 4,
    "features": 8,
    "batches": 20,
    "gpus": 4,
    "slots_per_gpu": 4,
    "warmup": 1,
    "repeats": 2,
    "clock_sample_ms": 10,
    "trace": true,
    "verify": false,
    "dump_full": false,
    "allow_clocks": true
  }
}
```

These values illustrate the schema, not an approved experiment configuration.
Unknown/missing config fields are rejected. Stages are `verification`,
`calibration`, `diagnostic`, and `timing`; the verification stage requires
`verify: true`, other stages require it false. Calibration requires task trace.
Sampling zero is restricted to explicit verification diagnostics and cannot
support timing evidence.

Optional fields:

- `structure_sha256`: required structural fingerprint when precomputed. The
  fingerprint is derived from the complete, ordered plan rows, excluding only
  `frequency_mhz`. `read_plan(path, config)` returns tasks, expected switches,
  and this fingerprint. The CSV byte hash remains separately mandatory.
- `expected_argv`: exact argument array, in addition to the semantic CLI check.
  `expected_argv(binary, plan, application, config)` builds that array.
- `application_dir`, `argv_path`, `exit_code_path`: overrides for the default
  paths, still checked against actual invocation and output identities.
- `node_gpus`: mapping from visible CUDA index strings to `{uuid, pci_bus}`.
  Optional `cuda_total_bytes` must come from the same CUDA capacity API as the
  driver. NVML `memory_total_bytes` is not equated to CUDA capacity. PCI domain
  width differences such as `0000:` versus `00000000:` are normalized.
- `clock_coverage_policy`: `{min_samples_per_gpu, max_gap_ms}`. This gates
  actual in-window coverage, including both boundary gaps, and must be fixed
  before timing. It is not a clock-attainment tolerance.
- `tiny_gate`: the independently bound numerical reference gate below.

Timing requires `node_gpus`, a clock coverage policy, a valid independent tiny
gate, trace/verify/dump disabled, and clock control plus sampling enabled.
Clock mismatches are reported without asserting attained clocks or silently
discarding runs. Any decision to require a matching fraction belongs in the
prospective campaign protocol.

The CLI reads an expected document and refuses to overwrite an existing receipt:

```bash
python3 validate_evidence.py /absolute/run_dir --expected expected.json --out run_evidence.json
```

## Checks and scope

- Actual source, binary, executed plan and copied contract hashes; exact
  argv/config/mode; wrapper application and wrapper exits both zero; identity
  preflight/postflight; explicit no-timeout/no-interruption flags; actual bound
  runtime/node files. Real clock control requires a successful wrapper cleanup.
  Runtime/node references resolve against the original contract directory,
  matching the process wrapper; relative binary/source references resolve
  against their runtime binding directory.
- Complete plan task coverage and unique IDs, row-major shapes, phase order,
  batch-to-GPU ownership, global slot mapping, lane, phase-region identity, and
  noninterleaving increasing batch order on each GPU.
- Exact warmup/measured iterations, finite positive time and measurement
  energy, complete per-GPU counters and their sum. Verification may have zero
  energy. Ending clock reads are retained only as diagnostics.
- Every actual clock-change record, excluding initial setup: iteration,
  warmup, GPU, task, from/to request, observed frequency, finite ordered host
  timestamps and call cost. Static plans require zero switch rows. Initial
  setup is outside the energy window and is not presented as an in-window
  switch or proof of effective frequency.
- Exact task/init/shared-pull trace coverage during calibration, no unknown or
  duplicate spans, per-GPU serial order, and switch/work order consistent with
  drain. GPU event timestamps are compared only within their own domain.
  Host origin brackets are treated as uncertainty; no exact cross-GPU event
  alignment is inferred. Timing requires trace rows and origin rows absent.
- Finite ordered in-window clock samples from every GPU/iteration; coverage,
  post-completion queries, queries overlapping a request, and observed versus
  last-completed requested clocks. Matching within 15 MHz is an explicitly
  labelled diagnostic, never a fabricated frequency-attainment PASS.
- Actual CUDA memory rows, UUID/PCI mapping, exact known two-buffer data bytes,
  queried workspace bytes, used slots and 3 GiB runtime reserve. This is not an
  independent live allocation probe; the process wrapper owns that check.
- All verification moments and 64 fixed-index samples, every iteration/batch,
  finite/nonzero outputs, reproducibility, and distinct input-dependent batch
  signatures. For tiny full dumps, their actual FP32 bytes are reread and
  checked against moments/range/indexed samples. This alone does not establish
  numerical accuracy.

Wrapper receipts are checked in addition to application files. An application
exit zero cannot conceal failed cleanup, a changed contract, failed postflight,
or a missing completion flag. The bound process wrapper owns build dependency
closure, approved build receipt validation and live allocation checks; this
module does not rerun a historical live node probe.

## Independent tiny numerical gate

```python
tiny_gate = {
    "wrapper_dir": "/absolute/tiny_run",
    "expected": tiny_expected,
    "reference_path": "/absolute/executor/reference.py",
    "reference_sha256": "full SHA256",
    "receipt_path": "/absolute/reference_receipt.json",
    "receipt_sha256": "full SHA256"
}
```

`tiny_expected` must use verification with full dumps, the same source/binary,
propagation/dense step counts, GPU count and slots as the parent run. It must
exercise slot reuse (`batches >= gpus * (slots_per_gpu + 1)`) and have no nested
tiny gate. The module revalidates all tiny process files, hashes the actual
reference implementation and receipt, and **recomputes** the independent
row-major full-field comparison from actual dump bytes. The receipt must be
exact PASS with the specified scope and RMS-scaled tolerance `2e-5`; changing
the dump while retaining a previous PASS is rejected.

Tiny agreement proves accuracy only for that tiny configuration. Campaign-size
recorded moments/samples demonstrate repeatability and sampled equivalence;
they are not independent full-size accuracy evidence.

```python
pair = evidence.compare_verification_runs(
    trace_run, trace_expected, plain_run, plain_expected, tiny_gate, mode="trace")
```

Trace mode requires exactly the same frequency-bearing plan and flags except
trace, with one traced and one untraced run. `mode="policy"` allows different
frequency plans on the exact same structure. Both modes require integrity and
the independent tiny gate before comparing actual moments/samples; policy mode
cannot be labelled trace instrumentation equivalence. Success is
`VERIFIED_OUTPUT_EQUIVALENCE`, still not a formal result.

## Remaining campaign gates

The coordinator must still check the prospective freeze identity, fixed roles
and reference, all five complete paired blocks and their frozen order, campaign
scope, strict deadline rules, and any separately declared clock-quality rule.
No GPU has been used by this package's CPU tests. Neither a synthetic wrapper
nor this validator proves physical drain locality, attainable clocks, accuracy
at production size, or savings from an actual phase-boundary experiment.

Run targeted CPU tests from the repository root:

```bash
python3 -B -m unittest discover -s research_spikes/dvfs_boundary_gpu_20261112/runner/evidence -p 'test_*.py' -v
```
