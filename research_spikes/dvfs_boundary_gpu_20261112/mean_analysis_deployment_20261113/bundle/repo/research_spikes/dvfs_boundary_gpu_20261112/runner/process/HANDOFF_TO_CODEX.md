# Process collector handoff

Status: **CPU tooling complete; no GPU execution, numerical validation, real freeze or submission.**
Ownership is released after this handoff. All changes are confined to `runner/process/`.

## Delivered

`run_contract.py` collects one identity-bound subprocess. It builds exact driver argv without a shell, requires a fresh
wrapper directory, executes the copied `plan.csv`, preserves stdout/stderr and actual application exit code, and records
application/wrapper outcomes separately. Success is only `PROCESS_COMPLETED_EVIDENCE_PENDING`; `formal_result` is
always false. The independent evidence module must validate application outputs before campaign use.

Runtime bindings verify the binary, driver source, original front-end receipt and every included dependency before and
after execution. Exact immutable dependency copies are supported through an explicit path map; original manifest bytes
are retained. The optional `approved_runtime` JSON permits the coordinator's new source/build pair. Historical source
`7e221c1d...` / binary `38e98e80...` remain the fallback, not the required identity for the new compile.

Real launch requires the coordinator's allocated-node receipt: actual scheduler/hostname/time, visible CUDA ordinal to
PCI/UUID mapping, actual capacity and supported graphics-clock table. Requested clocks must be supported, without
rounding. Memory clock context does not imply a memory lock. NVML capacity is not equated with CUDA `memGetInfo`.

Signals and timeouts affect only this collector's owned child process group. Real clock cleanup is restricted to one
hash-bound `nvidia-smi` command resetting exactly the allocated UUIDs. No cleanup runs before valid allocation gates or
before child launch. Cleanup failure cannot hide an application failure or turn it into success. Timeout + eight seconds
of termination/cleanup allowance must fit before launch; postflight does not demand that full budget a second time.

## Integration contract

See `README.md` for schemas and callable APIs. Stable entry points are `frontend_binding`, `reference`, `make_contract`,
`build_argv`, `inspect_contract`, and `run_contract`. The root should construct actual node/runtime binding JSON, then
call `run_contract(..., execute=True, pre_launch_validator=...)`. The CLI previews by default. Timing without the
coordinator's prospective freeze/order/role validator is rejected.

Outputs agree with the evidence sibling's API:

- driver output: `run_dir/application/`;
- executed plan: absolute `run_dir/plan.csv`;
- `argv.json`: exact argument array;
- `exit_code.txt`: true OS application code (negative for signal), or `NOT_LAUNCHED`;
- `contract.json`: original bytes;
- `invocation.json`: contract/runtime/node refs, original/executed plan refs, source/binary refs, argv/config/environment;
- `process_result.json`: application and wrapper return codes, `timed_out`, `interrupted_signal`, `issues`, preflight,
  postflight and cleanup outcomes.

Relative runtime/node artifact refs resolve against the **original contract's parent**, available at
`invocation.contract.path`; relative binding members resolve against the binding's parent. Historical analysis after a
job ends must inspect hashes and recorded gates rather than call `inspect_contract`, which requires a live allocation.

Synthetic use requires explicit flags on contract, binding and node plus `allow_synthetic=True`. Only local Python
fixtures are accepted as synthetic executables. Synthetic completion is never formal or numerical PASS. If an identity
is rejected before the synthetic context is trusted, status remains unprefixed `PREFLIGHT_REJECTED`.

## Validation

`CPU_VALIDATION.json` and `cpu_tests.log` record **30/30 targeted CPU tests passing**, including source/binary/dependency
mutation, copied-plan mutation, real-scope and cleanup restrictions, unsupported clocks, exact argv, subprocess exit,
signal forwarding, ignored-signal termination and timeout behavior. Only local temporary Python fixtures were executed.

Read-only integration checks accepted all **43 actual nominal preparation CSVs** with their declared hashes and the
actual tiny K2/M4/G2 fixture. The fixture has eight batches, not the four-batch synthetic unit-test shape.

## Still required by the coordinator

1. Bind the actual new compile receipt/source/binary and all portable dependencies through `approved_runtime`.
2. Produce and verify the live allocated-node receipt inside the job.
3. Perform independent tiny numerical validation using the real driver and reference.
4. Complete calibration, prospective selection/freeze and five-block workflow gates before timing.
5. Apply the independent evidence validator; collector app exit zero alone is insufficient.

No GPU, network, upload, clock query/reset, submission or resubmission was performed here.
