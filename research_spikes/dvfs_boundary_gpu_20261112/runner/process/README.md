# Boundary process collector

This private block collects **one process**, with exact identities and allocation scope. It is not a numerical
checker, a calibrated-selection tool, a block scheduler or a formal analyser. Exit zero produces only
`PROCESS_COMPLETED_EVIDENCE_PENDING`; `formal_result` is always false.

No application/GPU execution, upload, clock operation or job submission was performed while developing this block.
Tests run only local synthetic Python fixtures, including their own signal/timeout cases.

## Public Python interface

`run_contract.py` exports:

- `frontend_binding(receipt_path, dependency_manifest, binary_path, source_path, path_map=None,
  approved_runtime=None)`: constructs a binding for an explicitly approved immutable sm80 compile. It writes nothing.
  The original source `7e221c1d...` / binary `38e98e80...` pair is the fallback; a new root-approved compile uses the
  hash-bound `approved_runtime` artifact described below.
- `reference(path)`, `dump(path, document)` and `sha(path)`: full-SHA artifact helpers.
- `make_contract(binding, node, plan, config, stage=..., synthetic=False, environment=..., cleanup=..., **extra)`:
  constructs a reviewable document; it neither validates nor launches it.
- `inspect_contract(path, full_sha, allow_synthetic=False)`: checks identity, configuration, plan and live allocation.
- `build_argv(config, binary_path, plan_path, application_output)`: deterministic exact driver argument array.
- `run_contract(path, full_sha, output, execute=False, allow_synthetic=False, pre_launch_validator=None)`:
  preview by default; explicit execution collects the subprocess. Timing requires the coordinator's validator hook.

`config` has exactly these keys, matching the driver's CLI:

```text
rows nnz_per_row features batches gpus slots_per_gpu propagation_steps dense_steps
warmup repeats clock_sample_ms trace verify dump_full allow_clocks
```

Integer and Boolean types are strict. Plans must match the exact CSV schema, task IDs, phase order, fixed batch/GPU
ownership, canonical slots, one region per phase and shapes. Every visible GPU must appear. Neither scores nor
predicted energy gains influence collection.

## Runtime binding, relocation and node gate

A schema-1 `boundary_runtime_binding` has `synthetic`, `binary`, `driver_source`, `build_receipt`,
`dependency_manifest`, and `path_map`. Every artifact reference is exactly `{"path":...,"sha256":...}` with a full
lowercase SHA256. The dependency JSON contains `files: {original_path: sha256}`. Explicit `path_map` entries may point
each original include to an immutable bundled copy with identical bytes; no file may disappear, change or be omitted.
The original dependency JSON and receipt are preserved, rather than rewritten to imply another compile provenance.
Real mode pins every dependency and its count from the approved compile (1088 in the original build). This does not demand that the compute node's current
`/usr/include` path equal the compile host's when an exact original copy is explicitly mapped.

An optional `approved_runtime` artifact reference binds an explicit replacement compile. Its JSON has:

```text
schema_version: 1
kind: boundary_approved_runtime
status: APPROVED_COMPILE_IDENTITY_NOT_GPU_VALIDATED
source_sha256, binary_sha256, frontend_receipt_sha256, dependency_manifest_sha256: full SHA256
dependency_count: positive integer
```

The coordinator creates this artifact from the actual immutable build evidence; changing a source, binary, receipt
or dependency still fails. This is compile provenance, not GPU validation. The collector preserves the original build
receipt bytes, requires `COMPILED_ONLY_NOT_GPU_VALIDATED` and `source_unchanged_after_compile=true`, and checks that
the approved driver source appears in that receipt's `source_hashes`.

The schema-1 `boundary_allocated_node` receipt has:

```text
kind: boundary_allocated_node
status: ALLOCATED_NODE_VERIFIED
synthetic: false
allocation: {scheduler: oar|slurm, job_id: string, hostname: exact socket.gethostname()}
valid_from_utc, valid_until_utc: timezone-aware times
devices: [{cuda_index, uuid, pci_bus_id, name, memory_total_bytes,
           supported_graphics_clocks_mhz, supported_clocks_memory_mhz, observed_memory_mhz}, ...]
environment: {CUDA_VISIBLE_DEVICES: string|null, CUDA_DEVICE_ORDER: string|null}
```

The producer is the coordinator's actual allocated-node probe. This collector does not manufacture that receipt or
query CUDA/NVML itself. It checks the receipt hash, exact contiguous CUDA-visible indices, unique PCI/UUID identities,
A100 names and positive integer capacity bytes. Capacity here is not compared byte-for-byte with CUDA's
`cudaMemGetInfo`; a producer can record a separate `cuda_total_bytes` for that optional comparison. Driver workspace,
reserve and actual free-memory checks remain necessary.

Every nonzero requested graphics frequency must appear in the allocated GPU's actual supported-clock list before
launch. There is no silent rounding or substitution. The producer records the memory clock used to query that list
and its observed memory clock; this does not assert that memory clocks were locked.

Real collection additionally checks this runner's **live** scheduler job ID, hostname and allocation time window.
A contract cannot override `OAR_*`, `SLURM_*` or `PBS_*` environment to impersonate another allocation. Related CUDA,
NVIDIA, cuBLAS, cuSPARSE, loader and PATH variables must be declared explicitly; the effective values are recorded.
`timeout_seconds` is mandatory for real collection and must leave termination and cleanup grace inside the allocation.
This receipt is an allocation gate, not proof of numerical correctness or frequency attainment.
Postflight still requires a live allocation, but does not require the already completed process's original timeout
budget to fit again. Historical analysis after job end should validate hashes and recorded gate evidence rather than
call `inspect_contract`, which deliberately checks a live allocation.

For CPU tests, both binding and node receipt must explicitly say `synthetic=true`, the node status must be
`SYNTHETIC_ALLOCATED_NODE`, and `--allow-synthetic` is required. Synthetic collection accepts Python fixture scripts,
not the known actual GPU binary or an ELF labelled synthetic. It is not a sandbox for arbitrary hostile fixture code.

## Process contract and outputs

The schema-1 `boundary_process_contract` contains:

```text
kind, schema_version, synthetic, stage
runtime_binding, node_receipt, plan: full artifact references
runner_sha256: current run_contract.py source SHA
config, environment, cleanup
timeout_seconds: positive seconds (mandatory real mode)
additional_artifacts: optional full references checked before and after
freeze: required full reference for timing
```

Stages are `verification`, `calibration`, `diagnostic`, and `timing`. Only verification sets `verify=true`. Timing
requires trace/dump off and in-load sampling on. The coordinator's `pre_launch_validator(contract, invocation)` must
return an empty issue list after checking the actual prospective freeze, plan role, block and order. A missing hook
refuses timing. Hashing a file named freeze is not accepted as a substitute for this workflow gate.

The output wrapper directory must be new. The driver receives a new `application/` output path and an exact immutable
copy of the plan at `plan.csv`, so its `execution.txt` records that copied path. Wrapper outputs are:

| File | Meaning |
|---|---|
| `contract.json` | Exact original contract bytes |
| `plan.csv` | Executed plan copy, full hash preserved |
| `argv.json` | Exact JSON array actually passed to `Popen`, never a shell command |
| `invocation.json` | Original/executed plan, binary/source, config, effective environment, argv and gate identities |
| `stdout.log`, `stderr.log` | Child streams, including failed runs |
| `exit_code.txt` | Actual OS application return code; negative means signal. `NOT_LAUNCHED` for rejected preflight |
| `process_result.json` | Application and wrapper exit codes, gate statuses, times, cleanup and failure issues |
| `cleanup_stdout.log`, `cleanup_stderr.log` | Cleanup streams when requested |

`process_result.json` success requires application code 0, wrapper code 0, preflight/postflight both
`IDENTITIES_AND_ALLOCATION_MATCH`, and successful requested cleanup. A cleanup failure preserves the original
application return code, but turns wrapper success into failure. Therefore an analyser must not use app exit zero
alone. If no cleanup is requested, the status is `NOT_REQUESTED`; real clock control cannot omit cleanup.
Validated synthetic contexts carry a `SYNTHETIC_` status prefix. A rejected identity cannot be trusted to establish
that label and may report unprefixed `PREFLIGHT_REJECTED`. Neither `EXECUTION_COMPLETE` nor collector success is numerical PASS.

## Signals and cleanup

The collector starts only its own child in a new process group. SIGINT/SIGTERM are forwarded to that group; after two
seconds an ignoring child is killed. Only that owned group is signalled. The true application code and interruption
are retained. A configured timeout follows the same path. SIGKILL/node loss cannot guarantee collector cleanup.

Cleanup is armed only after valid identity/allocation gates and successful child launch. Real cleanup has an absolute,
hash-bound `nvidia-smi` executable and exactly:

```text
--id=<the allocated UUIDs in CUDA-visible ordinal order> --reset-gpu-clocks
```

Its declared `gpu_uuids` must match those devices. No index-only or foreign-device reset is accepted. Allocation scope
is rechecked at cleanup; expiry/refusal is a failed cleanup, not permission to reset another user's GPUs. Cleanup has
a five-second timeout. Synthetic cleanup accepts only explicit, hash-bound Python fixtures. Source/dependency/node/
plan/contract identity is checked again after the child; changing evidence cannot produce a success result.

The external allocation supervisor still owns node-loss recovery and strict campaign evidence. The collector does not
submit, resubmit, cancel jobs, combine incomplete campaigns, choose plans, fit costs or change clocks by itself.

## CPU checks

```sh
python3 -B -m unittest discover \
  -s research_spikes/dvfs_boundary_gpu_20261112/runner/process -p 'test_*.py' -v
```

The tests exercise exact argv and plan copying, source/binary/dependency changes, post-run mutation, live-scope and
cleanup-device rules, actual subprocess errors/signals/timeouts, and non-formal synthetic status. No actual GPU binary
is invoked, and the tests make no claim about CUDA execution or frequency behavior.
