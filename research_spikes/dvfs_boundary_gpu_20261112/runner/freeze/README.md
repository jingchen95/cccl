# Component costs, bounded selection and immutable selection drafts

This is **CPU preparation**, not a real profiler ingester or a formal campaign freeze. It reads no legacy curve or
`energy_scale` file. All current tests use explicitly synthetic component data, or plan/interface structure. No GPU,
network, upload, shared simulator, executor, Claude profiler or other runner directory was touched.

`costs.py` validates a versioned canonical component package and recomputes costs from its hashed raw-window CSVs.
`draft.py` re-scores, selects and exports a fresh immutable **draft** for one fixed K/M mix. Real profiler-format
adaptation, its acceptance, runtime/numerical gates, all-K schedule/budget and final campaign freeze remain with the
root integration. Nothing here creates `frozen_predictions.json` or emits a real `FROZEN` status.

## APIs and CLI

```python
costs = Costs(component_json, shape, expected_driver={
    "source_sha256": full_driver_source_sha,
    "binary_sha256": full_driver_binary_sha,
})
costs.score(spmm_clocks_per_gpu, gemm_clocks_per_gpu)
costs.exact_static(predicted_deadline)
costs.best_common_phase(predicted_deadline)
```

For actual inputs, shape is the prospective four-A100, 64-batch, two-slots/GPU configuration with K=8/16/32, M=2K,
rows=2^21, nnz=16, F=256. An explicit `allow_synthetic=True` permits small fixtures and produces `SYNTHETIC_DRAFT` only.

```sh
python3 -B runner/freeze/draft.py --pool /ABS/POOL.json --output /ABS/NEW_DRAFT
python3 -B -m unittest discover -s research_spikes/dvfs_boundary_gpu_20261112/runner/freeze -p 'test_*.py' -v
```

The first command is relative to `dvfs_boundary_gpu_20261112/`. The output directory must not exist. Missing costs or
identities raise `Blocked` / print `BLOCKED` before writing the draft. Existing directories are never overwritten.

## Canonical package schema, version 1

The top-level keys are exact:

| Key | Contract |
|---|---|
| `schema_version` | integer 1 |
| `status` | `CALIBRATED_COMPONENTS` or explicitly allowed `SYNTHETIC_COMPONENTS` |
| `shape` | exact `Shape.__dict__`: k,m,rows,nnz,features,batches,gpus,slots_per_gpu |
| `math` | exact `MATH` identity constant in costs.py |
| `units` | `{time:ms, energy:mJ, power:W, clock:MHz}` |
| `assumptions` | exact `ASSUMPTIONS` constant; no implicit switch application or idle policy |
| `driver_identity` | caller-supplied full source/binary SHA pair |
| `files` | the eleven bindings listed below |
| `original_profile_outputs` | nonempty list of original producer-output bindings |
| `grid_mhz` | sorted unique supported integer points; 0 and1410 required; actual data require0 plus the full480..1410/15 grid |
| `actual_supported_mhz` | actual device support for every positive requested point |
| `measured_windows` | at least three measurements per component group |
| `minimum_operator_window_ms` | positive; at least1000ms for actual operator energy data |
| `idle_provenance` | `mode`, nonempty `scope`; archive reuse also needs `compatibility_assumption` |

Each file binding is exactly `{"path": "...", "sha256": "64 lowercase hex characters"}`. Paths are resolved from the
package directory. Files must exist and match. Required files are:

- `driver_source`, `driver_binary`: must reproduce the caller's expected identity, rather than identities supplied by
  the package alone.
- `profiler_source`, `profiler_binary`, `environment`: producer identity and environment. Environment repeats the
  mathematical and operator-shape identity, identifies an A100 name/UUID, driver/CUDA/cuBLAS/cuSPARSE versions and
  power limit, and binds profiler source/binary hashes. Synthetic status must agree.
- `auxiliary_environment`: exact driver source/binary identity, full K/M shape, mathematical identity and nonempty
  `producer_run_receipts` path/SHA bindings. Each separately bound run receipt must have matching driver/shape and
  `VALID_RUN_EVIDENCE` status (`SYNTHETIC_RUN_EVIDENCE` for fixtures). Its enclosing status is
  `AUXILIARY_COMPONENT_EVIDENCE` (`SYNTHETIC_AUXILIARY_EVIDENCE` for fixtures). Pull, dispatch and drain evidence cannot
  silently transfer from an old whole-driver build. The expected driver hashes are caller-provided, not old constants.
- `operator_windows`, `auxiliary_windows`: canonical raw tables described below.
- `clock_diagnostics`: per-GPU up/down request/return/first-observed-effective records.
- `adapter_source`, `adapter_receipt`: bound format adapter and its execution/identity receipt.

The adapter receipt must say `CANONICAL_PROFILE_ADAPTER_COMPLETE` (or `SYNTHETIC_ADAPTER`), bind all file hashes except
itself and the separately bound driver files, and bind the ordered original-producer-output hashes. This interface
also checks `auxiliary_run_receipts_sha256` against the ordered auxiliary run receipts. Operator compatibility is
checked by exact mathematical/operator/initializer identity and the independently bound profiler producer; it does
not require the profiler whole-file hash to equal the application driver whole-file hash. This interface
checks identities and canonical values; it does **not** implement or certify the future adapter's mapping from Claude's
profiler format. Root must independently accept that adapter before promoting a draft into a real campaign freeze.

### Exact mathematical identity

The constant covers row-major activation, CSR FP32/ALG_DEFAULT, dense `(F,N,F)` with W then X and leading dimensions F,
pedantic FP32, two buffers per slot, serial per-GPU token order, and the declared lazy-CSR/dense/batch-reset initializer
identity. Legacy `(N,F,F)` curves are rejected. No hidden energy scale/correction key is accepted.

### Operator raw windows

Exact CSV header:

```
kind,frequency_mhz,iteration,warmup,operations,wall_ms,energy_mj
```

Every `spmm`, `gemm` and `init` at every required frequency has iteration0 warm-up followed by exactly1..N measured
rows. Warm-ups may be short and use another operation count. Measured rows have one fixed positive operation count
chosen by the point's pilot, finite positive energy/time, and satisfy the declared energy-window length.

The point is the median of `wall_ms/operations` and the median of `energy_mj/operations` over measured windows.
Thus time and energy cover the same profile-window accounting scope. A driver dispatch cost must be **incremental
above the profiler loop**, not the entire CPU submission cost charged a second time. Kernel events can remain in the
original profiler evidence as diagnostics, but a different kernel-only time column is not silently substituted here.

### Auxiliary raw windows

Exact CSV header:

```
component,gpu,frequency_mhz,direction,iteration,warmup,operations,wall_ms,energy_mj,lag_upper_ms,power_w
```

For `shared_pull`, `dispatch` and `idle`, cover every allocated GPU and every frequency, with an empty direction.
Pull/dispatch use all-in duration/energy per operation; lag is zero. Idle uses positive `power_w`, not invented energy
counter observations. For measured idle points, warm-up/measured coverage follows other components. For a compatible
bound archive, samples have consecutive measured indices starting at0 and no invented warm-up; the archive source,
compatibility and application scope must remain explicit. Declaring reuse is an assumption, not a new idle measurement.

Drain records cover `up` and `down` for every GPU, with frequency_mhz0 as a direction-key marker. Request/return all-in
duration and energy are positive; `lag_upper_ms` is separate. Both directions have exact warm-up/measured coverage.

`clock_diagnostics` records actual source/target frequencies, unique measured trial indices, request/return times,
the first matching query's end time and observed MHz. The latter matches the target within15MHz. Median request
duration and median nonnegative post-return lag reproduce the corresponding drain table. The first observed matching
sample is an upper bound, not proof of instantaneous application. The raw producer logs remain hash-bound.

## Declared sequential model

For each GPU, there are `batches/gpus` serial batches. Sum pull, one init per batch, K SpMMs, M GEMMs and incremental
dispatch. If fs != fg, count nBatch fs→fg transitions and nBatch-1 fg→fs transitions; initial clocks are established
outside the window. All-in control energy replaces ordinary board power over that interval.

The model explicitly adds the measured first-match post-return lag as an idle interval. The actual driver adds **no
such wait**; work it can perform during that lag is ignored by this conservative completion-time approximation.
Lag energy uses target-clock idle power and is an approximation, not an energy upper bound. Representative up/down
costs are transferred to same-direction candidate transitions as a declared assumption. Hardware validation must
test this model; these assumptions must not be described as measured executor behavior.

All-in segment energies already include board idle power during each segment. Only the remaining idle tail from each
GPU's local finish to global completion is added. No legacy energy scale, ordinary-idle integral atop control energy,
or second full idle charge is introduced. GPU submission-start skew/concurrency beyond these supplied costs is not
separately modelled; this is another limitation to examine with reference diagnostics.

### Restricted exact static solver

Each GPU has options `(T_g,E_g,P_idle_g)` for each calibrated locked clock. At fixed global finish T, each GPU can
independently minimize `E_g + P_idle_g*(T-T_g)` among `T_g<=T`. An optimum's finish equals some selected option's finish;
enumerating the union of these finite finishes therefore finds the model-optimal static vector without `63^4`
Cartesian enumeration. Unlocked is a separate all-GPU control. Tests compare this method with full3^4 enumeration
on an asymmetric four-GPU fixture and several deadlines. This is exact only within this grid and model, not a hardware
or unrestricted planning optimum.

Common distinct phase pairs use the same closed-form scorer, at most63×62 pairs; no old DAG simulation/search is run.
Provided heterogeneous per-GPU phase candidates are also re-scored from these costs. This does not search every
possible per-GPU dynamic vector or arbitrary region schedule.

## Pool input and draft envelope

Pool input is exactly `{schema_version, shape, driver_identity, cost_package, plans}`. `cost_package` is a path/SHA
binding; plans are unique named `{name,path,sha256}` bindings. Every actual row must match the fixed phase task order,
GPU/slot/lane/cut and shape. Candidate scores are never accepted from an external nominal JSON.

For each5/10% slack and mu0/.02, select using this one calibrated reference/model. Add the restricted exact static
choice, best common dynamic pair, provided candidates, full uniform-grid scores and fixed-cut mean-clock controls.
Mean clocks use K×SpMM time and M×GEMM time as weights and nearest supported clock, breaking ties upward. Uniform
neighbours around selected static clock points are included before timing, including late neighbours. Mu changes the
selection limit, never the hardware deadline. M0 static choices remain in the measured comparator set. Feasible dynamic
losers remain timed even when the portfolio returns static; missing distinct-clock choices have an explicit reason.

The draft exports selected/control physical CSVs once per canonical content hash, every logical role/alias, all source
scores, reference/unlocked IDs, five deterministic cross-policy orders, cost/source bindings and model scope. Other
unselected sources remain in the scored audit, not an implicit demand to time all43 legacy plans. It has an external
`draft.sha256` sidecar, avoiding a self-referential file hash.

Current outputs are `SYNTHETIC_DRAFT` or `CALIBRATED_SELECTION_DRAFT_NOT_FROZEN`. Root still must bind the actual profile
adapter, full runtime/correctness evidence, all-K campaign order, budget and independent timing. If no distinct feasible
dynamic choice exists on the static side, any forced diagnostic identity must be chosen prospectively by the root;
this helper does not manufacture a feasible dynamic pick.
