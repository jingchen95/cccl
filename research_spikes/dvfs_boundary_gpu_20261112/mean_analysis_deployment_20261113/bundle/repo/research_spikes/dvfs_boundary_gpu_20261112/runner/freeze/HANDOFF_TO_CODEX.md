# Calibrated-cost and selection-draft interface handoff

Status: **CPU preparation only; actual costs unavailable; no real freeze, GPU run, deployment or job submission.**
Ownership: all authored files are under `runner/freeze/`. No shared simulator, executor, profiler, process/evidence
module, protocol or existing experimental result was modified. Writes stop after the final receipt/manifest.

## Delivered

- `costs.py`: strict version-1 canonical package validation, hashed original/raw/producer/run evidence, raw-window
  median recomputation, operator/init/full-grid coverage and per-GPU pull/dispatch/idle/up/down controls. Missing or
  incompatible evidence raises `Blocked`; no nominal fallback exists.
- `draft.py`: re-score → select → export against one calibrated locked-fmax reference per K/M. Both 5% and 10%
  deadline roles retain mu=0 main and mu=.02 secondary selection policies, with one common strict hardware deadline.
  M0 static comparators remain in the measurement set. There is no energy-gain threshold.
- A bounded **exact static solver within this component model/grid**: enumerate possible global finish times and
  independently minimize each GPU's all-in active energy plus remaining idle tail. Four-GPU fixtures match exhaustive
  3^4 enumeration. This is not a hardware-optimality claim.
- Common two-phase pair search plus externally supplied fixed-order phase vectors; all use the same fresh costs.
  Physical CSVs are deduplicated by content SHA, source aliases/roles are retained, and five prospective global orders
  are written for this one K/M mix. Mean-frequency and uniform-neighbour controls are exported before measurement.
- `README.md`: API, exact input fields, raw CSV schemas, mathematical identity, energy accounting, modelling
  assumptions and unresolved integration gates. `test_contract.py`: 28 CPU tests, including strict dynamic versus
  cheaper-but-late mean control, negative dynamic result retention, exact-static equivalence, mutation/identity,
  missing init/pull/direction, unlocked-versus-fmax separation and no legacy energy scale.

## Integration API

Call `Costs(package_path, Shape(...), expected_driver={source_sha256, binary_sha256})`. The expected driver identity
must be supplied by the root's validated private build. **No historical driver SHA is hardcoded.** The auxiliary
environment and producer-run validation receipts must bind that same whole-driver identity. New control data must
therefore be gathered after the root's current-device/pool-affinity driver correction.

The independently compiled operator profiler has its own producer source/binary hashes. Its compatibility is checked
by the exact row-major `(F,N,F)`, `W;X`, FP32/pedantic, operator shape and initializer contract; profiler and driver
whole-file hashes are deliberately not required to match each other.

`build_draft(pool_path, fresh_output_dir)` requires a pool manifest with only schema, shape, driver identity, hashed
canonical component package and named hashed plan CSVs. No source/nominal scores are accepted. `--allow-synthetic`
permits fixtures only; they always emit **SYNTHETIC_DRAFT**. Non-synthetic canonical inputs emit
**CALIBRATED_SELECTION_DRAFT_NOT_FROZEN**, never `FROZEN`. Fresh directory creation and `draft.sha256` prevent overwrite
and self-referential hashing. Missing costs leave no file labelled frozen.

## Explicit model assumptions

- Every GPU processes its assigned batches serially, with two fixed phases. Pull is serialized locally; init is
  charged once per batch. Dispatch is incremental above the profiler loop, avoiding a second full submission charge.
- Operator/control interval energy already includes board idle. Only the allocated GPUs' remaining idle tails to
  global finish are added; control all-in energy replaces ordinary idle over control intervals.
- Up/down request/return time and post-return first-observed-target lag are separate measured inputs. The model adds
  that lag as idle; the actual driver does not insert such a wait. This is a conservative completion-time
  approximation, **not an energy upper bound or instantaneous-clock assumption**. A representative direction cost
  transfers to candidate transitions as a declared approximation, requiring later validation.
- Actual selection requires measured 15-MHz grid coverage, including init and a separate unlocked point. No
  interpolation is currently accepted. Compatible archived idle power is allowed only as a bound, explicit archive
  assumption; it is not described as a new measurement.
- Only a restricted static optimum and common two-phase search are implemented. Provided heterogeneous phase
  vectors are re-scored, but arbitrary dynamic vectors/schedules are not exhaustively searched. Device start skew
  and concurrent-context effects beyond the supplied component costs are not modelled separately.

## Remaining root gates

1. Accept a real adapter from Claude's actual profiler format into this canonical package. Its original raw files,
   adapter source/receipt, new-driver auxiliary receipts and clock diagnostics must all be hash-bound. This module
   validates that contract; it does not independently certify an adapter's semantic transformation.
2. Bind actual numerical/runtime/process evidence and new private build identity using the sibling evidence module.
   No real component package has been built or accepted by this work block.
3. Bind all-K physical identities, cross-K five-block global orders, process/replay budget, final freeze/measurement
   entry and strict analysis. Orders in this helper are per K/M only; they are not the complete campaign schedule.
4. Root must ratify any protocol amendment for the restricted exact static comparator and conservative lag model.
   If a diagnostic dynamic point is required when none satisfies the model deadline, its identity must be declared
   prospectively; this helper does not manufacture a feasible dynamic pick.

The unit tests exercise synthetic data only. The receipt and source manifest record those CPU checks; neither is
evidence of Linux/node/GPU execution, calibrated cost readiness or a completed planner campaign.
