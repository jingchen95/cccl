# Five-block timing and analysis entry

Status: **CPU implementation and synthetic wiring tests only.** No GPU, upload, compile, job or real freeze was used.

This directory consumes the coordinator's real freeze. It does not search, fit costs, select plans or change the
protocol. Collection, run evidence and statistics are the existing modules, loaded by path:
`runner/process/run_contract.py`, `runner/evidence/validate_evidence.py`, `analysis/paired_stats.py`, and the
plan/environment/cleanup helpers of `capture/run_capture.py`.

## Freeze interface (schema 1)

```text
schema_version: 1   kind: boundary_campaign_freeze   status: FROZEN   synthetic: false (true only for CPU fixtures)
runtime_binding, approved_runtime, model: {path, sha256}   (relative paths resolve against the freeze directory)
blocks: 5
plans: [{id, k, plan: {path, sha256}, config: full driver config, prediction: {time_ms, energy_mj}}]
reference_by_k: {"8": id, "16": id, "32": id}      unlocked_by_k: same keys
roles: [{k, slack, prediction_margin, static_pick, dynamic_pick, mean_control, portfolio_pick, missing_reason}]
block_orders: {"1": [every physical id once], ..., "5": [...]}
tiny_gates_by_k: {"8": evidence tiny_gate dict, "16": ..., "32": ...}
clock_coverage_policy: {min_samples_per_gpu: 2, max_gap_ms: 100}
```

The freeze SHA is always supplied by the caller. Extra keys (for example the model_v2 draft's `aliases`, `fs`/`fg`,
`dynamic_diagnostic`, `uniform_pick`) are allowed. The reader refuses the freeze when any of the following fails:

| Item | Requirement |
|---|---|
| Runtime | `process.check_binding` passes. The approved runtime is `APPROVED_COMPILE_IDENTITY_NOT_GPU_VALIDATED`, names the bound source/binary SHA and is the one the binding references. |
| Model | A JSON object with nonempty `inputs` (or `observations`) and nonempty `assumptions`. |
| Plans | Unique ids. One physical CSV per id: a byte-identical CSV under a second id is refused, and roles are the aliases. `config` exactly equals the fixed K config (N 2^21, d 16, F 256, 64 batches, 4 GPUs, 2 slots, L = 2K, warm-up 1, repeats 1, trace/verify/dump off, clocks on, sampling 10 ms). The CSV passes `process.check_plan` and `evidence.read_plan`. "Static" means the plan has no switch (per-GPU vectors and 0 allowed). Predictions are finite and positive. |
| References | 1410 everywhere for `reference_by_k`, 0 everywhere for `unlocked_by_k`. Each comes from its own K; no K borrows another K's reference. |
| Roles | Exactly the 12 (K, slack 5/10 %, mu 0/.02) combinations. Every role id field is present and is either a same-K plan or null. A null id requires `missing_reason`, either a string or `{field: reason}`. `static_pick`/`mean_control` must be static and `dynamic_pick` dynamic. |
| Orders | Blocks 1..5, each a permutation of all physical ids. |
| Tiny gates | Have the existing evidence keys. Before anything runs, each is checked with `evidence.validate_reference_gate` against the bound source/binary and its own K config. |
| Coverage | Exactly `{min_samples_per_gpu: 2, max_gap_ms: 100}`. |

## run_timing.py

```text
run_timing.py --freeze FILE --freeze-sha256 SHA --node-receipt FILE --node-receipt-sha256 SHA
              --nvidia-smi FILE --nvidia-smi-sha256 SHA --output NEW --budget-seconds N
              [--process-timeout-seconds 600] [--execute]
```

**Preview (the default).** It checks the freeze, the node receipt (the four GPUs, and every requested nonzero clock
supported on its GPU) and nvidia-smi. It prints the budget composition and writes nothing.

**Execute.** It refuses when the budget is below the predicted lower bound. Otherwise it walks
`block_orders["1"]`…`["5"]` once, in order, and for each entry:

1. `process.make_contract(stage="timing", freeze=<ref>, campaign_position={block, position, plan_id})`.
   - Environment and cleanup come from the capture helpers: reset clocks for exactly the allocated UUIDs.
   - Timeout is `min(ceiling, remaining budget - 9 s)`.
2. `process.run_contract(..., pre_launch_validator=gate)`. Warm-up and measurement run in that one process. The gate
   rechecks:
   - freeze bytes and every reference;
   - contract freeze and position;
   - previously completed positions against the frozen order;
   - plan SHA, original path and executed copy;
   - config, binary/source and node receipt.
3. `evidence.validate_run(wrapper, expected)`. The expected document is rebuilt from the freeze and includes:
   - stage `timing`;
   - `structure_sha256`;
   - `expected_argv`;
   - `node_gpus`;
   - that K's tiny gate;
   - the coverage policy.

   `expected.json` and `evidence.json` are kept beside the wrapper.

**Outputs.**

- `timing_status.json`: the frozen and actual order, each run's process status, actual application/wrapper exit codes,
  evidence status and measured window, and the budget composition.
- `block<B>/<NNN>/{contract_input.json, run/, expected.json, evidence.json}`.

**Failure handling.**

| Event | Action |
|---|---|
| Process failure: nonzero application/wrapper code, preflight refusal or timeout | Stop. The actual code and outputs are kept; status `TIMING_PROCESS_FAILED`. |
| Evidence rejection | Kept as `EVIDENCE_INVALID`. The fixed order continues; nothing is retried or replaced. Final status `TIMING_INCOMPLETE_EVIDENCE`. |
| Budget exhausted | Status `TIMING_BUDGET_EXHAUSTED`. |
| Exception | Status `TIMING_FAILED`. |

**Exit codes.** Only `TIMING_COMPLETE_PENDING_ANALYSIS` (all 5 blocks × every physical plan valid) exits 0. A preflight
STOP exits 2; any other final status exits 1. `formal_result` and `winner_declared` are always false.

## analyze_timing.py

```text
analyze_timing.py --freeze FILE --freeze-sha256 SHA --timing RUN_TIMING_OUTPUT --output NEW
```

**Checks, before any statistics:**

1. The freeze is valid.
2. Status is `TIMING_COMPLETE_PENDING_ANALYSIS` with the same freeze SHA.
3. Every run's block/position/plan equals the frozen order, covering all five blocks.
4. Each contract's position, freeze and plan match.
5. The wrapper contract copy is unchanged.
6. The stored `expected.json` equals the one rebuilt from the freeze and the contract's node receipt.
7. `validate_run` is recomputed (with the tiny gate) and must be VALID and equal to the stored `evidence.json`.

Wrapper evidence binds absolute paths, so analyse the timing tree in place.

**Statistics.** Per run, the measured (non-warm-up) window gives `time_ms` and `energy_j`. The analysis then calls
`paired_stats`. For every role (K, slack, mu):

- `plan_summary` for each role plan and the unlocked control, against that K's measured reference median;
  `D = (1 + slack) × median(T_ref)`.
- `fixed_pair` (3125 bootstrap resamples) for `dynamic_pick` vs `static_pick` and `dynamic_pick` vs `mean_control`.
  - A null role is reported as `MISSING_ROLE` with its reason.
  - A frozen `dynamic_diagnostic` is used only when `dynamic_pick` is null, and is labelled exploratory.
- `empirical_static_pool` over every timed static plan of that K (1410, unlocked and both mu picks included). It is
  descriptive, with no interval.

Primary is K8/16/32 at slack 5 %, mu 0. Slack 10 % and mu .02 are `secondary_sensitivity`.

**Also reported:**

- signed prediction errors per physical plan;
- late, zero and negative effects as measured;
- the pair count and the pointwise/unadjusted interval scope.

No benefit or MAPE gate is applied.

**Outputs.**

- `analysis.json`: status `TIMING_ANALYSIS_COMPLETE` (or `SYNTHETIC_TIMING_ANALYSIS`), with `formal_result` and
  `winner_declared` false.
- `observations.csv`.

## Budget composition (not a walltime guarantee)

With P physical plans (each predicted time `t_p`):

| Quantity | Value |
|---|---|
| Processes | 5P |
| Replays | 10P (1 warm-up + 1 measured per process) |
| Predicted replay time | 5 × 2 × Σ t_p |
| Declared initial-clock waits | the driver's 100 ms per replay, 10P × 0.1 s |

Not predicted: process start, ~10 GiB per GPU allocation and generators, workspace query, CUDA/NVML init, per-replay
CUDASTF context setup, the cleanup reset (≤ 5 s timeout) and CPU evidence validation including the tiny-gate
recomputation.

## CPU tests

```sh
cd research_spikes/dvfs_boundary_gpu_20261112/timing
python3 -B -m unittest discover -s tests -t tests -p 'test_*.py' -v
```

Six tests run on SYNTHETIC fixtures:

- **Process path.** The real `process.run_contract` launches a Python stand-in for the driver and a stand-in cleanup
  script. No GPU ELF is involved.
- **Evidence.** `validate_run` and the tiny gate are replaced by declared synthetic values. The plan, argv and plan
  readers are the real modules.

They cover:

- the complete 5-block path and its analysis;
- freeze gaps (8 cases);
- a process failure with exit 7;
- a wrong launch order, a swapped actual order and an edited evidence receipt;
- late and negative effects retained;
- the budget composition and its refusal.
