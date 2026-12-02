# Blackwell Cholesky private CPU chain, v2: handoff to Codex

Date: 2026-11-12. Task: `research_spikes/CLAUDE_BLACKWELL_CHAIN_TASK_20261112.txt`, Codex v1 review, items 1–6.

**Scope.** This round was CPU only:

- Nothing was uploaded or compiled.
- No GPU run, real freeze or job submission took place.
- No shared tool, simulator, SM file or paper was modified.

**Where things are.**

- v2 lives in `research_spikes/blackwell_cholesky_20261112_v2_cpu/`. It was copied from v1, then changed.
- v1 (`blackwell_cholesky_20261112_cpu/`) is unchanged. `shasum -c NEW_SOURCES.sha256` still passes.

**Status.** The six gaps are closed on CPU with SYNTHETIC data. The real-format contracts were also checked against real L40S 281794 files (section 8). This is **not ready to run**; section 10 lists the gates.

## Identity

| File | Content |
|---|---|
| `SNAPSHOT.sha256` | The delivered version: 40 files (tools, scripts, plans). Its sha256 starts with 3e841a64. |
| `V2_SOURCES.sha256` | Every v2 file, including tests, diffs and base. |
| `BASE_SOURCES.sha256` | Base sources, as in v1. |
| `diffs/base_to_v2/` | Diffs from each shared base tool. |
| `diffs/v1_to_v2/` | Diffs from v1. |
| `tests/last_run_20261112.log` | Full output of the final test run. |

Key tool hashes (prefixes):

| File | sha256 prefix |
|---|---|
| `tools/campaign.py` | a12ea698 |
| `tools/gen_plans.py` | 5a0236c2 |
| `tools/gen_controls.py` | a9e694f6 (new) |
| `tools/snapshot.py` | 1ec21dd5 (new) |
| `tools/calibrate_chol.py` | 5f98f420 |
| `tools/freeze_chol.py` | 3d7177d8 |
| `tools/analyze_chol.py` | a1555ad5 |
| `tools/admit_memory.py` | b9d9f9a8 |
| `tools/budget.py` | b889fe36 |
| `scripts/run_chol_blackwell.sh` | 1599ce19 |
| `scripts/run_chain_blackwell.sh` | 013f4802 |
| `tools/copy_source.py` | 8ef99a73 (unchanged from v1) |
| `tools/memory_estimate.py` | 5fb9fa05 (unchanged from v1) |

**Plans.**

- The v2 plan sets were regenerated with the final tools. All 19 CSVs are **byte-identical to v1**.
- Only `generation_record.json` is new: version `v2`, the extended tree identity, and `supersedes` pointing at the v1 record by path and sha. The v1 nominal records were not rewritten.
- The new controls are a separate family (`ctl`), generated inside the job (item 4).

## Item 1. Numeric records (`freeze_chol.check_verification`, `check_raw`)

**Verification records.** There must be exactly one file per iteration (`verification_0`, `_1`, `_2`). Each must have:

- `status=PASS`
- `diagonal_ok=true`
- `skipped_tasks=0`
- integer `positions` > 0
- finite `backward_error`, `threshold` and `sampled_scaled_residual`, with `threshold > 0` and `0 <= backward_error <= threshold`

A missing field fails. A summary PASS alone is never accepted.

**`raw_runs.csv`.** The rows must be exactly these, in order, with batch 1 and finite positive values; duplicate, missing or misnumbered rows STOP:

- materialization: `(0 warm-up, 1, 2)`
- timing: `(0 warm-up, 1)`
- calibration: `(0, 1, 2)`

**Reproductions from the review that now STOP:**

- FAIL + `diagonal_ok=false` + small residual under a summary PASS;
- a duplicated iteration 1.

## Item 2. Calibration coverage and receipt (`calibrate_chol.compute` / `verify_receipt`)

**Coverage.**

- `region_runs.csv` must hold exactly one row per (measured iteration 1 and 2, replay 0, region) for all 816 singleton regions.
- Each row's GPU must equal the plan's region GPU.
- Each `execution_ms` must be finite and positive.
- Duplicate, missing, foreign or warm-up rows are a STOP. The real executor records region times for measured replays only (`planned_cholesky.cu` ~L2150); this was checked on real 281794 files.

**Other checks.**

- `raw_runs` must be exactly iterations 0/1/2.
- `run_log` must contain only the calibration plan, with exit 0.
- The runner sha must equal the snapshot's.

**Receipt.** `calibration.json` carries a receipt: paths and sha256 of

- the admitted plan
- the plan the runner used
- summary
- `raw_runs`
- `region_runs`
- `logical_tasks`
- `task_regions`
- environment
- `run_log`

**At freeze and control generation.**

1. The receipt files are re-read and hashed.
2. The factors are recomputed with the same `compute()`.
3. Any difference is a STOP. The JSON's binary, name, transport and factor fields are never trusted alone.

The declared approximation is unchanged: the singleton factor is applied at all clocks, and nothing is fitted.

## Item 3. Cost inputs (`campaign.COST_INPUT_GLOBS`, `tree_identity`, `platform_fingerprint`)

**Bound files (137).** Every file `platforms.blackwell` reads:

- shape workers `*.csv` (the source of the grid);
- ops workers `*.csv`;
- `idle_default_clocks.csv` and `idle_locked_max.csv`;
- staged transfers;
- every `profiles_granite_tile*/task_frequency_summary.csv` (the loader scans them all).

A missing group is recorded as `MISSING`.

**Derived values.** The fingerprint also records:

- idle default / locked power;
- switch and launch constants;
- the transfer fit;
- a digest of every curve point.

**Where it is checked.** The generation records carry it. The snapshot and the freeze recompute it. `BW_CPU_TREE` selects the CPU tree.

**Reproduction.** The review's case (locked idle +50 W with unchanged v1 cost hashes) now STOPs at chain entry and at the freeze. So does a missing staged transfer file. Both tests use private symlink trees; the shared tree is only read. An identical private tree is accepted, which shows the STOPs are not path artefacts.

## Item 4. Same-cut controls (`gen_controls.py`, freeze control selection)

**Cut fingerprint.** `campaign.cut_fingerprint` hashes the (task, symbol, region, GPU) rows of a plan. The executor launches each GPU's regions in id order, so equal fingerprints mean the same placement, regions, lanes and order; only the clocks may differ.

**`gen_controls.py`.** It runs inside the job after the calibration and before materialization. For every distinct k=2, non-default cut of the admitted heft and own plans, it copies the plan and changes **only the frequency column**:

- f_max;
- per budget, the calibrated lowest-energy feasible uniform clock on the 10-point grid;
- per budget, the per-GPU static clocks, by `search_static`'s coordinate descent from that uniform clock.

Controls identical to an admitted plan are not written; the record names the plan they equal. The new plans form family `ctl`, which is admitted (actual capacity) and materialized like the others. The record carries the calibration and snapshot hashes, the search cost and the tree identity.

**Freeze.** For each budget, the controls are taken from the pool with the **selected plan's fingerprint**:

- the f_max plan on that cut;
- the lowest frozen-energy feasible uniform plan;
- the lowest frozen-energy feasible static plan;
- for an island, its `dpmean`, which is checked to be on the same cut.

**Checks** (all STOP):

- The executor's own task → region → GPU map (`task_regions.csv`, `region_handles.csv`) must equal the plan's fingerprint.
- A missing same-cut control.
- A selected plan that is default or k≠2.

`ctl` plans are controls only; they are never returned as roles.

**Synthetic outcome.**

- 3 cuts: HEFT f_max (762 regions), HEFT island (768), owner (137).
- 253 simulations.
- 1 new plan: `ctl_heft_k2_dp_s5_uniform_s15` (2182 MHz on the 768-region island cut).
- The other 20 controls equal existing plans. The HEFT island's f_max-on-cut is `heft_k2_dpmean_s5`. On the owner cut, `own_k2_fmax` and `own_k2_dpmean_s10` (2182) are the controls.
- On this grid, the same-cut uniform/static controls at 5 % and 10 % are the f_max plan of that cut. This is the declared candidate space.

**Analyser.** For each role it now prints separately:

- the **placement / cut effect**: the cut at f_max vs the reference;
- the **clock effect on the fixed cut**: the role vs the f_max of its cut.

## Item 5. Global interleaving (freeze `timing_order`, runner `PLAN_ORDER`, analyser)

**Freeze.** It writes `timing_order_block_<b>.csv` (index, family, plan, csv): one seeded permutation of all timed physical plans across families per block. The seed is `blackwell-cholesky-v2-block-<b>`. Deduplication and owner families are kept.

**Runner.** In `PLAN_ORDER` mode it runs exactly that order in one call per block. It writes:

- `run_log.csv` (index, plan, family, start/end UTC, exit code) for every run;
- the token `order=frozen:<sha256 of the order file>`.

**Analyser.** It requires:

- `run_log` to equal the frozen order item for item, with exit 0 and sequential times;
- the order file to equal the freeze record;
- the run directories to be exactly the timing set.

Five blocks remain the paired units.

**Tested STOPs:** swapped order, a missing run, a duplicated run, a seed instead of the frozen order, and an order file edited after the freeze.

## Item 6. Entry snapshot (`snapshot.py`, chain step S)

**At chain entry**, `snapshot.py verify` checks:

- `SNAPSHOT.sha256`, with no unlisted file allowed in tools / scripts / plans;
- the CPU tree against every family's generation record;
- the binary's full sha256;
- for a real run, `BUILD_MANIFEST` with `binary_sha256` equal to that binary. Without it only `SYNTHETIC=1` proceeds, and the result is labelled so.

It writes `snapshot.json`, including the runner and chain sha256.

**Later steps.** `calibrate`, `gen_controls`, `freeze` and `analyze` each re-run `snapshot.check`. The analyser also requires the freeze's snapshot. Every `environment.txt` carries `runner_sha256`, and the calibrate / freeze / analyse steps compare it with the snapshot's.

**Pending.** The real sm_120 binary and header dependency binding still waits for the private build. Nothing claims it is verified.

**The v1 "wrong runner sha" test** only tested the binary sha. It is renamed to "runner refuses a binary given by a sha prefix / whose sha differs". New controls that really change the scripts:

- runner edited after the snapshot (STOP at chain entry);
- analyser edited after the snapshot;
- an unlisted tool added;
- materialization by another runner script;
- a timing block by another runner script;
- a real entry without a build manifest;
- a build manifest of another binary.

## 7. Tests

```
cd research_spikes/blackwell_cholesky_20261112_v2_cpu
TMPDIR=<scratch> python3 tests/test_negative_controls.py      # 47/47 controls behaved as required, ~130 s
python3 -I tools/budget.py
/bin/bash -n scripts/*.sh
```

**What the suite runs.**

- The whole chain runs end to end on SYNTHETIC data, three times: the base run, a study copy, and a tight-capacity run.
- The fake executor now writes `planned_cholesky`'s formats:
  - all verification fields;
  - measured-only `region_runs` with the `replay` column;
  - `region_handles.csv`;
  - `VERIFY_COPYOUT_*` tasks in verify mode.

**Groups.**

| Group | Count |
|---|---|
| Baseline (passes: chain, freeze, analysis) | 3 |
| 1. Numeric records | 7 |
| 2. Calibration | 7 |
| 3. Cost inputs | 4 (including one identical-tree acceptance) |
| 4. Same-cut / structure / fixed controls | 4 (missing f_max on the island's cut, executor map, extra non-verification task, one-GPU control) |
| 5. Order | 5 |
| 6. Snapshot / runner / build | 10 (including one passing chain from a study copy) |
| v1 regressions on distinct paths | 7 (transport, copy-source mismatch, GPU count, GiB unit, timing before the freeze, SYNTHETIC flag, admission exclusion of the k=1 plans recorded and not timed) |

**Limits.**

- Synthetic copy-source MATCH holds by construction, because the fake uses the model's copy log.
- macOS stubs do not prove the Linux, OAR or granite run.

## 8. Checked against real executor files (L40S 281794, read-only)

| Check | Result on the real files |
|---|---|
| `check_verification` | Accepts the real records (`status` / `diagonal_ok` / `skipped_tasks` / `positions` present). |
| `check_raw` | Accepts materialization 0/1/2 and timing 0/1. |
| Calibration coverage | Exact on step1b: 0 duplicated, 0 extra, 0 missing over iterations 1 and 2. |
| Structure fingerprint | Executor map equals the plan for `heft_k4_fmax`, `heft_k4_dp_s5` and `own_k4_dp_s10`. |

**A bug found and fixed here.** In verification mode the executor adds 136 `VERIFY_COPYOUT_*` tasks (ids ≥ 816) to regions. A naive fingerprint would have stopped every real freeze. They are now excluded, and any other extra task is a STOP (tested).

## 9. Budget (`plans/budget.txt`; replay-time indication, not walltime)

| Bound | Processes | Replays | Predicted replay time |
|---|---|---|---|
| Lower: no new ctl plan, 4 timed plans | 37 | 89 | about 0.98 h |
| Upper: 3 cuts × 7 ctl plans, 19 timed plans before deduplication | 133 | 302 | about 3.06 h |

The synthetic run needed 1 ctl plan and timed 6 physical plans.

Control generation inside the job costs about 250 simulations, about 12 s on this laptop.

## 10. Still open

1. **sm_120 private build of `planned_cholesky`.**
   - Snapshot the sources: the local `planned_cholesky.cu` and `planned_graph_ctx.cuh` have uncommitted changes.
   - Write a build manifest with `binary_sha256` and the include manifest, and pass it as `BUILD_MANIFEST`.
   - Verify that the binary supports `--transport staged`, `--publish none`, `peer_copies.csv` and the file formats above.
2. **CPU tree on the node** (`BW_CPU_TREE`). It must reproduce the 137 cost hashes, the simulator, the input and the platform fingerprint of the v2 records; otherwise the snapshot STOPs.
3. **Granite environment.** Confirm `sudo-g5k`, the `nvcc` / NVML library path, and the `nvidia-smi` identity fields.
4. **In-job only.** Actual memory.total, staged transport, copy-source agreement, calibration and timing.
5. **Declared approximations, kept as they are:**
   - the singleton factor at all clocks;
   - ctl scoring without executor copy-order edges; the freeze re-scores everything with its own edges;
   - the mean-clock control remains the generator's `dpmean`;
   - run_log times have 1-second resolution.

**Scientific reading (decided).** Island gains are gains within the 10-point candidate space. They do not imply superiority over unmeasured finer static clocks. The owner f_max placement effect is reported separately from the same-cut clock effect. Late and no-saving results are kept as they are.

## H100 and file state

- **H100 4259873.** Waiting at every poll, the last at 21:12 CET. The watcher continues and only fetches. No resubmission or queue change was made.
- **File state.** No process reads this directory. This block is closed for writing until Codex's review.
