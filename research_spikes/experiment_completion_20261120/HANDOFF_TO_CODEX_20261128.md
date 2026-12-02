# Handoff to Codex: Boundary, E3, E1 (2026-11-28, all times CET)

**Ownership.** Codex keeps the master checklist and the paper. This file reports state, evidence paths and the next real blocker for each line. Nothing here changes a historical freeze or result.

## 1. Boundary five-block timing (Grid'5000 Lille, chuc)

**Status (2026-11-30): OAR 2253960 ran on chuc-8, started on time, and stopped in the startup diagnostic. No formal timing.**

**Details:** `dvfs_boundary_gpu_20261112/reservation_nov30_20261128/FAILURE_2253960.md`; evidence in `watch_2253960/fetch_000004/`.

**What ran:**

- The fixed-end budget check passed at 10:00:16, with 28,783 s remaining.
- The node probe and the K8 reference diagnostic executed normally (rc 0, 7765 ms, 9.90 kJ).

**Why it stopped:** the evidence was refused with "argv.json differs from expected exact invocation". This is a **code inconsistency**: the arguments are the same, in a different order.

- `runner/process/run_contract.py` builds argv as rows … slots-per-gpu, then propagation-steps and dense-steps.
- `runner/evidence/validate_evidence.py:expected_argv` puts propagation-steps and dense-steps first.
- The exact list comparison is used by `startup_diagnostic.py:132` and also by `timing/campaign.py:306` for every formal timing process.

**Consequence:**

- Every allocation fails deterministically.
- About 1 min of GPU time was used, and the job ended around 10:01.

**What I did not do:** no fix and no resubmission. The fix touches manifest- or freeze-bound files, and this rerun was ordered with no new build and no refreeze.

**Next blocker:** Codex (and the author) decide the fix and its re-binding. The options:

- make `expected_argv` use the runner's order;
- or compare the parsed key/value set;
- or reorder the runner.

After that, book the next window. Thu 12-03 or later is clear as of 11-28; Wed 12-02 13:30–16:30 is blocked by 2253530. Re-query before booking.

### Why 2251061 failed (2026-11-23)

- The reservation was 09:30–16:30 (7 h) on chuc-5.
- The job started at 10:10:12, about 40 min late. OAR applied REDUCE_RESERVATION_WALLTIME (6:19:48).
- The fixed-end entry checked the remaining time: 22,780.2 s against the required 24,175 s (24,100 + 75). It exited before any GPU work, as designed.
- Evidence: `research_spikes/dvfs_boundary_gpu_20261112/reservation_fix_20261120/watch_2251061/`.
- chuc-5 is still Dead on 2026-11-28.

### New window and submission

**State on 2026-11-28 08:37:**

- chuc-1, -2, -3 and -5 are Dead; chuc-4, -6, -7 and -8 are Alive.
- No boundary job is queued, running or finished; there is no `results_*` in the study directory.
- Usage for the coming days is 0 core-h.

**Window chosen:**

- This weekend is out: the deploy reservation 2253728 (bdjeffal) holds chuc-4 to chuc-8 from Sat 14:00 to Mon 09:00.
- **Requested: Mon 2026-11-30, 10:00–18:00, 8 h, one host, `cluster='chuc'`.** The start is one hour after that deploy ends, so the redeploy is avoided.
- An 8 h window absorbs a start delay of up to ~77 min.
- Quota: 256 of the 512 core-h daily limit. The window crosses neither 09:00 nor 19:00.

**Entry:** the validated fixed-end template with only two literals and the walltime changed: end `2026-11-30T17:00:00+00:00`, walltime 8:00:00.

| file | sha256 |
|---|---|
| `timing_nov30_1000.oar` | `d5be27ac…` |
| `reservation_deadline.py` | `acce7d55…`, unchanged |
| `submit_once_nov30.py` | `b561b712…` |

- **Unchanged science:** freeze `1bd0c280…`, binary `5bd6eaae…`, 66 plans, five blocks, 24,100 s budget plus 75 s margin, and the original analyzer (`run_allocation.py` → `analyze_timing.py`).
- **Directories:** local `research_spikes/dvfs_boundary_gpu_20261112/reservation_nov30_20261128/`; Grid'5000 `/home/jchen/g5k/boundary_fixed_end_20261128_nov30/` (new; nothing existing overwritten).
- **Submission:** made once by frontend `at` job 63 on Sat 11-28 at 10:05, when the 48 h window opened. There is no retry, and the script refuses to submit if a boundary job is already in flight.

**Receipt** (`reservation_nov30_20261128/scheduled_submission.json`):

- Submitted 2026-11-28 10:05:05 CET.
- `OAR_JOB_ID=2253960`, "Reservation valid --> OK".
- OAR record after acceptance: state Waiting, reservation Scheduled, start 2026-11-30 10:00:00 CET, walltime 28800 s (to 18:00), one host chuc-8.
- `usagepolicycheck -t` (2026-11-28 10:09): 11-30 chuc 256 h of 512 h, "No jobs flagged".
- chuc-8's next foreign reservation (2252802) starts at 19:05, after this window.

**Tracking:** a local detached observer runs `reservation_nov30_20261128/watch_monday.py` (PID 22785).

- From Mon 09:50 CET it runs the existing query- and fetch-only `watch_boundary.py --job-id 2253960` every 5 min into `reservation_nov30_20261128/watch_2253960/`.
- It never submits, cancels or analyses. The job runs the original analyzer itself.
- A dry `--once` poll on 11-28 returned state Waiting.

**2026-11-30 Codex follow-up.** The revised validator uses the runner's argument order and still checks the exact invocation. The Lille frontend replay accepted the original K8 evidence and confirmed parallel startup. The author approved the binding-only revision. OAR accepted 2254495, chuc-6, on 2026-12-02 from 10:00–18:00 CET, using freeze `a6a65c1f…`. The model, binary, 66 plans, deadlines, roles and five block orders are identical. The local watcher starts polling at 09:50 CET. See `dvfs_boundary_gpu_20261112/reservation_argv_fix_20261130/README.md`.

## 2. E3 (L40S Cholesky 32768/2048, Minerva)

**DEFT identity.**

- No snapshot of the published DEFT runs can be confirmed (`e3_deft/DEFT_PROVENANCE_20261121.md`).
- The published L40S Cholesky DEFT runs date from 2026-01-11. The nearest commits, a9bbd25 and bc5043a, have no 2% cap.
- The paper figure's CSV holds single runs, and some of its rows are absent from the surviving files.
- The comparator is therefore **DEFT-R, our adaptation**.

**DEFT-R** (`e3_deft/deft_r/`, `DEFT_R_MANIFEST.sha256`):

- **Base:** the working tree `scheduler.cuh` facb4f5e.
- **Patch:** `make_deft_r_patch.py` → `deft_r_scheduler.patch`, +106/−9.
  - The static entry-node trigger is replaced by the **model-time ready-task count at the task's earliest start on the selected device** being greater than 4.
  - Eq. (8) is evaluated once after device selection, as min{Slack, 0.02·T_baseline(d\*)}. The working tree evaluated it per device and kept the value from the last device evaluated.
  - A per-task decision log records the ready count, cap state, slack, baseline, effective slack, candidates feasible or rejected by slack or by the cap, and the previous and chosen MHz.
- **Unchanged:** the objective pow(E, w_E)·pow(T, w_T), the slack, short-task and transition rules, the Phase-3 selection order, HEFT, HEFT-G and HEFT-PT.

**CPU checks** (`e3_deft/deft_r/tests/`):

- **Contention unit test:** 15/15 branches pass, covering below, at and above the threshold, unprofiled INIT, tasks not yet submitted, and started tasks.
- **Candidate classification on the real profile:** with the cap on, 4 frequencies remain feasible per kernel (2475–2520 MHz). Without transition cost, the energy objective would request 2475–2490, not 2520. If the run stays all-2520, zero slack or the switching cost is also involved, and the decision log will show it.
- **Rank fallback:** exercised on 140 nodes (136 INIT and 4 `task N`), but it changes no task's slack. The working-tree value 0 is kept and does not affect the comparison.
- **Slack distribution:** 228 of the 816 tasks have zero slack.

**Build** (Minerva login node, `build_deft_r_minerva.sh`):

- It runs the exact three commands of the 281793 build, with the only change being the overlay include placed first.
- rc 0, with only pre-existing warnings.
- Binary `2bf32f57a17cb390…`; the DEFT-R strings are present.
- Log: `e3_deft/deft_r/build_deft_r_minerva.log`.

**Smoke, Slurm 304887** (`bundles/e3_deft_r_smoke/`, README there):

- **Inputs:** the paper harness's (profile `0c8d40da`, idle `72f312b5`, HEFT statistics `141897e4`, DOT `b2371adf`; `07-cholesky.cu` identical).
- **Correctness pass:** heft, R_time, R_energy, R_edp, R_ed2p, R_e2dp, HEFT-G and HEFT-PT.
- **Timed pass:** heft, R_energy, R_edp, HEFT-G, HEFT-PT; plus ours, `heft_k4_fmax` with the pinned stamp build.
- **Measurement:** the same monitor and `common_window_energy.py` for every item.
- **Checks:** S1–S5, with 2/2 wiring tests passing.
- **Status: completed** on neptune, 11-28 11:49–12:18 (28.8 min). The verdict is SMOKE_ISSUES (Slurm exit 1). Details: `bundles/e3_deft_r_smoke/RESULTS_304887.md`; raw data `results_304887/` with `RESULTS_304887.sha256` (272 files).
  - **S2 PASS:** all 12 timing windows (10 DEFT, 2 ours) are bracketed on **4/4 GPUs**. The maximum update bracket is 126 ms, and there are at least 1950 samples per GPU.
  - **S5 PASS:** ours passes verify, and the stamped window is bracketed.
  - **HEFT-G and HEFT-PT scheduling records:** 816/816 `TASK` lines in stdout in every run. HEFT-G puts every task at 2100 MHz; HEFT-PT runs DGEMM and DSYRK at 2100, DTRSM at 2115 and DPOTRF at 2085 MHz. `schedule.csv` is absent because of an rc 139 in process teardown after ELAPSED, in DEFT's own oracle code (281793 had one too).
  - **S1:**
    - heft, HEFT-G and HEFT-PT abort under `CHECK_RESULT=1` (rc 134): the paper statistics lack the POTRS-phase DTRSM of size 4196352.
    - The DEFT-R correctness runs pass.
  - **S3:**
    - The timed DEFT-R decision logs have 816/816 rows.
    - The `CHECK_RESULT=1` logs have 1344 rows: the check adds 528 tasks and shifts the ids by about 300, so those runs validate the numerics, not the policy.
  - **S4:** the DAG export was lost with the aborted heft correctness run. Substitute evidence: in the timed runs, all 5 DEFT items scheduled exactly the paper DOT's 816 profiled ids and symbols.
  - **DEFT-R behaviour:**
    - **R_energy:** cap active in 713/816 tasks, ready-count median 11, 228 zero-slack tasks. Chosen frequencies: 2520 ×773, 2415 ×36, 2475 ×6, 2490 ×1.
    - **R_edp:** all 816 tasks at 2520.
    - **Explanation from the decision rows:** zero-slack tasks always run at 2520. Under the cap only 2475–2520 are feasible, and the tasks stay at 2520 when coming from 2520. That is consistent with the transition cost (an inference; the cost is not logged).
  - **Single timed runs (diagnostic only):**
    - ours heft_k4_fmax: 3062 ms, 1451 J;
    - R_energy: 3109 ms, 1448 J;
    - R_edp: 3079 ms, 1453 J;
    - DEFT heft: 3623 ms, 1331 J (the paper's HEFT took about 3.0 s; not investigated);
    - HEFT-G: 3821 ms, 1387 J;
    - HEFT-PT: 3850 ms, 1411 J.

**Formal bundle after the smoke** (`bundles/e3_deft_r_formal/`, README there; synced to Minerva, manifest and tests 2/2 OK):

- DEFT-R for every DEFT item, the 8 paper configurations, and a separate DEFT `CHECK_RESULT=1` pass.
- Our side pinned to `a07a5110…` with `--window-stamps` (288286 READY_TO_PIN).
- The same monitor and estimator for both systems; 5 blocks, r = 1.
- Best feasible DEFT is chosen among the native objectives only; the baseline-pool best and the equal-time view are reported separately.
- **Estimate:** ~3.3 h; limit 5 h.
- Step 0 requires `bundles/e3_deft_r_smoke/SMOKE_ACCEPTED.txt`. Codex recorded acceptance before submitting 305518.

**Formal-bundle changes before submission** (resynced; manifest OK; CPU wiring 2/2 on Minerva):

1. **Step 2a.** One HEFT calibration under `CHECK_RESULT=1` (the 281793 A0 step). Its statistics and DAG are used only in the `CHECK_RESULT=1` correctness pass; timed items keep the paper inputs.
2. **Declared validity rule.** A DEFT block is valid with rc 0, or with rc 139 after ELAPSED (flagged `post_window_crash`). It also needs 816 scheduling records and a window bracketed on 4 GPUs. On the smoke's timed data, all items are valid, and HEFT-G and HEFT-PT are flagged.

**Outcome.** The submitted bundle completed as 305518. See the acceptance and analysis record below.

**Retained limits:**

- The patched build was slightly slower than the frozen one in 288286 (disclosed, not flagged).
- The L40S energy counter updates every ~100 ms.
- The ready count is our model-time interpretation of "instantaneous".

## 3. E1 and the finished E3 timestamp check

**E1, 288073.** Closed. The writing package is `handoff_for_writing_20261121/` with `SHA256SUMS`:

- `RESULTS_288073.md`, with its denominator table;
- `PER_BLOCK_TIME_ENERGY_288073.csv`, 25 rows;
- `PREDICTIONS_ALL_PLANS.csv` and the analyzer text and JSON.

Both models are judged against the job's common measured reference, each with its own deadline outcome. 281794 stays a separate campaign. **Next blocker:** none on the experiment side; the files need to be passed to the writing agent.

**288286.** READY_TO_PIN, pin recorded in `e3_window_stamps/PIN_E3_OUR_SIDE.json` and now wired into the formal bundle and the smoke.

- The patch-build observation stays disclosed (`bundles/e3_stamp_check/RESULTS_288286.md`): about +0.45/+0.77% time against the frozen build, unflagged.
- The ~100 ms counter-update limit stays stated.
- **Next blocker:** none.

## 2026-11-29 Codex acceptance and submission

The original 304887 verdict stays SMOKE_ISSUES. The source identified by the smoke binary manifest prints elapsed time after context finalisation. The reviewed analysis reproduced the original timed windows from raw inputs and checked all 816 task identities. The formal run starts with the new verification-only statistics calibration. HEFT and all five native DEFT-R checks must pass before timing. Only HEFT-G and HEFT-PT can retain a flagged timed rc 139 with the completed window and four-GPU coverage. Either oracle must independently pass numerical verification with rc 0 to enter the baseline ranking.

The acceptance receipt is `bundles/e3_deft_r_smoke/SMOKE_ACCEPTED.txt`. Manifest, binaries and CPU checks passed on Minerva. Slurm **305518** ran on **neptune** from **2026-11-29 16:57:11 to 19:02:58 CET** and exited 0. Submission and retrieval records are under `e3_deft_r_acceptance_20261129/`.

## 2026-11-30 Codex E3 analysis recheck

The five-block analyzer returned `E3_TIMING_ANALYSED`. The local recheck reproduced the archived JSON and text byte for byte. All five native DEFT-R items and DEFT HEFT have five valid blocks. HEFT-G has an invalid block 3 and is excluded from ranking. HEFT-PT retains the flagged post-window crashes in all five blocks. All three of our frozen picks meet their strict deadlines by median runtime, with 5/5, 5/5 and 4/5 strict paired blocks. Relative to the lowest-energy feasible native DEFT-R mode in this run (`D_R_energy`, 1456.5 J), they save 6.05%, 9.06% and 7.96% at 5%, 10% and 15% slack. This comparison covers the measured L40S Cholesky shape and the declared comparator pool.

The paper now includes the E3 setup in Table 2, the comparison in Section 5.1, and the measurement details and per-budget values in Appendix D.2. The rebuilt PDF was checked for layout, overflow and unresolved references.

## 2026-12-02 Claude: checkpoint file list for review (nothing staged)

Branch `region-planner-checkpoint-20261202` was created from `445a52eb12`. Nothing is staged, committed or pushed.

The file list, the shared-source versions per build and the dependency gaps are in `../region_planner_checkpoint_20261202/CHECKPOINT_FOR_CODEX.md`. Raw data and binaries are archived outside git in `/Users/chjing/Documents/region_planner_archive_20261202/`.

Three findings need Codex's decision:

- **Boundary 2254495 ran code that differs from the local top-level copies.** The differing files are `model_v2/{model,prepare}.py`, `timing_integration_20261113/glue.py` and the revised validator. The authoritative copies are in `boundary_2254495_deployed/`.
- **Boundary and the E4 GCN probe compiled `planned_graph_ctx.cuh` d1a9129b.** That version is in no git commit; a copy is in `shared_source_snapshots/`.
- **The 2254495 watcher (PID 19097) never woke.** The job ended at 14:08 CET with all exit codes 0. A copy of the remote directory is in the archive.
