# Five-block timing and analysis: handoff to Codex

Date: 2026-11-13. Task: `research_spikes/CLAUDE_BOUNDARY_TIMING_TASK_20261113.txt`.

**Status: CPU implementation, 6 synthetic wiring tests pass. No real freeze or GPU output has been read.**

- **Not done in this block:** no upload, compile, GPU run or job.
- **Write scope:** only `timing/`. `capture/`, `executor/`, `auxiliary/`, `runner/`, `analysis/`, `model/`,
  `model_v2/`, `profiler_integration_*`, master/CRITERIA/paper are unchanged.
- **Read-only dependencies:**

  | File | SHA prefix |
  |---|---|
  | `run_contract.py` | 15725c54 |
  | `validate_evidence.py` | f5245636 |
  | `paired_stats.py` | 6921bb30 |
  | `run_capture.py` | ea3bcfe5 |

## Delivered

| File | Content |
|---|---|
| `campaign.py` | Freeze reader/rechecker: expected-document builder, measured-window extraction, budget composition. |
| `run_timing.py` | Preview or `--execute` of the five blocks via `process.run_contract(stage=timing)` + `evidence.validate_run`. |
| `analyze_timing.py` | Revalidation of the campaign, then `paired_stats`. |
| `README.md` | API, freeze schema, outputs, status/exit codes, budget composition. |
| `tests/` | Fixtures, 6 tests, `cpu_tests.log`. |
| `CPU_VALIDATION.json`, `SOURCE_MANIFEST.json` | Receipts. |

How it maps to the task:

1. **Execution.**
   - Default is preview.
   - The freeze, node receipt and nvidia-smi are caller path/SHA bound. The freeze has no self-reference.
   - Refused freezes: anything not FROZEN, an empty model or missing sources, a missing role, reference or order, a
     borrowed reference, a duplicate physical CSV, or a null role id without a reason.
   - One pass over the fixed order. Each plan is one `run_contract` process, with warm-up and measurement in the same
     process.
   - The `pre_launch_validator` checks the freeze, the plan, the config and the order.
   - Node/UUID cleanup and timeouts are the existing ones.
   - Nothing is reordered, dropped or appended.
2. **Evidence.**
   - Every run uses `evidence.validate_run` with that K's tiny gate and the coverage policy.
   - `expected.json`/`evidence.json` and the actual order are saved.
   - Only all 5 blocks × every physical plan valid gives `TIMING_COMPLETE_PENDING_ANALYSIS`.
   - Execution completeness is never called a win.
3. **Analysis.**
   - Checks come first: freeze, actual order, all 5 blocks, stored expected = rebuilt, and recomputed evidence =
     stored.
   - Strict deadlines use each K's measured reference median; feasibility is reported first.
   - Then: energy, signed prediction errors, and fixed dynamic/static and dynamic/mean-control pairs (3125
     bootstrap).
   - The descriptive strict static pool includes 1410, 0 and both mu picks.
   - Primary: K8/16/32, 5 %, mu 0. The others are secondary.
   - No benefit or MAPE gate. A late result gets no feasible saving.
4. **Tests.** Six tests:
   - the complete path;
   - eight freeze gaps;
   - a process failure with exit 7;
   - wrong launch order, swapped actual order and an edited receipt;
   - late/negative retention;
   - the budget.

   The real `run_contract` launches a Python stand-in. `validate_run` and the tiny gate are declared SYNTHETIC
   stand-ins.
5. **Budget.** Processes 5P, replays 10P, predicted replays 10 × Σ t_p, plus 10P × 100 ms initial-clock waits. Startup,
   allocation, context setup, cleanup and CPU validation are listed as not predicted. This is not a walltime.

## Interface points for the real freeze (small; no code outside timing/ changed)

1. **`missing_reason`.** It is required whenever any of `static_pick`/`dynamic_pick`/`mean_control`/`portfolio_pick` is
   null; a string or `{field: reason}` is accepted. The model_v2 draft writes it only when the dynamic pick is missing,
   so a null static, mean or portfolio pick needs a reason added in the freeze.
2. **`model` reference.** It must be a JSON object with nonempty `inputs` (or `observations`) and `assumptions`. The
   model_v2 `model_draft.json` satisfies this.
3. **Physical deduplication.** It is by CSV SHA, as in the model_v2 draft; aliases may remain as extra fields.
4. **Contract field.** Each timing contract carries an extra `campaign_position` field. `run_contract` accepts it, and
   the gate and the analysis use it.
5. **Node receipt lifetime.** Its `valid_until_utc` must cover every timing process: `run_contract.check_timeout`
   requires timeout + 8 s to fit the receipt for each run. The root's receipt TTL must therefore span the timing budget.
6. **Timestamp precision.** This may cause a false evidence rejection. Dynamic plans have switch rows, and the
   validator's switch-cost residual check could reject validly rounded 6-digit timestamps (see
   `auxiliary_integration_20261113/README.md`).
   - In that case the run is kept as `EVIDENCE_INVALID`, the fixed order continues and the final status is
     `TIMING_INCOMPLETE_EVIDENCE` (exit 1). Analysis then refuses.
   - Recovery is the separately declared CPU parser amendment that Codex already described, with new acceptance
     evidence in a separate tree. No rerun is involved.
7. **Absolute paths.** Wrapper evidence binds absolute paths, so analyse the timing tree in place, e.g. on the Lille
   NFS path after the job.

## Not verified

- Real `validate_run` on campaign-shaped timing output. The existing evidence tests cover the validator; this block's
  tests use stand-ins.
- Real node live-scope and clock checks: synthetic mode skips the live allocation.
- Any real freeze, any actual timing value and any prediction accuracy.

## H100

4259873 was Waiting at the 11:52 CET poll on 2026-11-13. The watcher continues, fetch only; there was no resubmission
and no queue change.

Writing in `timing/` is stopped.
