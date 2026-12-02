# DEFT-R smoke: L40S Cholesky 32768/2048 (2026-11-28)

This is a smoke run, not formal data. It checks the DEFT-R build and both measurement windows before Codex runs the formal five-block E3 comparison. No plan is selected from it.

## DEFT-R: what it is

**DEFT-R is our adaptation of DEFT, not the DEFT artifact.** The published L40S Cholesky DEFT runs (2026-01-11) cannot be tied to a confirmable snapshot, and most likely had no cap (`../../e3_deft/DEFT_PROVENANCE_20261121.md`).

DEFT-R is therefore the DEFT working tree (`scheduler.cuh` facb4f5e, which built 281793) with one policy change, made to match the paper: the Eq. (8) contention trigger.

| item | paper (ICS'26 §3.2.1–3.2.2) | working tree facb4f5e | DEFT-R |
|---|---|---|---|
| trigger | instantaneous number of ready tasks > number of GPUs | static number of DAG entry nodes (always on here) | ready-task count at the decision point (below) > 4 |
| cap | ΔT ≤ min{Slack, κ·T_baseline(i,d\*)}, κ = 2% | same formula, but evaluated per device inside the device loop; the value left over from the last device evaluated is used | evaluated once after device selection, with T_baseline of d\* |
| baseline time | predicted time at maximum frequency on d\* | same | same |
| decision point | when task i is scheduled | — | the model-time earliest start of i on d\* |
| objective | ED^βP family: pow(E, w_E)·pow(T, w_T) | unchanged | unchanged |
| slack, short-task, transition and selection-order rules | §3.2 | unchanged | unchanged |
| HEFT-G / HEFT-PT | §6.1 | `heft_oracle_global` / `heft_oracle_pertask` | unchanged |
| rank fallback (`global_avg`) | — | 0 (commits: 1) | unchanged (0) |

**Ready count.** CUDASTF calls the scheduler when a task is submitted, before execution. The only observable "instant" is therefore the scheduler's model time line. Ready at time t means a profiled task that:

- has not started by t, and
- whose profiled predecessors have finished by t.

Explicitly placed INIT tasks count as available at 0. Tasks not yet submitted are counted once all their profiled predecessors are scheduled. This interpretation is ours and is stated as such.

**Rank fallback.** It is exercised on 140 DAG nodes (136 INIT and 4 `task N`). Changing its value between 0 and 1 changes no task's slack (`../../e3_deft/deft_r/tests/cpu_rank_fallback_check.log`), so it does not affect the comparison.

## Identities

- **Sources:**
  - `../../e3_deft/deft_r/` (`DEFT_R_MANIFEST.sha256`; Minerva `e3_deft_r/`);
  - overlay `scheduler.cuh` `77364553…` and `deft_r_contention.cuh` `438fa89f…`;
  - patch `deft_r_scheduler.patch` (106 additions, 9 deletions).
- **Build:** `build_deft_r_minerva.sh` runs the exact three commands of the 281793 build. The only change is the overlay include directory placed before `cudax/include`. Binary `2bf32f57a17c…`.
- **Inputs:** the paper harness's `cholesky_power.sh` inputs, from Minerva `/data/users/chjing/cccl/cudax/examples/stf/linear_algebra`.
  - Profile `L40S_2048_profile.csv` `0c8d40da…`.
  - Idle profile `72f312b5…`.
  - HEFT statistics `141897e4…`.
  - DAG `cholesky_32768_2048.dot` `b2371adf…`. `07-cholesky.cu` is identical (`eafaca10…`), so the DOT ids match.
- **Ours:** `PIN_E3_OUR_SIDE.json`:
  - stamp build `a07a5110…` with `--window-stamps`;
  - runner `9cdf2211…`;
  - plan `heft_k4_fmax`.
- **Common:** `gpu_monitor.py` `b044f8f7…` at 10 ms on 4 GPUs, and `tools/common_window_energy.py` `a670a2a3…`.

## Steps (`run_smoke.sh`)

1. **Correctness,** `CHECK_RESULT=1`. Items: heft, the five DEFT-R objectives (R_time (0,1), R_energy (1,0), R_edp (1,1), R_ed2p (1,2), R_e2dp (2,1)), HEFT-G (energy) and HEFT-PT (energy).
   - HEFT also exports the DAG, which is compared with the paper DOT.
   - The DEFT-R items write `decisions.csv`: one row per task with the ready count, cap state, slack, baseline, effective slack, candidates feasible or rejected by slack or by the cap, and the previous and chosen MHz.
   - The oracles write their schedule.
2. **Timing,** `CHECK_RESULT=0`: heft, R_energy, R_edp, HEFT-G, HEFT-PT.
3. **Ours:** `heft_k4_fmax`, one verify process, then one timed process (1 warm-up and 1 measured replay), with stamps.
4. **Analysis:** `analyze_smoke.py`, checks S1–S5. An all-maximum-frequency outcome is reported as measured and explained from the decision rows.

**Expected time:** ~40 min; limit 1:15, `--no-requeue`. Wiring tests: `tests/run_wiring.py`, 2/2.
