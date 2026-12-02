# DEFT-R smoke: results of Minerva Slurm 304887

## Run and raw data

- **Job:** node neptune, 2026-11-28 11:49:13–12:17:59 CET (28 min 46 s), Slurm state FAILED, exit 1. The exit code is the smoke analyzer's verdict (SMOKE_ISSUES), not a job crash.
- **Step 0:** all identities passed (DEFT-R binary `2bf32f57…`, DEFT-R manifest, bundle manifest, stamp binary, runner, monitor, `07-cholesky.cu`).
- **Raw data:** `results_304887/`, a byte copy from Minerva, plus `slurm-304887.*.log` and `RESULTS_304887.sha256`.
  - Every item keeps its stdout, stderr, rc and process epochs, and all 4 `power_gpu*.csv` monitor traces.
  - Every DEFT-R item keeps `decisions.csv` and `decisions.csv.rank_fallback.csv`.
- **Analyzer output:** `results_304887/analysis.txt` and `analysis/` (per-window estimator files).

## S1–S5 as declared, and what each finding means

| check | result | finding |
|---|---|---|
| S1 process / numerics | ISSUE | **heft, HEFT-G and HEFT-PT with `CHECK_RESULT=1` abort (rc 134)** after the factorisation window: `Task 'DTRSM' with size 4196352 not provided in stats file`. The paper harness's HEFT statistics cover only the factorisation, not the POTRS-phase tasks the check submits. **Timed HEFT-G and HEFT-PT exit 139** after `[PDPOTRF] ELAPSED` is printed, in process teardown, before the oracle destructors print their statistics. This is DEFT's own oracle code, unchanged by DEFT-R; 281793 had one such exit. The 5 DEFT-R correctness runs pass (rc 0, no `[POTRS] RESIDUAL` failure line), as do timed heft and the timed DEFT-R items. |
| S2 windows | **PASS** | All 12 timing windows (10 DEFT, 2 ours) are bracketed by counter-update points **on all 4 GPUs**. The table below has the details. |
| S3 decision logs | ISSUE, expected-value error | The timed DEFT-R items have **816/816 rows**. The `CHECK_RESULT=1` items have 1344 rows: the check adds 528 POTRS-phase tasks and shifts the factorisation ids by about 300, so the paper DOT no longer matches. 986 tasks then get "unknown → slack 0" and run at 2520. **The correctness runs validate the numerics, not the policy.** |
| S4 DAG identity | ISSUE: export missing | The DAG export was attached to the heft correctness run, which aborted. **Substitute evidence from the timed runs:** for heft, R_energy, R_edp, HEFT-G and HEFT-PT, the set of 816 scheduled task ids and their symbols **equals the profiled node set of the paper DOT exactly** (0 mismatches). |
| S5 ours | **PASS** | `heft_k4_fmax` with the pinned stamp build: verify PASS; 2 stamped windows per process, measured window bracketed. |

### Timing windows: four-GPU coverage (S2 detail)

| window | GPUs | status | E_B (J) | E_A (J) | A−B | max bracket | samples/GPU (min) |
|---|---|---|---|---|---|---|---|
| ours timed | 4 | OK | 1451.4 | 1467.2 | +1.09% | 105.5 ms | 1950 |
| ours verify | 4 | OK | 1488.5 | 1503.8 | +1.03% | 105.9 ms | 2414 |
| timed heft | 4 | OK | 1330.5 | 1323.3 | −0.54% | 107.3 ms | 5686 |
| timed R_energy | 4 | OK | 1448.4 | 1441.1 | −0.51% | 108.9 ms | 7083 |
| timed R_edp | 4 | OK | 1452.9 | 1458.8 | +0.41% | 103.2 ms | 5987 |
| timed HEFT-G | 4 | OK | 1386.7 | 1380.7 | −0.44% | 100.1 ms | 5538 |
| timed HEFT-PT | 4 | OK | 1411.1 | 1397.2 | −0.99% | 110.2 ms | 4884 |
| verify R_time / R_energy / R_edp / R_ed2p / R_e2dp | 4 each | OK | 1473.1 / 1376.5 / 1451.4 / 1453.7 / 1446.1 | | −1.77% … +0.66% | ≤ 125.7 ms | ≥ 4590 |

- **Verify windows that do not exist.** The aborted correctness runs of heft, HEFT-G and HEFT-PT printed no ELAPSED, so they have no window. They are not timing items.
- **`monitor.err`.** Every non-empty `monitor.err` holds only pynvml's `nvmlShutdown` exception at SIGTERM, after the data is written, the same as in 288286.

### Scheduling records of HEFT-G and HEFT-PT

- **`schedule.csv` is absent** because the destructor that writes it is never reached (rc 139).
- **The per-task scheduling records are complete in stdout:** 816 `TASK '…' ID=… -> Dev …` lines in every HEFT-G and HEFT-PT run (verify and timed). Their ids equal the paper DOT's ids in the timed runs.
- **HEFT-G** sets every task to **2100 MHz** (824 frequency lines; device-wide uniform).
- **HEFT-PT** sets frequencies per kernel: DGEMM and DSYRK 2100, DTRSM 2115, DPOTRF 2085 MHz (680 / 120 / 16 lines).

## DEFT-R decisions (timed runs; reported as measured)

| objective (w_E, w_T) | cap active | ready count [min, median, max] | zero-slack tasks | rejected by cap / by slack | chosen MHz |
|---|---|---|---|---|---|
| R_energy (1, 0) | 713/816 | [1, 11, 39] | 228 | 54,242 / 61,789 | 2520 ×773, 2415 ×36, 2475 ×6, 2490 ×1 |
| R_edp (1, 1) | 719/816 | [1, 11, 39] | 228 | 54,599 / 61,789 | 2520 ×816 |

**Why the frequencies are almost all at maximum (R_energy):**

- The 228 zero-slack tasks are always at 2520. This matches the CPU count of 228 from the paper DOT.
- In each of the 516 cap-on tasks with slack, only 4 candidates (2475–2520) are feasible; 509 of them stay at 2520, coming from 2520.
- Without transition cost, the CPU check has the energy objective pick 2475–2490. Staying at 2520 is therefore *consistent with* the transition cost and energy outweighing the sub-2% energy difference. This is an inference: the transition term is not logged separately.
- Of the 72 cap-off tasks with slack, 36 chose lower frequencies (mainly 2415).

**R_edp:** the time factor makes 2520 the best of the feasible set in every task.

**The rank fallback** is used on INIT ×408 and on the 4 `task N` nodes ×2 each. By the CPU check it does not change any slack.

## Timed single runs: diagnostic only, not formal, n = 1

| item | ELAPSED (ms) | energy B (J) |
|---|---|---|
| ours heft_k4_fmax (stamp build) | 3062.1 | 1451.4 |
| DEFT-R R_energy | 3109.0 | 1448.4 |
| DEFT-R R_edp | 3079.1 | 1452.9 |
| DEFT heft (control) | 3623.0 | 1330.5 |
| HEFT-G energy (control) | 3820.7 | 1386.7 |
| HEFT-PT energy (control) | 3849.7 | 1411.1 |

**DEFT heft is slow here.** It runs at 3623 ms, against about 3.00 s for HEFT in the paper's January data. This is one run; the cause is not investigated. Codex should note it when reading the formal results.

## Consequences applied to `../e3_deft_r_formal/` (before any formal timing)

1. **Correctness pass:** a new step 2a runs one HEFT calibration under `CHECK_RESULT=1` (`CFG_heft_calib`, the 281793 A0 step). Its statistics and DAG replace the paper statistics and DOT **only in the `CHECK_RESULT=1` pass** (`run_deft`). Timed items keep the paper inputs.
2. **Validity rule** (`analyze_e3.py deft_rows`), declared now:
   - A DEFT block is valid with rc 0, **or** with rc 139 after ELAPSED was printed (all GPU work done) and flagged `post_window_crash`.
   - In both cases it also needs **816 scheduling records** (decision-log rows or stdout `TASK` lines) and a window bracketed on 4 GPUs.
   - Applied to this smoke's timed data, all 5 DEFT items and ours are valid; HEFT-G and HEFT-PT are flagged `post_window_crash`.
3. **Status:** both changes pass the bundle's CPU wiring test (2/2). They are **not GPU-validated in this smoke**. The 2a step is the 281793 precedent. **Codex must accept them** before writing `SMOKE_ACCEPTED.txt`.
