# DEFT provenance for the published L40S Cholesky results (2026-11-21)

**Scope.** The audit was read-only, covering Minerva `/data/users/chjing/cccl` (the original DEFT development tree), the local `~/Documents/DEFT_Code` git history, and the local paper sources `~/Documents/DEFT_ICS'26`. Nothing was modified or run.

**Answer to the author question.** The author (Jing Chen) does not remember the code details, so these findings replace the drafted question.

## 1. Where the published numbers come from

- **The figure data.** Paper Fig. `NEW_L40S_Cholesky.pdf` is plotted by `figures/L40S_Cholesky_final_result.py` from `figures/NEW_L40S_Cholesky_data.csv`, both dated 2026-04-16.
- **Matched entries.** Each CSV row is a **single run**, not a mean. These rows match individual runs in Minerva `cudax/examples/stf/linear_algebra/Cholesky_Results/L40S/`:

  | figure row | source run |
  |---|---|
  | Random | `Cholesky_random_Results`, run 5, 2026-01-09 |
  | HEFT | `Cholesky_heft_Results`, run 4, 2026-01-09 |
  | DEFT Min Energy | `Cholesky_minenergy_Results` (energy_aware, w=(1,0)), run 4, 2026-01-11 |
  | DEFT Min Time | per-GPU energies of `Cholesky_mintime_Results` run 5, 2026-01-11. The time listed, 2.997 s, is not that run's 3.050 s |

- **Unmatched entries.** No surviving summary file contains the following:
  - the HEFT-G and HEFT-PT Min-Energy energies;
  - the DEFT EDP and ED²P rows.

  Some oracle times match files from 2026-02-09 (`Cholesky_heft_oracle_*_Results`).
- **Consequence.** The published figure cannot be fully regenerated from the surviving files. Reproducing its numbers is not a gate for E3.
- **Harness:** `cholesky_power.sh`.
  - energy_aware weight sets (w_E, w_T): (0,1) time, (1,0) energy, (1,1) EDP, (1,2) ED²P, (2,1) E²DP.
  - Oracles use the metrics energy, edp, ed2p and e2dp.
  - Profile `Cholesky_Calibration/L40S_2048_profile.csv`, idle profile `L40S_gpu_idle_power_profile.csv`, DAG `cholesky_32768_2048.dot`.
  - The summaries in the result directories have 5 runs; the oracle directories have 3.

## 2. Which scheduler produced them

| version | date | κ = 2% cap (`avg_dag_parallelism`) | `heft_oracle_*` | `global_avg` fallback |
|---|---|---|---|---|
| commit a9bbd25 | 2026-01-07 | no | no | 1 |
| *published DEFT Cholesky runs* | *2026-01-11* | — | — | — |
| commit bc5043a (= scheduler of 071de880, 2026-02-02) | 2026-01-13 | no | no | 1 |
| *published HEFT-G / HEFT-PT runs* | *2026-02-09 12:10–12:37* | — | — | — |
| working tree `facb4f5e` (Minerva `cccl` and the 281793 build) | file 2026-02-09 17:13, binary 17:15 | yes, static entry-count trigger | yes | 0 |

**Inference** (not proof; the exact state on 2026-01-11 was not committed):

- **The DEFT numbers.** They were produced by a scheduler between a9bbd25 and bc5043a. Neither commit has the 2% cap, so the published DEFT Cholesky numbers were most likely produced **without** the Eq. (8) cap.
- **The oracles.** They exist only in the uncommitted February working tree.
- **The cap.** The cap and the paper's Eq. (8) description post-date the DEFT Cholesky measurements.

The working tree used for 281793 therefore reproduces neither of these:

- the published DEFT runs, which most likely had no cap;
- the paper's described trigger, which is the ready-task count.

## 3. Implication for E3

- **No unmodified artifact is both faithful to the published runs and to the paper's text.** Following the agreed decision rule, the primary comparator becomes a **paper-faithful adaptation, labelled as ours**.
- **The clean commit.** 071de880 (≈ bc5043a, the closest commit to the published DEFT runs) can be a named historical control.
- **Proposed plan.** See the reply of 2026-11-21 and the plan to be approved: DEFT-R, a minimal patch of the working tree that replaces the static trigger with a ready-task-count trigger, logs decisions, and keeps the oracles.
