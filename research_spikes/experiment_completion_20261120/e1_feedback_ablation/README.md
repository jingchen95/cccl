# E1: executor-feedback ablation on existing measurements

Stage: `retrospective_analysis`. This is an offline ablation against existing measurements. It is not a new prospective result, and it used no GPU time.

## Design

Every materialized plan of a frozen campaign, and the campaign reference, is re-scored with the campaign's simulator. Two factors are toggled, one at a time:

| variant | structure | calibration |
|---|---|---|
| `L_raw` | logical: region data dependencies only (generation-time rules) | uncalibrated curves |
| `L_cal` | logical | campaign singleton calibration (frozen `calibration.json`) |
| `F_raw` | logical + the plan's own executor copy-order edges (`region_edges.csv`, `copy_order=1`) | uncalibrated |
| `F_cal` | executor feedback | calibrated |

- **Primary pair:** `L_cal` vs `F_cal`. The calibrated cost parameters are identical; only the structure changes.
- **Calibration contrast:** `F_raw` vs `F_cal`, structure held fixed.
- **Reproduction gate (PASS for every plan of both campaigns):**
  - `F_cal` equals the frozen prediction to a relative difference of 1e-9.
  - `L_raw` equals the generation score to a relative difference of 1e-6.

  So the comparison is not contaminated by simulator drift.
- **Copy sources are not part of the feedback.** The simulator charges each cross-GPU input from the producer's GPU. The A100 and L40S transfer models price all pairs equally, so the executor's actual copy sources would change no cost here.
- **Selection rule** (same as the freeze, `qr_campaign_20261029/freeze_qr.py`):
  - The reference is re-scored under the same variant.
  - A plan is feasible iff `T_hat <= (1+s) T_ref_hat`.
  - The reference is itself eligible.
  - Among feasible plans, pick the lowest predicted energy. Exact ties go to the first plan in frozen-manifest order.
  - There is no fallback.
- **Measured outcomes** come from `paper_data/<campaign>/runs.csv` (warm-ups excluded). The medians are asserted equal to `paper_data` `plans.csv`.

## Results

### A100 QR 12x12x4096, OAR 2242983 (14 plans, all timed)

| slack | L_cal pick | F_cal pick | strict (blocks) | saving | finite-pool regret |
|---|---|---|---|---|---|
| 5% | uniform_1335 | uniform_1335 | yes (5/5) | 13.64% | 0 |
| 10% | uniform_1260 | uniform_1260 | yes (5/5) | 20.78% | 0 |
| 15% | uniform_1200 | uniform_1200 | yes (5/5) | 23.65% | 0 |

- **Zero effect.** All four variants select the same plans. Feasibility classification over the whole 14-plan pool shows no `L_cal`/`F_cal` disagreement at any slack. Both variants make the same single false reject: `heft_k4_dp_s10` at 10%. It is predicted 0.15% (`L_cal`) or 0.17% (`F_cal`) over the deadline, and measured at 0.12% under it.
- **Tie at 10%.** `heft_k4_uniform_1260` and `heft_k4_dpmean_s15` (both 1260 MHz on every GPU, 648 vs 649 regions) have bit-identical predictions under every variant. Frozen-manifest order gives `uniform_1260`, as the campaign did. The other twin measures 0.48% more energy.
- **Relative-runtime prediction error**, mean |err| over the 13 timed non-reference plans:

  | variant | mean abs error |
  |---|---|
  | `L_raw` | 0.20% |
  | `L_cal` | 0.35% |
  | `F_raw` | 0.11% |
  | `F_cal` | 0.28% |

  Structure feedback reduces error by about 0.07–0.09 points. The singleton calibration increases it by about 0.15–0.17 points. All errors are below 0.6%, too small to change any selection.

### L40S Cholesky 16x16x4096, Slurm 281794 (18 materialized plans, 5 timed)

| slack | L_cal pick (timed?) | F_cal pick | F_cal measured |
|---|---|---|---|
| 5% | heft_k4_uniform_s5 (no) | own_k4_dp_s10 | late, 0/5 blocks |
| 10% | heft_k4_uniform_s10 (no) | own_k4_dp_s15 | late, 0/5 blocks |
| 15% | heft_k4_uniform_s10 (no) | own_k4_dp_s15 | strict 5/5, saving 6.49%, regret 0 |

- **The two models select different plans at every slack.** The `L_cal` picks were never timed, so the selection-quality comparison is **unresolved** by existing data. Resolving it needs `bundles/e1_l40s_followup` (ready, not submitted).
- **Mechanism.**
  - Feedback adds 254 copy-order edges to every heft-family plan, the reference included, and none to the owner-computes (`own`) plans.
  - The reference's predicted time rises 4.7% (21257 → 22250 ms; measured 21573 ms). The predicted deadline therefore loosens, and the own plans move from infeasible to feasible.
- **Classification on the 5 timed plans:**
  - `L_cal` has no false accepts.
  - `F_cal` has two false accepts: `own_k4_dp_s10` at 5% and `own_k4_dp_s15` at 10%. These are exactly the two measured selection misses.
  - Over the 18-plan pool, `L_cal` and `F_cal` disagree on 8 (plan, slack) classifications. Two are timed (both measured late) and six are untimed.
- **Relative-runtime prediction error on the 4 timed non-reference plans:**
  - `L_cal`: +3.15% mean (conservative).
  - `F_cal`: −1.46% mean (optimistic).

  Feedback halves the error magnitude but flips its sign. At margins under 1.5% the optimistic error produced both misses.
- **Calibration** (`F_raw` vs `F_cal`) changes nothing here: all factors are within 0.13% of 1.
- **Caveat:** the heft-family plans fail the copy-source check (see `../e5_audit/AUDIT.md`).

### Headroom (secondary, retrospective; `selection_records.json` → `headroom_secondary_retrospective`)

The rule tested is: require `T_hat <= (1 - m) * D_hat` for m in {0.5, 1, 2}%. It was not fitted to these results and must not be read as validated.

- **QR:**
  - Any m ≥ 0.5% at 5% moves the pick to `dp_s5`: still strict, but saving drops from 13.64% to 7.80% (regret 6.77%).
  - At 10%, m = 0.5–1% gives `uniform_1275` (regret 0.85%).
- **L40S, F_cal:**
  - m ≥ 1% at 10% selects `own_k4_dp_s10`, measured strict with saving 6.35% and regret 0.
  - At 5% the margin pick (`own_k4_dp_s5`) is untimed.

## Files (per campaign directory)

- `plans.csv`: every materialized plan, with per-variant predicted time, energy and relative runtime, measured medians, and per-variant relative time prediction error (unrounded).
- `roles.csv`: per variant × slack: the pick, predicted relative runtime, strict, strict blocks, saving, regret and prediction error.
- `reference.json`: reference identity, measured medians, per-variant predictions, deadline rules.
- `selection_records.json`: full records, including identities (frozen sha, simulator source shas, script sha), structure counts, classification, disagreements and headroom.
- `runs.csv`: byte copy of `paper_data/<campaign>/runs.csv`.

Reproduce from `research_spikes/`:

```
python3 -I experiment_completion_20261120/e1_feedback_ablation/e1_ablation.py --campaign qr_a100_2242983 --out DIR
```

The script refuses to overwrite an existing output directory.
