# E1 L40S follow-up: results of Minerva Slurm 288073 (stage `prospective_formal`)

## Run

- **Job:** uranus, 2026-11-20 20:50–21:30 CET (40 min 22 s), exit 0.
- **Identities:** passed in the job.
  - `PREDECLARED.json` sha256 `3ce634a0…`; runner `9cdf2211…`; binary `392942367a1d…`.
  - All 5 plan files equal both PREDECLARED and the 281794 freeze.
  - `PREDICTIONS_ALL_PLANS.csv` `7c0770ee…`.
- **Correctness:** verification PASS for all 5 plans.
- **Completeness:** 5 blocks × 5 plans. The actual order equals the frozen Latin square (`order_actual.csv`). No `PLAN_FAILED`.
- **Analysis:** the declared analyzer, unchanged: `results_288073/analysis.txt` and `analysis/analysis.json`.
- **Raw data:** `results_288073/` (byte copy from Minerva) and `slurm-288073.*.log`.

## 1. Selection outcomes (reported first)

The reference `heft_k4_fmax` has a median of 21585.5 ms and 10979.1 J. Deadlines are (1+s) × this new median.

| model | slack | pick | measured T/T_ref | strict (paired blocks) | margin to deadline | block-resampled 95% interval of T − D (ms) | energy saving vs ref | regret vs best strict in the 5-plan union |
|---|---|---|---|---|---|---|---|---|
| logical (L_cal) | 5% | heft_k4_uniform_s5 | 1.0461 | **yes (5/5)** | −0.37% | [−108.9, −57.7] | **5.45%** | 0 |
| logical | 10% | heft_k4_uniform_s10 | 1.0965 | **yes (5/5)** | −0.32% | [−108.6, −50.7] | **8.13%** | 0 |
| logical | 15% | heft_k4_uniform_s10 | 1.0965 | **yes (5/5)** | −4.65% | [−1188.3, −1128.9] | **8.13%** | 0 |
| feedback (F_cal) | 5% | own_k4_dp_s10 | 1.0582 | **no (0/5)** | +0.78% | [+157.8, +235.7] | not credited (uncredited change 7.07%) | n/a (late) |
| feedback | 10% | own_k4_dp_s15 | 1.1121 | **no (0/5)** | +1.10% | [+251.4, +292.8] | not credited (7.29%) | n/a (late) |
| feedback | 15% | own_k4_dp_s15 | 1.1121 | **yes (5/5)** | −3.30% | [−828.1, −785.3] | **7.29%** | 0.91% |

- **Pairwise energy, only where both picks are strict:**
  - At 15%, the logical pick uses 0.84 points of the reference energy less than the feedback pick.
  - At 5% and 10% no energy comparison is made, because the feedback pick is late.
- **The feedback model's late 5% and 10% picks reproduce 281794** (0/5 paired there as well) against a new reference. The reference median time is within 0.06% of 281794's (21585.5 vs 21573.4 ms). Its median energy is 3.3% higher (10979.1 vs 10626.8 J), which is why savings are always taken against the same-job reference.
- **Margins:** the logical picks' 5% and 10% margins are 0.37% and 0.32%. All five blocks and the whole paired resampling interval lie under the deadline, but the margins are small. They are a result of this campaign, not a guaranteed property of the model.
- **Scope of regret:** regret is over the measured 5-plan union of this job only, not over the 18-plan pool.

## 2. Prediction-error attribution (after the outcomes)

The full per-plan table, all 5 plans × 4 variants, is in `analysis.txt` (`pred_err` lines) and `analysis.json` (`all_plan_prediction_errors`). Calibrated variants:

| plan (family, copy-order edges) | candidate time error L / F | relative error L / F |
|---|---|---|
| heft_k4_fmax (reference; 254) | −1.52% / +3.08% | 0 / 0 |
| heft_k4_uniform_s5 (HEFT; 254) | −1.28% / +3.23% | **+0.24% / +0.15%** |
| heft_k4_uniform_s10 (HEFT; 254) | −1.45% / +2.97% | **+0.08% / −0.11%** |
| own_k4_dp_s10 (owner-computes; 0) | +1.87% / +1.87% | **+3.44% / −1.18%** |
| own_k4_dp_s15 (owner-computes; 0) | +1.61% / +1.61% | **+3.18% / −1.43%** |

What the data show:

1. **Within the HEFT family, both models predict relative runtime well (|e_rel| ≤ 0.24%).** The candidates and the reference carry the same 254 edges, so their absolute errors move together: about −1.3 to −1.5% under L and +3.0 to +3.2% under F.
2. **Across families, both models are wrong by more than the margins, in opposite directions.**
   - Owner-computes plans relative to the HEFT reference: L is conservative by +3.2 to +3.4%, F optimistic by −1.2 to −1.4%.
   - The edges change the HEFT predictions but not the owner-computes ones. In absolute terms they overshoot: the HEFT plans go from −1.5% (L) to +3.1% (F), while the measured truth lies in between.
3. **Why the selections differ:**
   - Under L, the owner-computes plans look too slow and are not chosen, so the selections stay inside the well-predicted HEFT family.
   - Under F, they look 1.2–1.4% faster than they are relative to the reference. That is larger than their 0.3–0.4% predicted headroom, so they are chosen and are late.
4. **What this does not show.**
   - It does not show that the logical structure is "correct": it under-predicts every HEFT plan by about 1.5%.
   - It does not show that feedback is harmful in general: on A100 QR it changed no selection.
   - On this pool the logical model's success comes from same-family relative accuracy plus a conservative cross-family error. The feedback model's failure comes from an optimistic cross-family error.
   - One campaign, one pool: no general claim.
5. **Energy predictions** for the selected plans are optimistic by 2–6% in absolute terms under both models. Selection credit uses measured energy only.

## 3. Suggested wording for the writing agent (adapt freely)

> On L40S Cholesky we timed the logical- and feedback-model selections against one new paired reference (5 plans, 5 blocks, Latin-square order). The logical model's selections met the deadline at all three slacks (5/5 paired blocks each) and saved 5.5%, 8.1% and 8.1% energy. The feedback model's 5% and 10% selections were late in all blocks, as in the original campaign; its 15% selection met the deadline with a 7.3% saving, 0.8 points less than the logical selection. The difference comes from cross-family relative error. Both models predict HEFT-family plans to within 0.25% of the HEFT reference. The feedback edges, however, raise the predicted time of the HEFT reference but not of the owner-computes plans, which makes the latter look 1.2–1.4% faster than measured, exceeding their sub-0.5% headroom. Neither structure is correct in absolute terms: the logical model under-predicts the HEFT plans by about 1.5%, and the feedback model over-predicts them by about 3%.

## Statistic definitions and denominators (added 2026-11-21, from `analyze_e1_l40s.py`, unchanged)

Notation:

- T[b,p] and E[b,p] are the measured-replay makespan and the allocated 4-GPU counter energy of plan p in block b. There is one measured replay after one warm-up, in its own process.
- T_p and E_p are medians over the 5 blocks.
- The reference is ref = heft_k4_fmax, with T_ref = 21585.488513 ms and E_ref = 10979.095 J.
- All classifications use unrounded values.

| statistic | definition | denominator |
|---|---|---|
| deadline D(s) | (1+s) × T_ref (5%: 22664.763 ms; 10%: 23744.037 ms; 15%: 24823.312 ms) | — |
| strict (primary) | T_p ≤ D(s) | — |
| paired strict blocks | count of b with T[b,p] ≤ (1+s) × T[b,ref] (block-specific deadline; does not replace the primary statistic) | — |
| measured T/T_ref | T_p / T_ref | T_ref |
| margin to deadline | 100 × (T_p / D(s) − 1) | **D(s)**, not T_ref |
| interval of T − D | 2.5th and 97.5th percentiles of median_b(T[b,p]) − (1+s) × median_b(T[b,ref]) over all 5^5 = 3125 resamplings of the block indices, the same indices for p and ref | — (ms) |
| energy saving | 100 × (1 − E_p / E_ref); credited only when strict | **E_ref** |
| regret | 100 × (E_p / E_best − 1), where E_best is the lowest E among plans of this job's 5-plan union that are strict at the same s; only for strict picks | **E_best** (at 15%: heft_k4_uniform_s10, 10086.869 J) |
| L − F energy | 100 × (E_L − E_F) / E_ref, only when both picks are strict | **E_ref**: at 15%, −0.84 points; not the 0.91% regret, whose denominator is E_best |
| candidate time error | 100 × (T̂_p / T_p − 1) | T_p |
| relative time error | 100 × ((1 + e_c) / (1 + e_ref) − 1) | — |

**Scope of the small margins:** the logical picks' margins below 0.4% (−0.37%, −0.32%) apply to the 5% and 10% roles only. The 15% role reuses the 10% plan, and its margin against D(15%) is −4.65%.

**No regret is assigned to late picks:** the feedback model's 5% and 10% picks get no feasible-energy regret.

## Return package (E1 closed; no further GPU work)

| content | file |
|---|---|
| this report | `RESULTS_288073.md` |
| raw per-plan/per-block time and energy (measured and warm-up, per GPU, status, binary sha) | `PER_BLOCK_TIME_ENERGY_288073.csv` (25 rows; regenerated medians equal the analyzer's) |
| all executor outputs | `results_288073/block_*/*/runs/*/` (`raw_runs.csv`, `summary.txt`, `dvfs_transitions.csv`, …), `results_288073/verify/` |
| reference and plan identities | `PREDECLARED.json` (sha `3ce634a0…`), `ROLE_MAPPING.txt`, `environment.txt` in each item |
| actual vs frozen order | `results_288073/order_actual.csv` vs `PREDECLARED.json` |
| all-plan predictions | `PREDICTIONS_ALL_PLANS.csv` (sha `7c0770ee…`) |
| analyzer output | `results_288073/analysis.txt`, `results_288073/analysis/analysis.json`, `analyze_e1_l40s.py` |
| statistic definitions | the section above and `../../e1_feedback_ablation/STATISTIC_DEFINITIONS.md` |
| job logs and checksums | `slurm-288073.*.log`, `RESULTS_288073.sha256` |

## Limits

- One pool and one campaign.
- Selections are evaluated against a 5-plan measured union, not the full pool.
- The logical picks' 5% and 10% margins are under 0.4%.
- Between campaigns the reference time is stable (+0.06%) but its energy moved +3.3%. Absolute energies are therefore not compared across campaigns.
