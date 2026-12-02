# E1 statistic definitions and error decomposition

Source data:

- `<campaign>/plans.csv`: predictions per variant, plus measured medians over 5 blocks with warm-ups excluded. The measured medians are asserted equal to `paper_data`.
- `prediction_error_decomposition.csv`: written by `error_decomposition.py`; console summary in `error_decomposition.txt`.

All values are unrounded in the CSVs.

## Definitions

For variant v, timed plan p, reference r, measured medians T(p) and T(r):

- **candidate absolute time prediction error:** `e_cand(p) = T_hat_v(p) / T(p) - 1`
- **reference absolute time prediction error:** `e_ref = T_hat_v(r) / T(r) - 1`
- **relative-runtime prediction error:** `e_rel(p) = (T_hat_v(p) / T_hat_v(r)) / (T(p) / T(r)) - 1 = (1 + e_cand) / (1 + e_ref) - 1`

This is the prompt's `relative_time_prediction_error_pct` (×100). It is **not** an absolute-runtime MAPE. The reference is excluded from the aggregates, because its relative error is 0 by construction. Aggregates are unweighted over the listed plans.

## The two numbers quoted in the handoff

| quoted | statistic | campaign, variants | plans included (n) |
|---|---|---|---|
| QR `0.35% → 0.28%` | **mean absolute relative-runtime prediction error**, mean of \|e_rel\| | A100 QR 2242983, `L_cal` → `F_cal` | the 13 timed non-reference plans: dp_s5/10/15, dpmean_s5/10/15, static_s10, uniform_1005/1140/1200/1260/1275/1335 |
| L40S `+3.15% → −1.46%` | **signed mean relative-runtime prediction error**, mean of e_rel | L40S Cholesky 281794, `L_cal` (+3.149%) → `F_cal` (−1.455%) | the 4 timed non-reference plans: default_k4, own_k4_dp_s10, own_k4_dp_s15, own_k4_fmax |

On L40S every e_rel has the same sign within a variant, so the signed and absolute means coincide in magnitude: 3.149% and 1.455%. On QR all `L_cal` and `F_cal` values are positive, so signed equals absolute there too. Only `F_raw` mixes signs: signed +0.052%, absolute 0.111%.

## Decomposition (L40S Cholesky 281794, calibrated variants)

| plan | e_cand (L_cal = F_cal) | e_ref L_cal | e_ref F_cal | e_rel L_cal | e_rel F_cal |
|---|---|---|---|---|---|
| default_k4 | +1.48% | −1.47% | +3.14% | +2.99% | −1.61% |
| own_k4_dp_s10 | +1.89% | −1.47% | +3.14% | +3.41% | −1.21% |
| own_k4_dp_s15 | +1.62% | −1.47% | +3.14% | +3.13% | −1.47% |
| own_k4_fmax | +1.56% | −1.47% | +3.14% | +3.07% | −1.53% |

**Reading:**

- The candidates' predictions are identical under `L_cal` and `F_cal`. These are the owner-computes and default plans: feedback adds no edges to them, so their absolute errors are unchanged, about +1.5 to +1.9%, i.e. over-predicted.
- Only the denominator moves. The reference (`heft_k4_fmax`) gains 254 copy-order edges, and its predicted time goes from 21256.7 ms (−1.47% vs measured 21573.4 ms) to 22249.8 ms (+3.14%).
- The logical model's "conservative" +3.1% relative error is therefore the combination of over-predicted candidates and an under-predicted reference.
- The feedback model's −1.5% comes from a reference over-predicted by more than the candidates.
- Neither variant's sign establishes that its structure is more correct. The measured reference time lies between the two predictions: the real ordering edges do slow the reference, but the model overcharges them.
- The reference's predicted increase moves only the **predicted** selection threshold `(1+s) T_hat(r)`. The hardware deadline `(1+s) T(r)` is measured and independent of the model. **Scope correction (2026-11-20, after review):** the candidate-unchanged decomposition covers only the 4 timed non-reference plans of 281794, all owner-computes plans without copy-order edges. The two logical picks timed in the follow-up (`heft_k4_uniform_s5`, `heft_k4_uniform_s10`) are HEFT-family plans that also receive the 254 copy-order edges: their own predicted time rises by 4.57% and 4.48% under feedback, so their relative prediction barely changes (1.0487→1.0477 and 1.0973→1.0953). The decomposition therefore does not predict why a logical pick would pass or fail. After timing, report selection outcomes first; then attribute with the per-plan, per-variant errors of all five plans (`bundles/e1_l40s_followup/PREDICTIONS_ALL_PLANS.csv`, analyzer section `all_plan_prediction_errors`). Error cancellation, conservative prediction and more accurate relative prediction are alternative explanations that the new data must distinguish.

## Decomposition (A100 QR 2242983)

| variant | e_ref |
|---|---|
| `L_raw` | −1.375% |
| `L_cal` | −1.538% |
| `F_raw` | −1.093% |
| `F_cal` | −1.404% |

- Feedback adds exactly 159 copy-order edges to every one of the 14 plans, the reference included, so numerator and denominator move together.
- This is why selections and classifications are unchanged while mean |e_rel| changes by under 0.1 point.
- Per-plan values are in `prediction_error_decomposition.csv`.
