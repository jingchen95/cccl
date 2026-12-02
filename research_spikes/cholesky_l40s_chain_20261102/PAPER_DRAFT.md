# L40S Cholesky chain: paper paragraph skeleton (prepared 2026-11-10, BEFORE 281794 returned; not merged)

Fill only from `results/chain_281794/analysis.txt` and the freeze (`results/chain_281794/freeze/frozen_predictions.json`,
which must carry `timing_plans_by_family`). Report unrevised; a late role is late; the 1 % tolerance is reported separately.

## Placement
A new paragraph (or subsection) after the QR section, titled e.g. "Tiled Cholesky on L40S: Calibrated Selection Before
Replay". It is the first complete calibrated-selection chain for Cholesky on the current executor outside A100; the A100
Cholesky material in the paper (S/C solver comparison, early publication, 2048 held-out) stays as is. Not comparable with
the DEFT 16x16 x 2048 side-by-side (different size and timing boundary; review 2026-11-10).

## Method sentences (fixed now)
> The same chain as for QR runs tiled Cholesky, $16\times16$ tiles of width 4096, on four L40S GPUs: a verified reference
> replay, singleton calibration of POTRF, TRSM, SYRK, and GEMM, verified materialisation of every capacity-admitted HEFT and
> owner-balanced candidate with exported dependencies, re-scoring and selection per budget from one pool, and five
> interleaved timing blocks. The reference is four-GPU HEFT at the maximum clock. Unlike QR, every plan passes the 45 GiB
> admission estimate, so the stock default placement with unlocked clocks is timed as a control, together with the
> maximum-clock owner-balanced plan. The selection rule imposes no safety margin.

## Result sentences (template; numbers from analysis.txt only)
> Calibration ratios are {POTRF r1, TRSM r2, SYRK r3, GEMM r4}. Re-scoring selects {plan_s5}, {plan_s10}, and {plan_s15}
> [{same as / different from} the generation-time choices].
> At 5\%, 10\%, and 15\% budgets the selections {meet / miss} their strict deadlines ({n5}, {n10}, {n15} of five blocks) and
> save {e5}\%, {e10}\%, and {e15}\% relative to maximum-clock HEFT [late roles: no saving reported].
> The default placement takes {T_def} s and {E_def} kJ, {x}\% / {y}\% relative to the reference.
> Time and energy MAPE are {mt}\% and {me}\% over the {n} timed configurations.
- If an island (dp) plan is selected: state whether it switches clocks at runtime and add its mean-clock control reading
  only if that control was timed (it is not in the timing set unless frozen as a role).
- Fidelity table row: "Cholesky-4096 / L40S, $16\times16$ & Frozen after singleton calibration & {mt} / {me}".
- Scope line in sec:eval_limits: Cholesky then runs on A100 and L40S under the current executor.

## Checks before merging
- analysis.txt integrity "problems 0"; each timed plan appears once per block (per-family timing lists).
- Freeze written before the first timing block (timestamps in the chain log).
- CPU dry run of 2026-11-10 on 281769's data is NOT a result and is not cited.
