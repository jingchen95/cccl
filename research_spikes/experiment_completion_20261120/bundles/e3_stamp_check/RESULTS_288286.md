# E3 bounded window-stamp check: results of Minerva Slurm 288286

## Run

- **Job:** node neptune, 2026-11-21 19:36:03–20:03:07 CET (27 min 04 s), exit 0. One allocation, no requeue; the guard was not reached.
- **Identities (step 0):** all passed.
  - Frozen binary `392942367a1d…`; window-stamp binary `a07a5110…`.
  - Runner `9cdf2211…`; monitor `b044f8f7…`; bundle manifest.
- **Raw data:**
  - `results_288286/`: 1070 files, including all executor outputs and the monitor traces of every item.
  - `slurm-288286.stdout.log`: sha `86ae2d32…`. The stderr log is empty.
- **Analysis:** `results_288286/analysis.txt` and `analysis/`, from the declared analyzer, unchanged.

## Predeclared verdict: **READY_TO_PIN**

| check | result |
|---|---|
| C1 correctness | PASS: 6/6 verify processes (3 states × 2 plans) |
| C2 completeness and order | PASS: 18/18 items, rc 0, actual order = frozen `ORDER.csv` |
| C3 stamps | PASS: 16 stamped windows, 8 warm-up and 8 measured, in S only; none in F or N. \|wall − native\| ≤ 0.0010 ms; steady duration = native makespan |
| C4 monitor coverage | PASS: 16/16 windows bracketed by counter-update points on all 4 GPUs; maximum bracket 112.7 ms |
| C5 clock control | PASS: per-plan transition sequences identical across all items and states. `own_k4_dp_s5`: 26 transitions in the warm-up and 22 in the measured replay, all inside the stamped window. `heft_k4_fmax`: 4 in the warm-up, 0 in the measured replay |
| C6 timing | no flag (table below) |
| C7 energy | reported only |

**C6, measured-replay makespan differences per cycle (ms):**

| plan | S − F | N − F | S − N | baseline 3-cycle range |
|---|---|---|---|---|
| heft_k4_fmax | +16.4, +13.3, −1.5 (median +0.43%) | +0.6, +12.1, +0.6 (+0.02%) | +15.8, +1.1, −2.1 (+0.04%) | 17.6 ms |
| own_k4_dp_s5 | +43.8, +32.6, −9.5 (+1.08%) | +23.1, +90.1, −19.8 (+0.77%) | +20.7, −57.5, +10.3 (+0.34%) | 42.6 / 67.4 ms |

## Disclosure: an unflagged, post-hoc tendency

The rule did not flag any comparison: no comparison has the same sign in all three cycles. Comparing beyond the rule, however, the **patched build in both flag states** (N and S pooled) tends to be slower than the frozen build:

| plan | F (3 cycles) | N + S (6) | patched − F, medians |
|---|---|---|---|
| heft_k4_fmax | 3073.6, 3075.6, 3091.2 | 3074.2–3091.8 | +0.45% time, +0.57% energy |
| own_k4_dp_s5 | 3004.7, 2995.0, 3037.5 | 3017.7–3085.1 | +0.77% time, +1.70% energy |

The single verify replays point the same way: +0.96% and +1.37% time.

**Where the tendency comes from:**

- The flag itself is small. S − N medians are +0.04% and +0.34%, with mixed signs.
- The rebuild audit shows that rebuilding the unmodified source reproduces the frozen code byte for byte, so the difference must come from the patch's effect on the compiled code even with the flag off, for example code layout.

**Limits:** this comparison was not predeclared. With 3 values against 6, it is weak evidence, not an established shift. The ~100 ms counter period cannot resolve the energy figures.

**Consequences for E3:**

- All of our E3 items, including the reference, calibration and verification, would use the same pinned binary, so no relative comparison on our side mixes builds.
- If the tendency is real, it makes our absolute time and energy against DEFT slightly worse, not better.
- Historical campaigns keep the frozen binary. Their numbers are not comparable at the sub-percent level with E3 numbers from the stamp build.

## Energy-estimator diagnostic (S windows)

- **External estimate B vs the executor's own edge counter:** −1.52% to +0.49% (median about −0.6%).
- **Alternative interpolation A − B:** −0.48% to +0.64%.

These are differences between two ways of reading one ~100 ms-resolution counter, not errors against ground truth. They support using the same external estimator on both systems.

## Next

- **Pinning.** Under the predeclared rule, the following can be pinned for all of our E3 configurations:
  - the source `ff46471e…`;
  - the binary `a07a5110…`;
  - `build_minerva.sh`;
  - `--window-stamps`;
  - runner `9cdf2211…`;
  - monitor `b044f8f7…`;
  - `common_window_energy.py`.
- **Applying the pin.** It is applied when the formal E3 bundle is rebuilt, which still waits for the DEFT artifact identity.
- **The tendency** above is disclosed with the pin.
