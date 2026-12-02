# cholesky_l40s_281794 (L40S, Slurm 281794) -- flat export of the frozen-protocol campaign (2026-10-31)

Nothing rounded or revised; medians recomputed from runs.csv equal the analyser output (cholesky_l40s_chain_20261102/results/chain_281794/analysis.txt).

- runs.csv: one row per measured window per plan per block (block 1-5). warmup = 1 rows exist only where the runner
  recorded them (QR); GCN and Transformer runners discard the warm-up replay before writing raw_runs. replays_in_window:
  replays per window (GCN, QR: 1; Transformer: W = 8 forwards, and time_ms / energy_j are per forward = window / W, with the
  window totals in window_time_ms / window_energy_j). energy_j = NVML total over the allocated GPUs; per_gpu_energy_j
  splits it. clocks_end_mhz = SM clocks read at the end of the window (not the clocks under load).
- plans.csv: the timed physical plans. roles lists the deadline roles that use the plan (several roles can share one
  plan). clocks_mhz_per_gpu from the plan CSV ("unlocked" = no lock requested). pred_generation_* = the score at candidate
  generation (see pred_generation_note); pred_frozen_* = the prediction frozen before timing (final calibrated model).
  measured_median_* over the 5 blocks. is_reference marks the reference plan.
- roles.csv: role -> plan, predicted deadline and feasibility at the freeze, the hardware deadline (1 + s/100) x median
  measured T(reference) = (1 + s/100) x 21573.4 ms, the plan's measured median and the strict classification. For QR the
  generation-time picks at the same slack are listed (same_as_generation says whether re-selection changed the pick).
- reference.json: reference plan heft_k4_fmax (measured 21573.4 ms, 10626.8 J), its sha, the deadline rule, the timing protocol,
  the calibration record and (GCN) the calibrated-selection record (final picks per slack and the regression against the
  measured pool).

For block-paired statistics pair each plan's time_ms with the reference's in the same block and resample blocks.
