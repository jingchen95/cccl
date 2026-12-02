# Boundary startup evidence fix for OAR 2253960

The application completed the K8 diagnostic. The validator expected `--propagation-steps` and `--dense-steps` before the shape arguments. The runner put them after `--slots-per-gpu`. The corrected validator uses the runner's order and retains the exact list check, value checks and timestamp-rounding treatment.

The original deployment and freeze `1bd0c280…` bind their original validator. `prepare.py` creates a candidate with a revised validator and the associated launch and timing bindings. The original driver, run commands, model, 66 plans, predictions, roles, deadline and five block orders are identical. The prior deployment and all original results remain immutable.

CPU replay on the Lille frontend accepted `VALID_RUN_EVIDENCE` and `PARALLEL_START_PROVEN` from the archived K8 output. It also checked the complete freeze including the tiny reference gates, and compared the two argument builders for 66 plans under three valid flag settings. Local checks rejected both the old reordered list and a changed value. The K32 startup and all five formal blocks still require a new allocation.

The author approved the binding-only revision on 2026-11-30. Lille deployment `/home/jchen/g5k/boundary_argv_fix_20261130` passed the same audit under freeze `a6a65c1f…`. OAR refused the first reservation, 2254492, and accepted 2254495 on chuc-6 for 2026-12-02 10:00–18:00 CET. See `submission_dec02.json`. The local watcher starts querying at 09:50 CET, then fetches the scheduler and result files at termination.

Running the following on the Lille frontend makes a temporary candidate for the audit.

```bash
study=/home/jchen/g5k/boundary_mean_timing_20261113_648191a8e59f
python3 -B prepare.py --original-bundle "$study/bundle" \
  --startup "$study/results_2253960/startup/reference_k8"
```
