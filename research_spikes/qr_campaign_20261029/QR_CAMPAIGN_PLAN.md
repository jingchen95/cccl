# Tiled-QR campaign: preparation (2026-10-29)

Status of everything in this directory: CPU preparation. Nothing here is GPU-verified with the current executor binary, and no
timing has been read. Prepared so that the next GPU window can run verification -> freeze -> timing without further design.

## What exists

| item | A100 (Lille chuc, 4 x 40 GB) | L40S (Minerva, 4 x 48 GB) | Blackwell (Nancy granite, 2 x 96 GB) | H200 / H100 |
|---|---|---|---|---|
| executor QR path | verified 4 GPUs (OAR 2236453, old build e6134ecf, direct) | verified 4 GPUs (Slurm 278366) | verified 2 GPUs (OAR 6982672, staged) | not run |
| QR operator curves | tile 4096 (`cholesky_phase3b/extended/profiles_chuc_tile4096_qr_2235514`) | tiles 2048 / 4096 (`profiles_uranus_tile{2048,4096}_qr_27827{1,2}`) | none | none |
| workload input | `cost_calibration/inputs/qr_12x12_tile4096` | same | same | same |
| CPU candidates | `plans_a100_heft` (15 distinct), `plans_a100_ownc` (6), `plans_a100_ownc1` (6) | `plans_l40s_heft` (12) | blocked on curves | blocked on curves |

Profiler and executor call the same cuSOLVER routines (GEQRT = geqrf n x n; TSQRT = geqrf of the stacked 2n x n block;
UNMQR = ormqr n x n; TSMQR = ormqr of the 2n x n reflector block on the stacked tiles; the stacked copies in and out are inside
the profiled operator), so the curves describe the executor's tasks. The executor used for timing must be the fair-pool
snapshot binary d5ac498e (copy transport `direct_src`, the executor fix of 2026-10-27); the earlier QR verifications used older
builds, so QR is re-verified with this binary first (the materialization below).

## Model predictions (generation, operator-only, no copy-order structure yet)

A100, 12 x 12 tiles of 4096, reference r* = heft_k4_fmax 6403.6 ms / 7848 J (default_k4 8284.8 ms):
heft_k4_uniform_s5 6690 ms / 7083 J (-9.8 %), uniform_s10 6869 / 6615 (-15.7 %), uniform_s15 7320 / 5908 (-24.7 %); island
(dp) and dpmean variants at every slack (dp_s5 6577 ms / 7429 J with 15 switches, dp_s15 7090 / 6244 with 7). Owner-computes
by column (ownc) and its one-task-per-region cut (ownc1) are far slower than HEFT at 4 GPUs (fmax 14141 ms and 9759 ms) and
produce no slack candidates against the shared reference: they enter the campaign as fmax controls only.
L40S: r* = heft_k4_fmax 53931 ms / 33393 J (FP64 QR is ~8x slower than on the A100); uniform_s5 56614 / 32612 (-2.3 %),
s10 59298 / 31841 (-4.6 %), s15 60895 / 31565 (-5.5 %); dp variants within 0.3 % of them. The L40S QR curves have little clock
headroom (energy minima at 2010-2265 MHz, E_fmax / E_min 1.03-1.15), so the L40S case is a boundary case by prediction.

## Review fixes of 2026-10-29 (before the first submission)

- Memory (`qr_memory_estimate.py`, upper bound: every object a GPU ever touches once -- persistent replicas -- plus the pristine
  copies of its home tiles, plus the largest per-region transient (per-task workspace 128 MiB + per-TSMQR scratch 256 MiB,
  not assumed reused within a region's graph; second review), 2 GiB margin for contexts and libraries): on the A100 (40 GiB)
  the k = 4 HEFT plans fit (34.9 GiB worst GPU, 1-task regions) and the ownc1 k = 2 / k = 4 controls (35.6 / 27.0 GiB); the
  merged owner regions do not: ownc_k4 38.9 GiB (a 33-TSMQR region holds 12.4 GiB of transients), ownc_k2 59.9 GiB; every
  k = 1 plan (52.5 GiB) and every default plan (all 144 tiles homed on GPU 0) is excluded. Runnable sets:
  `plans_a100_heft_fit` (10), `plans_a100_ownc1_fit` (2), `plans_a100_ownc_fit` (empty); there is NO default plan in the A100
  campaign (the reference is heft_k4_fmax, the generation's r*). On the L40S (48 GiB) the k = 4 HEFT plans fit at 36.0 GiB.
- Calibration (second review): verification appends check-copy tasks to the regions, so the one-task-per-region replay is
  first verified (step 1a) and then replayed WITHOUT verification for the calibration (step 1b). The fmax singleton factors
  are applied to all clocks, merged regions and energy as a pre-declared model approximation; the timing checks it.
- Owner control families are optional in the chain: a failed materialization of ownc / ownc1 is logged and the family is
  dropped from the freeze; a failed heft materialization stops the job. An analysis failure makes the job fail.
- Runner (`run_qr_g5k.sh`): energy batch 1 as declared; status PASS only when every plan ran and none failed (exit 1
  otherwise); plan-set hash and all execution parameters written to environment.txt; SHUF_SEED for per-block orders.
- Curves vs executor: identical cuSOLVER calls; the executor's TSQRT additionally runs `copy_upper` (n x n upper triangle back
  into A_kk, ~0.1 ms at 4096) and every task carries a graph allocation of its workspace (and the TSMQR scratch). These are
  not profiled; the chain measures them: a one-task-per-region replay (heft1_k4_fmax) gives per-kind execution times
  (`calibrate_qr.py`), the factor measured / curve is applied to the curves before re-scoring and selection.
- Selection after structure feedback: `freeze_qr.py` re-scores every materialized plan with its own copy-order structure and
  the calibration factors and RE-SELECTS per slack (lowest frozen energy among feasible materialized plans); the generation's
  picks are kept for comparison; the timing set = selected plans + fmax controls + reference, written to timing_plans.txt.
- Timing binding: the analyzer (`analyze_qr.py`) accepts a timed run only if the runner's binary sha, the plan file sha and the
  run's region_edges.csv sha equal the frozen ones, the family status is PASS, and raw_runs has exactly 1 warm-up + 1 measured
  row with batch 1; `test_analyze_qr.py` holds eight negative controls (wrong binary, tampered plan, changed structure, failed
  family, missing block, warm-up only, batch 2, wrong seed) that all STOP.

## Third review (2026-10-29 night): private memory lifetime

Per-task workspaces and TSMQR scratches were graph allocations without free nodes; with AutoFreeOnLaunch they stay allocated
until the region's next launch, so a whole replay's transients were live together (heft_k4: 89.5 GiB per A100 by the
estimator with this lifetime). The executor now takes `--qr-pool-slots N` (default 4): persistent per-GPU pools handed out
round-robin to the tasks of that GPU; the shared slots order tasks of one GPU only. The runnable sets were recomputed with
`--pool-slots 4`: heft k4 36.0 GiB, ownc k2 / k4 and ownc1 k2 / k4 fit, k1 and default plans excluded. Binary:
executor_g5k/build-g5k5 (d2048b6b...), checked by every runner call (QR_BINARY_SHA exported by the job); the freeze imports
same-GPU pool edges as completion dependencies and records the pool size; the analyzer checks the pool size per block.

## Chain for the GPU window (A100 first) -- one job, `chuc_qr_chain_night.oar` -> `run_qr_chain_g5k.sh`

0. Reference plan heft_k4_fmax, verified, 1 measured replay: correctness and the memory check (an OOM stops the job here).
1. Calibration: heft1_k4_fmax (one task per region), verified, 2 measured replays -> calibration.json.
2. Materialization of the three fit sets, verified, 2 measured replays, region_edges.csv per plan.
3. CPU on the node (shipped simulator tree ~/g5k/cpu_tree/research_spikes): freeze_qr.py with structure + calibration ->
   re-selection -> frozen_predictions.json, timing_plans.txt.
4. Timing: 5 blocks x (selected plans + controls), 1 warm-up + 1 measured, SHUF_SEED = block.
5. analyze_qr.py -> analysis.txt.
Walltime 3:30 (night). Previous section kept below for the original step list.

## Chain for the GPU window (A100 first) -- original step list

1. Materialization = verification with structure: `chuc_qr_materialize_night.oar` (night, host=1, 3 h) runs
   `run_qr_g5k.sh` with VERIFY=1 and 2 measured replays for the three families; every plan writes verification records and
   `region_edges.csv`. Pass condition: no entry in `failures.txt`, every `summary.txt` with status PASS, factorization qr,
   transport DIRECT_P2P_SRC_STREAM, inline capture, publish none, verification_failures 0.
2. Freeze: `freeze_qr.py --campaign . --materialize results/materialize_<job> --platform A100 --input qr_12x12_tile4096
   --families heft ownc ownc1` imports each plan's own copy-order edges, re-scores it, declares the roles (the generation's
   slack picks) and strict deadlines D_s = (1 + s/100) x T(heft_k4_fmax); refuses on any missing or inconsistent evidence
   (tested on the Cholesky copy-fix materialization, which has the same evidence format).
3. Timing: `chuc_qr_timing_night.oar` (night, host=1, 4 h): 5 blocks, each family once per block with its own plan order
   (SHUF_SEED = block), 1 warm-up + 1 measured replay, clocks locked per plan; refuses to start without a freeze.
4. Analysis (to be written against the timing layout `block_<b>/<family>/runs/<plan>/raw_runs.csv`): medians over blocks,
   hardware deadline from the measured heft_k4_fmax, strict feasibility first, energy of each role against heft_k4_fmax and
   default_k4, prediction error of the frozen values; 1 % tolerance reported separately.

L40S follows the same chain on Minerva (`run_cholesky_minerva.sh` adapted as `run_qr_minerva.sh`; not written yet).
Blackwell and H200 need a QR curve job first (`cholesky_phase3b/site_profile_qr4096.oar` on granite / chicoree).

## Open points to settle before submitting

- Memory: 12 x 12 x 4096 in FP64 is 18.9 GB of matrix per replica plus V/tau and workspaces; the QR fix note of 2026-10-20
  reports default_k1 passing on a 40 GB A100 with per-call workspaces (~34 GB). The owner families replicate nothing but the
  default plans at k = 1 do: the materialization is the memory check.
- Walltime: the A100 reference is 6.4 s per replay; 27 distinct plans x 3 replays x ~10 s plus materialization overhead fit
  easily; the L40S at 54-200 s per replay needs its own budget (12 plans x 3 x up to 200 s ~ 2 h for the k = 1 plans alone).

## L40S (Minerva) chain -- prepared 2026-10-30, not deployed, not submitted

Files: `run_qr_minerva.sh` (sudo -n, conda libs, binary `cholesky_phase3b/build-minerva-qr/planned_cholesky`),
`run_qr_chain_minerva.sh` (HEFT family only: `plans_l40s_heft_fit` 9 plans, calibration plan `plans_l40s_heft1`),
`uranus_qr_chain.sbatch` (long partition, 3 h, `QR_BINARY_SHA` to fill after the Minerva build). Before the first run:
1. build planned_cholesky on Minerva from the current `cholesky_phase3b/src/planned_cholesky.cu` (`--qr-buffers region`) into
   `build-minerva-qr` (conda cuda-env nvcc, sm_89) and export its sha256 in the sbatch;
2. sync into the Minerva checkout: this directory, `region_scheduler_sim/*.py`, and the data files the L40S platform loader
   reads (`minerva_cpu_tree_files.txt`, 158 files: uranus Cholesky/QR profiles, cost_calibration input, p2p curve, raw_275344,
   sm_275784, calibration/);
3. read the A100 chain (2242607) first; the L40S run then follows the same reading rules (strict first, roles from the
   re-selection after structure feedback and calibration).
