# E3 formal comparison, DEFT-R version: L40S Cholesky 32768/2048 (prepared 2026-11-28, NOT submitted)

This bundle is rebuilt from `../e3_deft_formal/`, which stays unchanged and on hold. Codex submits it after reading the DEFT-R smoke receipt (`../e3_deft_r_smoke/`, Slurm 304887).

**Submission gate.** Step 0 checks that `../e3_deft_r_smoke/SMOKE_ACCEPTED.txt` names the exact manifest for this bundle. It records the scope of the smoke review and the checks required on the node.

## What changed relative to `../e3_deft_formal`

| aspect | before | now |
|---|---|---|
| DEFT build | working tree facb4f5e (static entry-count trigger), binary bdb1bd66 | **DEFT-R**, our adaptation of Eq. (8) with a ready-task trigger: binary `2bf32f57…`, sources `../../e3_deft/deft_r/` (`DEFT_R_MANIFEST.sha256`) |
| DEFT inputs | A0 online calibration and DAG export, A1 idle profiling (~35 min) | the paper harness's inputs (`inputs/`, sha in the manifest; `07-cholesky.cu` identical) |
| DEFT configurations | native default, heft, five energy_aware weight sets, HEFT-G | **native DEFT-R:** R_time (0,1), R_energy (1,0), R_edp (1,1), R_ed2p (1,2), R_e2dp (2,1). **Controls:** heft, HEFT-G (energy), HEFT-PT (energy). Same set as the paper's `cholesky_power.sh` (`configs.sh`, `make_block_orders.py`) |
| DEFT correctness | `CHECK_RESULT=1` in the timed runs | a separate `CHECK_RESULT=1` pass per configuration (step 2b); timed runs use `CHECK_RESULT=0`. **Step 2a (added after smoke 304887):** one HEFT calibration under `CHECK_RESULT=1`; its statistics and DAG are used ONLY in the correctness pass, because the paper statistics lack the POTRS-phase tasks and `CHECK_RESULT=1` shifts the task ids |
| our executor | frozen build 39294236 | pinned stamp build `a07a5110…` with `--window-stamps` for every run of ours (`PIN_E3_OUR_SIDE.json`) |
| energy, both systems | DEFT: completion-window tool; ours: native counter | the same external monitor (10 ms, 4 GPUs) around every timed item, and `tools/common_window_energy.py` (B primary, A sensitivity) over DEFT [KERNEL_START, +ELAPSED] and our stamped window. Native readings are diagnostics |
| comparators | best strict DEFT over all DEFT items | **best feasible DEFT** over native DEFT-R only. **Best feasible in the declared baseline pool** includes the controls. **Equal-time view** per native item. All three are retrospective |

## Validity rule for DEFT blocks (declared after smoke 304887, before any formal timing)

A DEFT block is valid when all of these hold:

- The configuration passed its separate numerical check. Calibration, HEFT, and all five native DEFT-R configurations must pass before the five blocks begin. Any unverified HEFT-G or HEFT-PT reading is diagnostic and is excluded from the baseline pool.
- The exit code is 0. HEFT-G and HEFT-PT may also report 139 after the complete computation marker, `[PDPOTRF] ELAPSED`, which is printed after `ctx.finalize()`. These readings are flagged as `post_window_crash` and require the same numerical and timing checks as other readings.
- All **816 task IDs and symbols** match the paper DOT, from decision-log rows or the stdout task lines.
- The measured interval lies within the process bounds and is bracketed by the monitor on GPUs 0, 1, 2 and 3.
- If a required native DEFT-R configuration, HEFT, the reference or a selected planner configuration is missing a valid block, the primary comparison is incomplete.

See `../e3_deft_r_smoke/RESULTS_304887.md`. **Codex must accept step 2a and this rule** before writing `SMOKE_ACCEPTED.txt`.

## Unchanged

- **The case:** 16×16 tiles of 2048, 816 tasks, 4 L40S GPUs.
- **Our chain:** the 281794 protocol at 2048 (reference verify, singleton calibration, materialisation, freeze at 5/10/15%).
- **Plan pools:** `plans_l40s_*`, byte-identical to `../e3_deft_formal/`.
- **The measurement protocol:** **5 blocks, one single-execution window per configuration per block (r = 1)**, and an independent random order per block, frozen after our freeze (seed 20261128).
- **Statistics:** deadlines D(s) = (1+s) × the median of our reference; medians over the blocks; paired-block counts; failures kept.

## Resources

- **Estimate:** about 3.3 h on one L40S node. Our chain takes ~35 min, the DEFT calibration and correctness pass ~25 min (smoke: ~2 min per DEFT process), and the 5 blocks ~2.3 h (8 DEFT items × ~2.5 min and ≤6 of ours × ~1.3 min per block).
- **Limit:** 5 h, `--no-requeue`.
- **The 3.3 h is an estimate.** The per-process times come from 281793 and 288286. The smoke receipt gives measured values for these processes.

## Files

| file | role |
|---|---|
| `uranus_e3_deft_r.sbatch` | Slurm entry |
| `run_e3.sh` | steps 0–5 |
| `configs.sh` | DEFT environments; the smoke's plus `CFG_heft_calib` (step 2a) |
| `make_block_orders.py`, `analyze_e3.py`, `tools/common_window_energy.py` | declared tools |
| `inputs/` | paper-harness DEFT inputs |
| `tests/run_wiring.py` | Complete and deliberately incomplete campaigns, including a missing GPU trace, a mismatched task ID and an unverified oracle with a completed window |
| `BUNDLE_MANIFEST.sha256` | checked by step 0 |
