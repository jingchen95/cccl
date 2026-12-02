# RESULTS_HANDOFF: bounded experiment completion (2026-11-20)

- **Agent and prompt:** experiment and implementation agent (Claude), working from `RegionPlanner_ICS27/review/20261120/CODEX_EXPERIMENT_PROMPT.md`.
- **Manuscript:** owned by the writing agent. No manuscript, freeze, `paper_data`, MASTER/HANDOFF/CRITERIA or shared simulator file was modified.
- **Location:** all new files are under `research_spikes/experiment_completion_20261120/`.
- **Jobs:** no GPU job was submitted, cancelled or modified up to §6. §7: E1 follow-up submitted as Minerva 288073 after the review approved it.

## 0. Gate A: inventory (2026-11-20 ~19:00 CET)

- **Checkout:** `/Users/chjing/Documents/cccl`, branch `dvfs-break-even-272215`, HEAD `445a52eb12e2`, dirty (112 status entries, unrelated edits preserved). Most of `research_spikes/` is untracked, including `region_scheduler_sim/`, `qr_campaign_20261029/`, `cholesky_l40s_chain_20261102/` and `paper_data/`. Identities are therefore recorded by sha256 in the exports, not by commit.
- **Evidence located:** every `paper_data/` campaign in the prompt's table. `formal_sm_2248777.json` and `topology_4307759.json` are in `RegionPlanner_ICS27_revised/data/`. H100 topology review: `h100_topology_20261115/result_4307759_review/`. DEFT logs: `deft_comparison_20261101/results/` (279924, 279947, 280096, 280128, 280132, 281768, 281793). DEFT paper tree: `~/Documents/DEFT_Code` @ 071de880; Minerva copy `/data/users/chjing/DEFT_paper_071de88`.
- **Missing inputs:**
  - E1: none.
  - E2: calibrated SM-partition scorer (see `bundles/E2_E4_PROPOSALS.md`).
  - E3: a frozen L40S Cholesky 2048 pool of ours, and a common-boundary timestamp in our executor.
  - E4: phase-level instrumentation in both executors.
- **Current jobs:**
  - None running or queued under this account on Lille, Rennes, Nancy or Minerva (checked 16:14 CET).
  - Codex's one-shot `at` job 62 will try to reserve Lille for the boundary five-block job (Mon 11-23 09:30–16:30) at 11-21 09:35. Its outcome is not known yet (MASTER_STATUS 2026-11-20).
  - Minerva uranus and neptune are both allocated to other users.
- **Submission authorization in this session:** none for new GPU jobs. The user authorized only the 2026-11-15 Lille rescheduling. Every GPU item below therefore stops at a bundle or proposal.

## 1. Task status

| task | status | reason / pointer |
|---|---|---|
| E1 feedback ablation, A100 QR 14-plan pool | **completed** (retrospective) | `e1_feedback_ablation/qr_a100_2242983/`: zero effect |
| E1 second case, L40S Cholesky 281794 | **completed (retrospective); selection comparison unresolved** | the logical-model picks are untimed; `bundles/e1_l40s_followup/` is ready, not submitted |
| E3 DEFT compatibility | **completed to go/no-go** (1 h of a 2.5 h timebox) | `e3_deft/GO_NO_GO.md`: conditional GO for L40S Cholesky 32768/2048; formal bundle not built (0.5–1 day CPU) |
| E5 audit: copy sources, entry clock, QR contract, selection contract | **completed** for the audited campaigns | `e5_audit/AUDIT.md` |
| E5 headroom (secondary) | **completed** (retrospective only) | E1 `selection_records.json` → `headroom_secondary_retrospective` |
| E2 prospective resource–clock | **blocked** | the calibrated SM-partition scorer does not exist; `bundles/E2_E4_PROPOSALS.md` |
| E4 reuse boundary | **blocked** | executor phase instrumentation not built; same file |
| Gate C for new hardware | not reached | nothing timed |

## 2. Claim–evidence table

| type | claim | scope | evidence |
|---|---|---|---|
| retrospective | On the A100 QR 14-plan pool, importing each plan's executor copy-order edges changes no selection (5/10/15%) and no feasibility classification relative to the logical model with identical calibration. | one campaign, 14 timed plans, offline | `e1_feedback_ablation/qr_a100_2242983/roles.csv`, `selection_records.json` |
| retrospective | On that pool, structure feedback lowers the mean absolute relative-runtime prediction error by 0.07–0.09 points (calibrated 0.35→0.28%, raw 0.20→0.11%); the singleton calibration raises it by 0.15–0.17 points. | 13 timed non-reference plans | `qr_a100_2242983/plans.csv` |
| **prospective (288073, §8)** | On L40S Cholesky, timed against one new paired reference, the logical-model selections met the deadline at 5/10/15% (5/5 blocks each; savings 5.45/8.13/8.13%). The feedback-model 5/10% selections were late (0/5); its 15% selection met the deadline with a 7.29% saving. | one pool, 5 plans × 5 blocks | `bundles/e1_l40s_followup/RESULTS_288073.md` |
| retrospective | On the L40S Cholesky 18-plan pool, the logical and feedback models select different plans at all three slacks. The feedback model's two 5/10% picks are measured late; they are also its only two false accepts among the timed plans. The logical model has no false accepts among the 5 timed plans, but its picks were never timed. | one campaign, 5 of 18 plans timed | `cholesky_l40s_281794/roles.csv`, `selection_records.json` |
| mechanism | Feedback adds 254 copy-order edges to every heft-family plan, the reference included, and none to the owner-computes plans. The reference's predicted time rises 4.7%, loosening the predicted deadline. The prediction error moves from +3.15% (conservative) to −1.46% (optimistic). | L40S Cholesky 281794 | `cholesky_l40s_281794/plans.csv` (copy_order_edges, rel_runtime columns) |
| audit | The L40S Cholesky reference and the heft-family plans read different source GPUs than the model charges in 115/595 regions; totals are identical; the pair-uniform L40S transfer model leaves priced costs unchanged. | 281794 | `e5_audit/l40s_cholesky_281794_copy_source_check.txt` |
| audit | The frozen model omits the replay-entry clock transition of dynamic plans: ≤ 0.13% time and ≤ 0.05% energy on the affected plans; no selection changes. | QR 2242983, L40S Cholesky 281794 | `e5_audit/replay_entry_clock.csv` |
| audit | QR verification covers R only: Gram identity at 944 sampled positions; no Q or reflector check. | all QR campaigns | `planned_cholesky.cu` 812-882 |
| observation (revised §8) | On L40S Cholesky 32768/2048, the energy_aware runs kept every GPU at 2520 MHz during the KERNEL window. They used a working-tree variant whose static entry-count cap (κ = 2%) remained active throughout this DAG. Association only, not attribution; its correspondence to the published DEFT policy is unresolved. | DEFT working tree (071de880 + uncommitted scheduler changes), Slurm 281793, 3 runs per mode | `e3_deft/E3_PRECHECK_AB.md` v2 |
| none | Any DEFT vs region-planner ranking. | **unsupported** | windows and boundaries unmatched; no frozen 2048 pool |

## 3. Ready-to-import tables and figure data

- **E1** (`e1_feedback_ablation/<campaign>/`): `plans.csv`, `roles.csv`, `reference.json`, `selection_records.json`, `runs.csv` (byte copy). All values unrounded. Medians are asserted equal to `paper_data` before writing. Stage `retrospective_analysis`.
- **E5:** `replay_entry_clock.csv`, `l40s_cholesky_281794_copy_source_check.txt`.
- **Suggested figure:** relative-runtime prediction error by variant. Data: `plans.csv`, columns `*_relative_time_prediction_error_pct`, timed rows.
  - QR: n = 13.
  - L40S: n = 4.

  Use one panel per campaign, four variants per panel.

## 4. Proposed English text (for the writing agent; adapt freely)

**Caption.** Offline ablation of executor-structure feedback on existing measured pools. Each materialized plan and the campaign reference are re-scored with identical calibrated costs, with and without the plan's own executor copy-order edges. A100 QR: all 14 plans timed. L40S Cholesky: 5 of 18 plans timed.

**Paragraph.** We isolated the value of importing executor structure by re-scoring two existing pools with identical calibrated costs, with and without each candidate's materialized copy-order edges. This is an offline ablation against existing measurements, not a prospective result.

- **A100 QR (14 timed plans):** feedback changed neither the selected plan at any slack nor any feasibility classification. It reduced the mean relative-runtime prediction error from 0.35% to 0.28%.
- **L40S Cholesky:** feedback added ordering edges only to the HEFT-family plans, including the reference, which raised the predicted reference time by 4.7% and loosened the predicted deadline. The two models then selected different plans at every slack. The feedback model's 5% and 10% picks, the campaign's recorded selections, were measured late, while the logical model's picks were never timed. Its relative-runtime error moved from +3.2% to −1.5%: smaller, but optimistic at sub-1.5% margins.

We therefore claim no general selection benefit from structure feedback. Its demonstrated role is to make the prediction match the executed structure.

**Limitations to state.**

- Two pools only.
- The L40S comparison is unresolved without timing the logical picks.
- Copy sources are not modelled per pair.
- QR correctness covers R only.
- The entry transition is not charged.
- DEFT comparison: compatibility only.

## 5. Resources, deviations, and ready-but-unsubmitted commands

- **Resources used:** CPU only, under 3 h. No GPU.
- **Deviations:**
  - E3 stopped before building the formal bundle because the remaining CPU preparation exceeds the declared timebox. This was a declared stop, not an overrun.
  - E2 and E4 are blocked on implementation, not on approval.
- **Ready, not submitted: `bundles/e1_l40s_followup/`** (version 2; see §6; v1 superseded)
  - Contents: `uranus_e1_followup.sbatch`, `PREDECLARED.json` (sha256 `3ce634a0…`), `ROLE_MAPPING.txt`, `build_predeclared.py`, `analyze_e1_l40s.py`, `tests/run_wiring.py`, `tests/cpu_wiring.log`.
  - Plans are read from the original 281794 pool directories and sha-checked against the freeze; there is no copied subset.
  - CPU wiring tests: 5/5 pass.
  - Resources: 1 Minerva L40S node (4 GPUs), about 40 min, limit 1:30, root for clocks.
  - Commands:

    ```
    rsync -a research_spikes/experiment_completion_20261120/bundles/e1_l40s_followup/ \
      minerva:/data/users/chjing/cccl-cudastf-region-spike-d10a88a/research_spikes/experiment_completion_20261120/bundles/e1_l40s_followup/
    ssh minerva 'cd /data/users/chjing/cccl-cudastf-region-spike-d10a88a/research_spikes/experiment_completion_20261120/bundles/e1_l40s_followup && sbatch uranus_e1_followup.sbatch'
    ```

  - Question for approval: may this 40-minute L40S job run? It resolves whether, on L40S Cholesky, the logical-structure model would have selected deadline-feasible plans where the feedback model's selections were late.
- **Not ready:** the E3 formal DEFT job (steps in `e3_deft/GO_NO_GO.md`), E2 and E4 (`bundles/E2_E4_PROPOSALS.md`).

## 6. Follow-up after `NEXT_ACTIONS_AFTER_E1.md` (2026-11-20 evening)

### Status

| item | status | pointer |
|---|---|---|
| E1 L40S follow-up bundle, v2 | **ready, not submitted** | `bundles/e1_l40s_followup/` |
| E1 statistic definitions and error decomposition | **completed** | `e1_feedback_ablation/STATISTIC_DEFINITIONS.md`, `prediction_error_decomposition.csv`, `error_decomposition.py` |
| E2 calibrated SM scorer | **scoped; not built.** Recommendation: keep 2248777 as a fixed mechanism control in this revision. | `bundles/E2_SCORER_SCOPE.md` (about 3.5–4.5 CPU days + 1.5 GPU h) |
| E3 DEFT comparison | **bundle ready for review, not submitted**; window finding corrected | `bundles/e3_deft_formal/`, `e3_deft/GO_NO_GO.md` (v2), `e3_deft/completion_window_281793.txt` |
| E4 graph path | **opt-in `--phase-log` patch, compile-checked on Minerva (rc 0), not run** | `e4_instrumentation/` |
| E4 stream path | **designed, not implemented** (0.5 day) | `e4_instrumentation/README.md` |

### E1 follow-up v2

**Role mapping** (`ROLE_MAPPING.txt`): predicted values under each model, with its own reference prediction.

| role | plan | sha256 (prefix) | T_hat ms | E_hat J | T_ref_hat ms | D_hat ms | headroom |
|---|---|---|---|---|---|---|---|
| L_cal 5% | heft_k4_uniform_s5 | bc9775b5 | 22291.2 | 10154.1 | 21256.7 | 22319.5 | 0.127% |
| L_cal 10% | heft_k4_uniform_s10 | fe381e91 | 23325.6 | 9480.3 | 21256.7 | 23382.3 | 0.242% |
| L_cal 15% | heft_k4_uniform_s10 (alias) | fe381e91 | 23325.6 | 9480.3 | 21256.7 | 24445.2 | 4.580% |
| F_cal 5% | own_k4_dp_s10 | 5ea45f7b | 23267.4 | 9979.5 | 22249.8 | 23362.3 | 0.406% |
| F_cal 10% | own_k4_dp_s15 | fd681796 | 24390.4 | 9750.6 | 22249.8 | 24474.8 | 0.345% |
| F_cal 15% | own_k4_dp_s15 (alias) | fd681796 | 24390.4 | 9750.6 | 22249.8 | 25587.3 | 4.678% |

- **Physical set:** 5 plans, **the reference `heft_k4_fmax` included**: 2 distinct logical picks + 2 distinct feedback picks + the reference. No pick was dropped and no control was added.
- **Plan sources:** every file is the original 18-plan pool file (`plans_l40s_<family>/`) and its 281794 timing copy (`plans_l40s_<family>_fit/`). Both are asserted equal to the freeze's `plan_sha256` before the runner starts, locally and again in the job on Minerva.
- **Order:** a frozen randomised Latin square (seed 20261120): each plan once per block and once per position, run as one process per plan per block.
  - This is a declared deviation from 281794, which ran the heft family before the own family in each block. That order would confound the variant with position, because every logical pick is heft and every feedback pick is own.
  - Everything else uses the 281794 step-4 settings, executor and runner, verified by sha.
- **Analyzer:**
  - New deadlines use the new unrounded reference median.
  - Saving is credited only when strict.
  - Logical-vs-feedback energy is compared only when both selections are strict.
  - Regret is computed against the **measured union of this job** and reported as not applicable for late picks.
  - Candidate, reference and relative-runtime prediction errors are reported separately.
- **CPU tests (5/5 pass):**
  - The real 281794 layout with the declared set returns INCOMPLETE.
  - The real 281794 layout restricted to F_cal reproduces `paper_data`: 5/10% late at 0/5, 15% strict at 6.487%.
  - A synthetic complete campaign analyses correctly.
  - A swapped order and a missing block are each refused.
- **Earlier E1 numbers, defined:**
  - QR `0.35% → 0.28%` is the **mean absolute relative-runtime prediction error** over 13 non-reference plans.
  - L40S `+3.15% → −1.46%` is the **signed mean relative-runtime prediction error** over the 4 timed non-reference plans (default_k4, own_k4_dp_s10, own_k4_dp_s15, own_k4_fmax). It is unweighted, with the reference excluded.
- **Decomposition:** the candidates' absolute errors are identical under both models (+1.5 to +1.9%). Only the reference's error changes: from −1.47% (logical) to +3.14% (feedback). The measured reference lies between the two predictions. Neither sign shows that one structure is "right". **Scope correction (after review):** this decomposition covers only those 4 owner-computes plans. The follow-up's logical picks are HEFT uniform plans that also gain the 254 edges (their own prediction rises 4.5–4.6% under feedback, relative prediction nearly unchanged: 1.0487→1.0477, 1.0973→1.0953), so it does not predict the follow-up outcome. An earlier sentence here claimed that a logical-model win would be error cancellation; that is withdrawn. Report selection outcomes first, then attribute with `PREDICTIONS_ALL_PLANS.csv` (all 5 plans × 4 variants) and the analyzer's `all_plan_prediction_errors`.

### Corrections (negative findings about my own earlier handoff)

1. **DEFT window.**
   - **v1 claimed** that DEFT's window contains the 8.6 GB host-to-device input transfer. **That is wrong.** `07-cholesky.cu` generates the matrix on the devices (write-only `INIT` tasks) before `KERNEL_START`.
   - **The real defect** is that `KERNEL_END` is stamped before the GPUs finish: 23.6–31.5 ms short of the event-timed ELAPSED in all 12 runs of 281793.
   - **Resolution:** time = ELAPSED; energy = counter over [START, START + ELAPSED]. This needs no patch to either system and reproduces the native-window energies exactly. The writing agent should not cite the "8.6 GB mismatch".
2. **DEFT version.** The tree that built and ran DEFT is commit 071de880 **plus uncommitted working-tree changes** (07-cholesky.cu sha256 `eafaca10…`, scheduler.cuh `facb4f5e…`; identical locally and on Minerva). It is not the clean commit. The job pins both files.
3. **Timebox time stamp.** GO_NO_GO v1 gave a wrong start time; it has been corrected.

### Ready-to-submit summary (none submitted; each needs the author's authorization)

| bundle | resources | question it answers |
|---|---|---|
| `bundles/e1_l40s_followup/` | 1 L40S node, about 40 min (limit 1:30) | Do the logical- and feedback-model selections meet the deadline, and at what energy, against one new paired reference? |
| `bundles/e3_deft_formal/` | 1 L40S node, about 3 h (limit 5 h); rsync of the bundle + `cost_calibration/inputs/dft_16x16_tile2048/` (absent on Minerva) first | Matched-boundary comparison of the planner's frozen selections and controls with DEFT's native configurations (8 declared, best-strict reported retrospectively) on L40S Cholesky 32768/2048 |

### Source identities

`SOURCE_HASHES.txt` gives the sha256 of every untracked implementation file used (simulator, chain scripts, executor sources, DEFT files).

## 7. After the review of §6 (2026-11-20, late evening)

### Status

| item | status | pointer |
|---|---|---|
| E1 L40S follow-up v2 | **submitted**: Minerva Slurm **288073**. It started on uranus at 20:50 CET; the in-job identity checks passed, and it was in the verify pass at hand-off. | `bundles/e1_l40s_followup/` (identity pre-checked on the Minerva login node: all 5 plan files = PREDECLARED = 281794 freeze; runner `9cdf2211…`) |
| E1 all-plan prediction export | **added** (CPU): `PREDICTIONS_ALL_PLANS.csv`, 5 plans × 4 variants, sha256 `7c0770ee…`. It is pinned in the sbatch and read by the analyzer (`all_plan_prediction_errors`), for attribution only. | `bundles/e1_l40s_followup/export_all_predictions.py`; tests 5/5 pass |
| E1 interpretation | **corrected.** The "logical win = error cancellation" sentence is withdrawn (§6 decomposition and `STATISTIC_DEFINITIONS.md`). | below |
| E3 pre-check A (DEFT source) and B (boundary) | **done; E3 stays on hold** | `e3_deft/E3_PRECHECK_AB.md` |
| E4 stream path | **opt-in `--phase-log` patch, compile-checked on Minerva (rc 0), not run** | `e4_instrumentation/src_stream/`, README |
| E2 | not started, as agreed: SM result kept as a fixed mechanism control | — |

### E1 correction

The §6 decomposition holds only for the four timed owner-computes plans, which have no copy-order edges.

- Both logical picks timed in 288073 are HEFT-family plans, and they also receive the 254 edges.
- Their own predicted time rises 4.57% (`uniform_s5`) and 4.48% (`uniform_s10`) under feedback.
- Their relative prediction is therefore almost unchanged: 1.0487 → 1.0477 and 1.0973 → 1.0953.
- The selection change comes from the owner-computes plans' relative prediction **falling**: `own_k4_dp_s10` goes from 1.0946 to 1.0457, because only the reference moved.

After timing:

1. Report the selection outcomes first.
2. Then attribute them with the per-plan errors.
3. Cancellation, conservatism and better relative accuracy are alternative explanations, to be separated by the data.

### E3 pre-check findings (details in `e3_deft/E3_PRECHECK_AB.md`)

**A. The DEFT build is policy-modified relative to 071de880.** *(Partly superseded by §8: the 2% cap is in the DEFT paper; the discrepancy is its trigger.)*

The uncommitted `scheduler.cuh` changes (+1214/−60) add to `energy_aware`:

- a 2% throughput cap: `effective_slack = min(slack, 0.02 × t_fmax)` whenever the DAG has more entry nodes than GPUs;
- the entry-node count itself as an input;
- a rank fallback changed from 1 to 0 ms.

In 281793 the DAG had 428 entry nodes, so the cap was active for every decision. **The observed all-2520 MHz behaviour is a property of the uncommitted cap.**

Other identity points:

- `heft_oracle_*` does not exist at 071de880.
- `heft` and the native default are policy-identical to the commit.
- The `07-cholesky.cu` change is a no-op: peer access was already enabled.
- The energy profile `L40S_2048_profile.csv` is untracked.
- Minerva and local trees are byte-identical (2149 files).
- The binary is `bdb1bd66…`, with the build command recorded.

**Author decision needed:** which `energy_aware` is the DEFT paper's comparator.

The §2 claim-evidence row on DEFT's 2520 MHz behaviour must now say "DEFT working tree (uncommitted 2% cap)", not "DEFT 071de880".

**B. Time boundary holds; energy has a resolution problem.**

- **Time.** `START + ELAPSED` marks completion on all four GPUs. Both `fence()` calls join every task on every device, and the start event fires on an idle stream right after the ms-truncated stamp, so the uncertainty is under +1 ms. The existing logs cannot confirm this independently, because `CHECK_RESULT=1` work continues after the window.
- **Energy.**
  - Every edge is bracketed, with no extrapolation.
  - But the L40S NVML counter steps every **100 ms**. Changing the interpolation alone moves per-run window energy by up to ±0.87%, the size of the DEFT inter-configuration spread.
  - Our executor's edge reads have the same ~±1% per-window resolution at the ~3 s 2048 scale.
- **Proposed fix (not applied; native options only):**
  - `CHECK_RESULT=0` for timed DEFT runs;
  - counter-update-point interpolation for DEFT;
  - `--energy-batch-repetitions 10` (about 30 s windows) on our side;
  - no conclusion drawn from energy differences below the measured spread.

### Rsync done (new paths only)

- `bundles/e1_l40s_followup/` → Minerva.
- `cost_calibration/inputs/dft_16x16_tile2048/` → Minerva. It is now present there, the input whose absence stopped 281769.
- The E3 bundle itself was **not** synced. Its `BUNDLE_MANIFEST.sha256` is deliberately stale until decision A.

## 8. E1 result and E3 corrections (2026-11-21)

### E1 L40S follow-up: Slurm 288073 completed (40 min, exit 0, all checks passed)

Full report: `bundles/e1_l40s_followup/RESULTS_288073.md`. Raw data: `results_288073/`.

**Selection outcomes.** Reference median 21585.5 ms / 10979.1 J.

| slack | logical pick: strict, saving | feedback pick: strict, saving |
|---|---|---|
| 5% | `heft_k4_uniform_s5`: **5/5**, 5.45% (margin −0.37%) | `own_k4_dp_s10`: **0/5**, late by +0.78% |
| 10% | `heft_k4_uniform_s10`: **5/5**, 8.13% (margin −0.32%) | `own_k4_dp_s15`: **0/5**, late by +1.10% |
| 15% | `heft_k4_uniform_s10`: **5/5**, 8.13% | `own_k4_dp_s15`: **5/5**, 7.29% (regret 0.91% vs the 5-plan union) |

**Attribution, after the outcomes.**

- Both models predict the HEFT-family picks to within 0.25% relative to the HEFT reference.
- The selection difference comes from the **cross-family** relative error of the owner-computes plans: +3.2 to +3.4% under the logical model (conservative, so they are not chosen) vs −1.2 to −1.4% under the feedback model (optimistic, larger than their 0.3–0.4% headroom, so they are chosen and late).
- In absolute terms the logical model under-predicts the HEFT plans by about 1.5% and the feedback edges over-predict them by about 3%.
- No general claim either way: one pool, and the logical picks' margins are under 0.4%.

### E3 corrections after checking the DEFT paper (`e3_deft/E3_PRECHECK_AB.md` v2)

1. **The κ = 2% cap is DEFT's published method** (§3.2.1–3.2.2, Eq. 8), with a runtime **ready-task-count** trigger.
   - The working tree triggers it on the **static entry-node count** (428 here, so always on).
   - Clean 071de880 has no cap.
   - So neither tree can be assumed to be "the paper"; the author must confirm which produced the published results.
2. **HEFT-G and HEFT-PT are the paper's controls.** They correspond to `heft_oracle_global` and `heft_oracle_pertask`, and are kept, not dropped. "Best feasible DEFT" ranges over native DEFT configurations only; anything ranked together with HEFT-G and HEFT-PT is "best in the declared baseline pool".
3. **The all-2520 MHz observation** is reworded as an association with the static-trigger cap, not a causal attribution. There are no decision logs.
4. **Measurement plan v2.**
   - Both systems use single-execution windows with the same external monitor, the shared estimator `e3_deft/tools/common_window_energy.py` and the same summary rule.
   - r = 1 repetition per block fits the 3 h budget.
   - `CHECK_RESULT=0` for timed DEFT runs.
   - Our-side batching (v1) is withdrawn.
   - ±0.87% is method sensitivity, not an error bound.
5. **New blocker on our side.** The frozen executor writes no epoch edge stamps, so the external estimator cannot be applied to our windows.
   - Recommended: the E4 graph `--phase-log` build. It needs a build, a matched overhead check and a new pin.
   - Alternative: a declared asymmetry, with our edge reads vs DEFT's trace.

**Not started (by the decision rule):** a second DEFT build, an adaptation, or both versions run formally.

## 9. After the review choosing option (a) (2026-11-21 evening)

### E1 closed (no further GPU work)

- `bundles/e1_l40s_followup/RESULTS_288073.md` now has a **statistic definitions and denominators** table:
  - margin is relative to D(s);
  - saving is relative to E_ref;
  - regret is relative to E_best of the 5-plan union;
  - L − F is in points of E_ref (−0.84 at 15%, distinct from the 0.91% regret);
  - the interval is a block-resampled percentile interval over all 3125 resamplings.
- **Scope notes.**
  - The <0.4% margins apply to the 5% and 10% roles only (15% alias: −4.65%).
  - No regret is assigned to the late picks.
- **Return package** (listed in that report):
  - `PER_BLOCK_TIME_ENERGY_288073.csv` (new; 25 rows, per GPU, warm-up too; medians regenerated equal the analyzer's);
  - the raw executor outputs, identities, order, predictions, analyzer output and job logs.

### E3 option (a): our window timestamps

- **The E4 `--phase-log` path was inspected and not used for E3.**
  - It samples NVML energy on every GPU at every phase edge.
  - Its `window` phase edges lie outside the legacy edges.
- **A minimal opt-in `--window-stamps` patch was written instead** (`e3_window_stamps/`): 35 inserted lines, source `ff46471e…`.
  - It reads `system_clock` (the monitor's `time.time()` domain) right after each existing `steady_clock` window edge and keeps it in memory.
  - It writes `window_stamps.csv` after the last replay.
  - No NVML call, sync, drain, in-window I/O, or submission or clock-order change.
- **Build audit** (exact `build-minerva-qr` commands, Minerva login node):
  - A rebuild of the unmodified source today differs from the frozen `392942367a1d…` only in 6 `.strtab` bytes: nvcc's `tmpxft_<pid>` temp-file name.
  - All code, data and fatbin sections are byte-identical, so there is no rebuild drift.
  - The window-stamp binary is `a07a5110…`.
- **Bounded check** `bundles/e3_stamp_check/` (README there):
  - Design:
    - 3 states: frozen / patched flag-off / patched flag-on.
    - 2 existing plans: `heft_k4_fmax`, and `own_k4_dp_s5`, the most clock-request-intensive with 22 transitions per replay.
    - 6 separate verify processes, then 3 interleaved cycles giving 18 measured windows.
    - Every item runs under the same 10 ms external monitor.
  - Predeclared checks C1–C7 and verdict READY_TO_PIN / EXPLAIN_BEFORE_PIN / FAIL. 5/5 CPU wiring tests pass, locally and on Minerva.
  - Estimate: ~15 min expected, 31 min conservative bound. Limit 45 min, `--no-requeue`, and a guard that starts no item after 38 min.
- **Submitted as Minerva Slurm 288286** (2026-11-21 ~19:40 CET), within the option-(a) choice.
  - Pending on resources: both L40S nodes are busy with another user's 8 h jobs; Slurm's estimated start is 2026-11-22 03:19.
  - Its outputs are instrumentation evidence only, not formal E3 blocks.

### Still held

- **Formal E3:** held on the DEFT artifact identity (question drafted in `NEXT_ACTIONS_AFTER_E1.md`, not sent) and on the 288286 verdict.
- **If 288286 is READY_TO_PIN:** pin the stamp binary, `--window-stamps`, the runner, the monitor and the estimator for all of our E3 configurations, then rebuild the E3 bundle manifest.
- **Historical campaigns** keep the frozen binary.

### Update: stamp check 288286 completed (2026-11-21, 19:36–20:03 CET, neptune, exit 0)

- **Predeclared verdict READY_TO_PIN.**
  - C1–C5 pass: correctness 6/6; 18/18 items in the frozen order.
  - Stamps agree with the native window to ≤1 µs.
  - 16/16 windows are bracketed by the monitor.
  - The clock-transition sequences are identical, and all of them fall inside the window.
  - No C6 flag.
- **Disclosed, unflagged, post hoc:** the patched build, with the flag both off and on, tends to be slower than the frozen build.
  - Medians: +0.45% and +0.77% time; +0.57% and +1.70% energy.
  - The flag itself is small: S − N +0.04% and +0.34%.
  - This is weak evidence (3 vs 6 values, not predeclared).
  - All of our E3 items would use the same binary. If the tendency is real, it biases our absolute numbers against us.
- **External estimate B vs the native edge counter:** −1.5% to +0.5% per window (diagnostic).
- **Details:** `bundles/e3_stamp_check/RESULTS_288286.md`. The pin is applied when the formal E3 bundle is rebuilt, which still waits for the DEFT artifact identity.

### Update: our-side pin recorded (2026-11-21, after the review of §9)

- **Pin.** Following the review's table (READY_TO_PIN → pin), the pin is recorded in `e3_window_stamps/PIN_E3_OUR_SIDE.json`:
  - source, patch, build script and binary `a07a5110…`;
  - `--window-stamps`;
  - runner `9cdf2211…`, monitor `b044f8f7…`, estimator `a670a2a3…`.
- **Not yet applied.** The formal E3 bundle still names the frozen binary and stays on hold for the DEFT artifact identity. The rule was not changed in either direction after the results; the post-hoc tendency stays disclosed in `RESULTS_288286.md`.
- **The 18 check windows** are instrumentation evidence only and never enter formal E3 blocks.
- **For the writing agent**, `handoff_for_writing_20261121/` (with `SHA256SUMS`) holds the existing files to attach; nothing was regenerated:
  - `RESULTS_288073.md`, `PER_BLOCK_TIME_ENERGY_288073.csv`, `PREDICTIONS_ALL_PLANS.csv`;
  - the 288073 analyzer text and JSON;
  - `RESULTS_288286.md` with its analyzer text;
  - the pin JSON and the patch.
