# Region-planner checkpoint 2026-12-02: file list and dependency gaps for Codex review

This is the minimal-reproduction file list for E1, E3, E4, Boundary and Blackwell. It records which version of each shared source the experiment builds actually compiled, and where the raw data and binaries are archived.

**Status: nothing is staged or committed.**

- **Branch.** `region-planner-checkpoint-20261202` was created from `445a52eb12`, which was HEAD, so the working tree carried over unchanged.
- **Before committing.** Codex reviews this list and then commits it as one checkpoint.
- **Not done.** No `git add` has been run on whole directories, and nothing has been pushed. A push needs the author's separate confirmation.

All times are CET.

## 1. What the checkpoint directory holds

| path | content |
|---|---|
| `tools/make_inventory.py` | Rule-based classifier, read-only. It regenerates `inventory/`. |
| `tools/shared_source_versions.py` | Maps the (path, sha256) records in build manifests to the working tree, HEAD and git history. |
| `inventory/INVENTORY.tsv` | One row per file: experiment, role, path, category, action, sha256, bytes. 24,000+ rows. |
| `inventory/INVENTORY_SUMMARY.tsv` | Counts and bytes per experiment, role, action and category. |
| `inventory/COMMIT_LIST.txt` | The 2,007 paths proposed for the commit, 37.8 MB. These are the rows with action COMMIT or BOTH. |
| `inventory/ARCHIVE_LIST.txt` | Paths that stay out of git. These are the rows with action ARCHIVE, BOTH or REVIEW. |
| `build_evidence/` | Source-version results (`shared_source_versions*.tsv`), plus dependency hash lists taken on Minerva and Lille today. |
| `shared_source_snapshots/` | `planned_graph_ctx.cuh` at `d1a9129b`, a version that is in no git commit, and its diff to the working tree. |
| `boundary_2254495_deployed/` | The code and freeze that 2254495 actually ran with, copied from Lille, plus its condensed results (§4, G1). |
| `archive_record/` | Checksums of the archive, so the commit can verify the archive. |

### Actions

| action | meaning |
|---|---|
| COMMIT | Minimal reproduction: sources, job scripts, analyzers, protocols, freezes and configs, checksums, receipts, condensed results. |
| ARCHIVE | Outside git: raw timing, full logs, monitor polls and traces, binaries, tarballs, and deployment copies of tracked code. |
| BOTH | A condensed result or freeze that lives inside a raw directory, such as `analysis.json`, `freeze/`, `frozen_predictions.json`, `block_orders.json` or materialized `region_edges.csv`. It is committed and also kept inside the archive. |
| REVIEW | Groups marked HISTORY or SUPERSEDED. They are not needed to reproduce the current results; the default is archive only. Codex decides. |

## 2. Proposed commit per experiment

The commit column counts COMMIT plus BOTH.

| experiment | role | commit (files / MB) | archive (files / MB) | review (files / MB) |
|---|---|---|---|---|
| COMMON | records + shared deps | 286 / 4.4 | | |
| E1 | core | 49 / 0.5 | 935 / 16.4 | |
| E1 | dependencies | 368 / 6.1 | 4720 / 85.3 | |
| E3 | core | 242 / 4.5 | 3825 / 227.0 | 44 / 0.5 |
| E4 | core + dependencies | 68 / 1.1 | 756 / 17.3 | |
| Boundary | core | 534 / 15.6 | 4636 / 121.8 | |
| Boundary | history | | 9 / 5.2 | 2120 / 66.5 |
| Blackwell | core | 460 / 5.5 | 3875 / 47.2 | |
| Blackwell | history | | | 183 / 2.2 |

The roots of each group are in `GROUPS` at the top of `tools/make_inventory.py`.

### Core roots

- **E1:** `e1_feedback_ablation/`, `bundles/e1_l40s_followup/` (Slurm 288073), `handoff_for_writing_20261121/`, `e5_audit/`.
- **E3:**
  - `e3_deft/` (provenance, DEFT-R sources, plan pool);
  - `e3_window_stamps/`;
  - `bundles/{e3_stamp_check (288286), e3_deft_r_smoke (304887), e3_deft_r_formal}`;
  - `e3_deft_r_acceptance_20261129/` (305518).
- **E4:** `e4_instrumentation/`: `src`, `src_stream`, `short_run`, `deployment_lille_20261128` (2253961), `reuse_20261130` (2254496).
- **Boundary:** the 34 subdirectories of `dvfs_boundary_gpu_20261112/` listed in `BOUNDARY_CORE`:
  - the code: executor, runner, timing, model_v2, analysis, auxiliary, capture, profiler;
  - the build: `frontend_build_f17d07cdee27`;
  - the capture data and cost: 2248600/2248621, `actual_mean_cost`;
  - the freeze `mean_analysis_deployment_20261113` (`1bd0c280`, 66 plans);
  - the timing bundle `mean_timing_deployment_20261113`;
  - reservation records `reservation_fix_20261120`, `reservation_nov30_20261128` (2253960 failure) and `reservation_argv_fix_20261130`;
  - `boundary_2254495_deployed/` in this directory.
- **Blackwell:** `blackwell_cholesky_20261110_review/`, `blackwell_cholesky_20261112_v2_fixed_cpu/`, `blackwell_build_20261113/` and `blackwell_build_review_20261113/` (production 7101105 and 7113580).

### Dependency roots (read by the experiments; untracked today)

| root | needed by |
|---|---|
| `region_scheduler_sim/` | the shared simulator: E1 and the E3 freeze via `PYTHONPATH` |
| `cost_calibration/inputs/` | the E1 Cholesky DAG input |
| `paper_data/{qr_sweep_a100_2242983, cholesky_l40s_281794, gcn_sweep_a100_2245024}` | E1 and E4 |
| `qr_campaign_20261029/` | `freeze_qr.py` and `calibrate_qr.py` for E3; the 2242983 results for E1 |
| `cholesky_l40s_chain_20261102/` | `run_chol_minerva.sh`, the plans and the 281794 results |
| `planned_gcn_stf/a100_sweep_20261101/` | E4 GCN inputs and validators |

Committing these adds them as they are; nothing in them was edited.

### Tracked files with uncommitted changes

The working tree has 12 modified tracked files. Commit only these three; they are compiled into the experiments (see §3):

```
cudax/include/cuda/experimental/__stf/graph/planned_graph_ctx.cuh    (worktree e8021ad2)
research_spikes/cholesky_phase3b/src/planned_cholesky.cu               (worktree 19841827)
research_spikes/cudastf_region_planner/test/nvml_clock_controller.cuh  (worktree 31906bc2)
```

Leave the other nine out of this checkpoint. They are not a build dependency of any of the five experiments:

- `profile_tasks.sh`
- `task_profiler.cu`
- `cudastf_region_planner/CMakeLists.txt`
- `dvfs_break_even/{README.md, run_cases.py, uranus_break_even.sbatch}`
- `gnn_dlrm_full_dag/{CMakeLists.txt, planned_mixed_dags.cu}`
- `mixed_operator_profiler.cu`

Also leave out the untracked `CCCL_COMMIT`, the keynote PDF and `early_publish_completion_validation.cu`.

### Suggested staging after Codex's review

Do not run these until the review is done:

```bash
cd /Users/chjing/Documents/cccl
git add --pathspec-from-file=research_spikes/region_planner_checkpoint_20261202/inventory/COMMIT_LIST.txt
git add research_spikes/region_planner_checkpoint_20261202
git add cudax/include/cuda/experimental/__stf/graph/planned_graph_ctx.cuh \
        research_spikes/cholesky_phase3b/src/planned_cholesky.cu \
        research_spikes/cudastf_region_planner/test/nvml_clock_controller.cuh
git diff --cached --stat | tail -3
```

If the inventory is regenerated after new files arrive (G7), recheck `COMMIT_LIST.txt` before staging.

## 3. Which shared-source version each build used

Each row was checked by path and sha256 against the working tree and git history. The full table is `build_evidence/shared_source_versions.tsv`.

| binary (sha256 prefix) | experiment, jobs | `planned_graph_ctx.cuh` | other repository deps | evidence |
|---|---|---|---|---|
| `39294236` L40S frozen `planned_cholesky` | E1 288073, the 281794 chain | **e8021ad2 = worktree** | 600 non-system deps = worktree, incl. `planned_cholesky.cu` 19841827 and `nvml_clock_controller.cuh` 31906bc2 | Minerva `ninja -t deps` hashed today (`build_evidence/minerva_build-minerva-qr_ninja_deps_20261202.sha256`). The binary is dated 10-31 12:54; no dependency is newer. |
| `a07a5110` L40S `--window-stamps` | E3 ours: 288286, 304887, 305518 | e8021ad2 = worktree | same tree; patched source `planned_cholesky_winstamp.cu` ff46471e (committed under `e3_window_stamps/src/`) | `e3_window_stamps/build_minerva.log`, same include flags |
| `2bf32f57` DEFT-R `07-cholesky` | E3 DEFT side: all DEFT items | the DEFT tree's own copy | DEFT tree `DEFT_paper_071de88` (external; 474 deps verified) + overlay (2 files, committed) | `build_evidence/minerva_deft_r_07-cholesky_deps_20261202.sha256` |
| `5bd6eaae` A100 `phase_boundary` | Boundary 2253960, 2254495 | **d1a9129b, in no git commit** | 597 deps = worktree | `frontend_build_f17d07cdee27/returned/build-sm80/actual_dependency_hashes.json`. The content-addressed include snapshot holds d1a9129b. |
| `bbd4a210` A100 `qr_phase_probe` | E4 2253961, 2254496 | e8021ad2 (the `qr_headers` overlay is placed before `~/g5k/cccl_headers`) | `~/g5k/cccl_headers` (below) | `BUILD_OVERLAY.log`, `OVERLAY_SOURCE_MANIFEST.sha256` |
| `cf0fb4c8` A100 `gcn_phase_probe` | E4 2253961, 2254496 | **d1a9129b**, through `stf.cuh` | `~/g5k/cccl_headers` | same build log |
| `5378ab29` sm_120 `planned_cholesky` | Blackwell 7101105, 7113580 | e8021ad2 = worktree | 601 deps = worktree | `build/BUILD_MANIFEST.json`, `build_evidence.json` |

### The Lille `~/g5k/cccl_headers` tree

All 2,682 files were hashed today (`build_evidence/g5k_lille_cccl_headers_20261202.sha256`).

- The newest file is dated 10-23 14:16, which predates both the Boundary build (11-13) and the E4 build (11-28).
- Every file equals the working tree except `planned_graph_ctx.cuh`, which is d1a9129b.

### d1a9129b compared with the worktree e8021ad2

Diff: `shared_source_snapshots/planned_graph_ctx.d1a9129b_to_worktree_e8021ad2.diff`.

- The 10-30 worktree adds per-(source, destination) peer-copy overrides: `set_peer_copy_mode`, `peer_copy_mode`, and the pair map used at materialization. It also adds `peer_copy_infos()`.
- Without a pair override, a copy uses the context-wide mode in both versions.
- d1a9129b has no `set_peer_copy_mode`. The first E4 build attempt against plain `cccl_headers` failed on exactly that member, which is why the QR overlay exists.
- This is my reading of the diff. Codex should confirm that the Boundary driver and the GCN probe call neither API.

### Untouched modified files

These have no record in any of the five experiments' build manifests: `task_profiler.cu`, `profile_tasks.sh`, `cudastf_region_planner/CMakeLists.txt`, `dvfs_break_even/*`, `gnn_dlrm_full_dag/*`, `mixed_operator_profiler.cu`.

## 4. Dependency gaps and decisions for Codex

### G1. Boundary: the top-level code is not what 2254495 ran

Compared with the archived Lille runtime, four local files are stale:

| local file | state |
|---|---|
| `model_v2/model.py`, `model_v2/prepare.py` | Older (11:37–11:38) than the deployed versions (14:33). The deployed versions use the mean request cost and the round-robin submission order, and produced freeze `1bd0c280`. |
| `timing_integration_20261113/glue.py` | Binds the old rounded-validator sha `b79688f6`; the deployed copy binds `d3f6fbe4`. |
| `runner/evidence/validate_evidence.py` | Still has the old argv order. The revised validator (`d3f6fbe4`) existed only at the Lille top level. |

The authoritative copies are in `mean_analysis_deployment_20261113/bundle/repo/` (commit list) and `boundary_2254495_deployed/`. That directory holds:

- `validate_evidence.py`;
- `frozen_predictions.json` (`a6a65c1f`);
- `bundle/launch/*`;
- the three runtime files above;
- `RUNTIME_FULL.sha256`, covering all 343 runtime files.

**Decision for Codex:** keep the stale top-level files as historical and rely on these copies, or replace the top-level files. Replacing them touches bound code, so I did not.

### G2. `planned_graph_ctx.cuh` d1a9129b is in no commit

It is now preserved in `shared_source_snapshots/` and in the Boundary include snapshot (archive). **Codex should confirm** that the d1a9 → e8021 difference cannot affect `phase_boundary` or `gcn_phase_probe` (see §3).

### G3. E3: the DEFT tree is external

The DEFT side builds from Minerva `/data/users/chjing/DEFT_paper_071de88`, which is not a git repository.

- Only the overlay, patch, base `scheduler.cuh` and manifests are in this repository.
- The whole tree (42 MB remote, 114 MB with build directories) is archived as `E3_DEFT_paper_071de88_minerva.tar.gz`, with a per-file list.
- All 474 DEFT-tree build dependencies match the archived copy. This includes `gpu_monitor.py` b044f8f7 and `07-cholesky.cu` eafaca10.

**Decision for Codex:** is the archive enough, or should the dependency subset also be committed?

### G4. The frozen L40S binary does not rebuild bit-identically

The 11-21 base rebuild from the same tree produced `d1726709`, not `39294236` (`e3_window_stamps/build_minerva.log`). The sources are verified identical, so the binary itself is archived.

**Conclusion:** results depend on the archived binary, not on a rebuild.

### G5. Untracked shared directories

`region_scheduler_sim/`, `cost_calibration/inputs/`, `paper_data/` (three campaigns), `qr_campaign_20261029/` and `cholesky_l40s_chain_20261102/` are proposed as COMMIT (code, plans, freezes) and ARCHIVE (results).

- These are shared or historical directories that this checkpoint only adds; it does not edit them.
- **Codex should confirm** it wants them in this commit rather than in a separate one.

### G6. HISTORY / SUPERSEDED groups default to archive only

| group | contents |
|---|---|
| Boundary | `model/` (the nominal old-curve preparation, which cannot freeze), the interleaved and actual analysis deployments, `timing_deployment` (746873fb), `scheduler_fix`, `advance_reservation`, `day_slot_*`, `reservation_20261119`, `frontend_build_2ce475860760`, `profiler_integration_20261113`, `integration_history`, the `dvfs_boundary_20261112` CPU screen |
| Blackwell | v1 and v2 CPU drafts and reviews |
| E3 | `bundles/e3_deft_formal` and the E2 notes |

**Decision for Codex:** promote any of these that is needed for provenance.

### G7. Jobs that finished today

**Boundary 2254495**
- Terminated at 14:08 on chuc-6. The startup, timing and analysis exit codes are all 0, and `allocation_status.json` reports ANALYSIS_COMMAND_COMPLETED.
- The local watcher (PID 19097, started 11-30) had not run by 19:40. Its `time.sleep` start gate did not advance while the Mac slept, so `reservation_argv_fix_20261130/watch_2254495/` is still empty.
- I did not touch the watcher or its output directory. I copied the remote directory (7,685 files) to the archive and put the condensed results in `boundary_2254495_deployed/results_2254495/`.
- **Decision for Codex:** stop or restart the watcher. No scientific reading of the result is made here.

**Blackwell 7113580**
- Terminated at about 11:29. Codex's watcher fetched it, and the chain log ends with `CHOL_CHAIN done`.
- Its raw data is in the Blackwell archive, and the condensed files (`analysis.txt`, `freeze/`, `steps.csv`, …) are BOTH.
- Codex's acceptance is pending.

If either watcher later writes new local files, rerun `tools/make_inventory.py` and add a second archive part. The archive here reflects the tree at 19:45.

### G8. Classifier caveats

The rules are path patterns; see `classify()`.

- Raw directories: `results_*`, `watch_*`, `fetch_*`, `chain_*`, `block_*`, `runs`, `include_snapshot`, `repo`, `driver_includes`, `snapshot/cccl`.
- Files over 1 MiB go to the archive unless they are condensed results.
- Spot checks passed: no committed file is larger than 348 KB, and pattern hits for keys or passwords are variable names only.
- A per-row review is still Codex's call.

## 5. Archive (outside git)

**Location:** `/Users/chjing/Documents/region_planner_archive_20261202/` (674 MB, local Mac). Checksums are in `ARCHIVE_MANIFEST.sha256`, copied to `archive_record/`.

| file | sha256 | content |
|---|---|---|
| `repo_raw/E1.raw.tar.gz` | `a66253fa…` | 5,761 files: 288073 raw, 2242983 and 281794 results |
| `repo_raw/E3.raw.tar.gz` | `20a6e3d0…` | 3,907 files: 288286, 304887 and 305518 raw, including monitor traces |
| `repo_raw/E4.raw.tar.gz` | `41ad75ed…` | 761 files: 2253961 and 2254496 watch/fetch |
| `repo_raw/Boundary.raw.tar.gz` | `f14e1077…` | 6,783 files: capture 2248600/2248621, earlier attempts, include snapshots, history groups |
| `repo_raw/Boundary_2254495_lille_remote.tar.gz` | `b475a60d…` | 7,685 files: Lille `boundary_argv_fix_20261130` including `results_2254495` |
| `repo_raw/Blackwell.raw.tar.gz` | `c79feb15…` | 4,090 files: build snapshot, 7101105 and 7113580 raw |
| `repo_raw/E3_DEFT_paper_071de88_minerva.tar.gz` | `08b067e6…` | the DEFT tree (G3) |
| `binaries/*` | listed in `BINARIES.tsv` | 8 binaries: 39294236, a07a5110, 2bf32f57, bbd4a210, cf0fb4c8, 5bd6eaae, e5812bf7, 5378ab29, each with origin host and path |

- **Verification:** every tarball's member count equals its file list, and per-file sha256 lists are in `archive_record/*.files.sha256`.
- **Backup:** the archive is a single local copy. Copying it to a second location (e.g. Minerva `/data/users/chjing/`) is recommended; the author decides.
