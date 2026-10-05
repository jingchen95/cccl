# Focused validation job 272215

- Snapshot: 2026-10-05T11:45:42Z.
- Slurm job: 272215, `dvfs-break-even`, partition `long`, requested Uranus.
- Read-back state: **PENDING (Priority)**; no new GPU result exists yet.
- Exclusive allocation confirmed: `OverSubscribe=NO`, all four L40S GPUs
  requested. GNN uses only one/two; all four are needed for the relevant
  P2P directions 1/2/3→0. Other users' running jobs were not disturbed.
- Slurm's tentative start estimate was 2026-10-06T06:54:00 (scheduler-local
  timestamp). This is an estimate, not a reservation guarantee.
- Local branch: `measurement-repair-v2`.
- Local HEAD/base: `8f2b26208b0d5e3900a2f5f70e7f6dff99c9e9e8`.
- Uncommitted implementation changes: existing GNN fixture/CMake target plus
  this focused study's new sources/scripts. No commit or push was performed.
- CCCL/CUDASTF core and repaired measurement loop were not changed.
- Remote checkout: `/data/users/chjing/cccl-cudastf-region-spike-d10a88a`.
- Submission script: `research_spikes/dvfs_break_even/uranus_break_even.sbatch`.
- Generated planner inputs: new `results/break_even_272215/plans_g1/` and
  `plans_g2/`, created by `generate_plans.py` inside the job.
- Expected measured cases: 48 one-GPU + 24 selected two-GPU GNN plans;
  separate verification executions; 27 compact directional P2P points.
- Build passed on Minerva: `planned_mixed_dags` and `dvfs_p2p_probe`.
- Host tests: six focused tests and eight measurement-repair-v2 tests passed;
  Python syntax, shell syntax and tracked whitespace checks passed.
- No old full sweep, optimizer, full-curve model, Transformer or NCU started.
- Existing raw data was preserved. New raw and derived outputs have distinct
  directories. Source semantics will remain frozen while this job is queued.

## Executable SHA256 at submission

```text
5e5b37f381308fa8acfc50a89085b5b98cd451ad12f76be78b77c8eed19ccc4a  planned_mixed_dags
86562dff79a6198b1aae5eae551fb4036a107e6a58b10c43f7b00678334a2ce7  dvfs_p2p_probe
```

The job records source SHA256 and executable SHA256 again at execution start.
Hardware correctness, achieved clocks, energy resolution, measurement gates
and final scientific conclusions remain **pending**, not PASS.

## Source-only Git checkpoint

- Checkpoint audit timestamp: 2026-10-05T13:01:15Z.
- Job status at checkpoint audit: **PENDING (Priority)**, read from Slurm.
- Checkpoint branch: `dvfs-break-even-272215`.
- Parent/base commit: `8f2b26208b0d5e3900a2f5f70e7f6dff99c9e9e8` on
  `measurement-repair-v2`; its history is not rewritten.
- Source checkpoint commit placeholder: **SELF** — the commit containing
  this checkpoint section. Resolve with
  `git log -1 --format=%H -- research_spikes/dvfs_break_even/validation_272215_manifest.md`
  on this branch. A literal self-SHA cannot be embedded without changing it.
- Preserved plan counts: 48 single-GPU GNN, 24 selected two-GPU GNN,
  27 directional P2P configurations. Plans were not regenerated.
- Frozen runtime, analysis, planner-generation, and submitted sbatch files
  were not edited by the checkpoint task. Local hashes below exactly match
  Minerva at the checkpoint audit. Executable hashes still match submission.
- Only this documentation manifest was extended. Existing ignore rules cover
  build/results/raw telemetry/figures; generated outputs are not committed.
- Previous remote build and 6 focused + 8 regression tests passed. The
  checkpoint task does not claim new GPU validation. Local `pre-commit` is
  unavailable; no formatter was run against frozen source files.
- No optimizer, historical full sweep, full-curve model, or new GPU job was
  started. Crossover and P2P conclusions remain unknown.

### Frozen source SHA256 (repository-relative paths)

```text
3bce475ce4342a8c4944643738dc518d38b7b74e4d84f8fd8904e11b056de89f  research_spikes/gnn_dlrm_full_dag/src/planned_mixed_dags.cu
9a9e9a8b372acb4a1534db2317cf124f4f9a5f9af8f499f737e6f1357c75cdd0  research_spikes/gnn_dlrm_full_dag/CMakeLists.txt
133646f5d76d681138579e9862b7d215bd63b9bc44ce14202d36f31f1f6a37c7  research_spikes/dvfs_break_even/analyze.py
2743422805859458e6136e05b4b8f4ae75290d5ae50ec1d8d94033d7189c02be  research_spikes/dvfs_break_even/generate_plans.py
63277eaa12f327c67833d82f2c8b367a3357c6f53c10226bbf0619fd4e38e0a7  research_spikes/dvfs_break_even/report.py
6ebdfcadd68398d1d5a59c2ffa1f319416929de87e39989183c765c222c22351  research_spikes/dvfs_break_even/run_cases.py
e48882a0bf7153a9971cf75931817bb9bf99678a4d7b7aa3a18c62af677b926a  research_spikes/dvfs_break_even/test_break_even.py
7645a79a94edab2a7030ff761dfa9ee3aef2f8e3b74ef7459b9570ce0d0e8e55  research_spikes/dvfs_break_even/p2p_probe.cu
94ce0596e359fe0f550d69fc71540d8f1b36193ecbea0790477ea7a2bfb2334d  research_spikes/dvfs_break_even/uranus_break_even.sbatch
```
