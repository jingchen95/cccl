# E3 pre-checks A and B before the formal DEFT run (2026-11-20, CPU only; v2 2026-11-21)

> **v2 correction (2026-11-21, after review against the DEFT paper).**
>
> - **The 2% cap is part of the published method.** DEFT §3.2.1–3.2.2 and Eq. (8) use κ = 2%. The cap is activated when the **instantaneous number of ready tasks** exceeds the number of GPUs.
>   - v1 wrongly implied that the cap was a non-DEFT addition.
>   - The real discrepancy is the **trigger**: the working tree uses the **static DAG entry-node count** (428 here, so always on). The paper describes a runtime ready count.
>   - The clean 071de880 lacks the cap altogether, so it is not automatically the paper's method either.
> - **HEFT-G and HEFT-PT** are the paper's own DVFS-augmented HEFT controls (§5). They correspond to `heft_oracle_global` and `heft_oracle_pertask` in the working tree. They are not to be dropped merely because the clean commit lacks them.
> - **The all-2520 MHz observation is associated with the static-trigger cap, not causally attributed to it.** 281793 has no per-decision logs: `STF_DEBUG` was off, and stdout/stderr carry no frequency or slack decisions. The profile, transition cost and task durations could also reject the low clocks.
>
> Sections A."Effect" and A."Decision" below are rewritten accordingly. The identity table and section B are unchanged, except for the measurement plan in section B (v2).

- **Requested by:** the review of the E3 handoff. Before the 3 h comparison, check (A) the DEFT source state against `071de880`, and (B) whether `[KERNEL_START, KERNEL_START + ELAPSED]` is a valid common time and energy boundary.
- **Inputs:** existing logs and sources only. Nothing was submitted, patched or rebuilt.
- **Outcome:** the formal E3 bundle stays **on hold**.
  - A needs an author decision on which DEFT version is the comparator.
  - B holds for the time boundary but found an energy-resolution problem that must be handled the same way on both sides.

## A. DEFT source state

### Identity

| item | value |
|---|---|
| tree that built and ran DEFT | `/data/users/chjing/DEFT_paper_071de88` (Minerva), a copy of `~/Documents/DEFT_Code` |
| base commit | `071de8805aba6782cc509b5af4054ad7b5a67450` (2026-02-02, "Scheduler Scheme") |
| Minerva vs local working tree | all 2149 files under `cudax/include`, `libcudacxx/include`, `cub/cub`, `thrust/thrust` and `cudax/examples/stf/linear_algebra` are byte-identical. Local has 38 extra data files (model-prediction CSV/XLSX); none is read by the build or the runs. Manifests: `source_identity/{minerva,local}_tree_manifest.sha256`. |
| tracked header changes | **only** `cudax/include/cuda/experimental/__stf/internal/scheduler.cuh` (sha256 `facb4f5e…`; the commit's version is `0c4278b7…`) |
| example changes | `07-cholesky.cu` (working `eafaca10…`, commit `93b19e6a…`), plus files not used by these runs (other examples, job scripts, deleted data files): `source_identity/tree_vs_commit_stat.txt` |
| untracked inputs read by the runs | `L40S_2048_profile.csv` `0c8d40da…` (energy profile), `gpu_monitor.py` `b044f8f7…`, `idlePower_freq.py` `66337c5d…`. **These are not part of commit 071de880.** |
| binary | `build-smoke/bin/cudax.cpp17.example.stf.linear_algebra.07-cholesky`, sha256 `bdb1bd66220618169795ef052ad84873b9d8a95eb7287e55e4baba43089a19af`, built 2026-11-10 11:33 CET (smoke 280132). 281793's no-op rebuild left it unchanged, so it was built from the current tree. |
| build | `cmake -S . -B build-smoke -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 … -DCMAKE_CUDA_FLAGS="-diag-suppress 1719" -DCMAKE_CUDA_STANDARD_LIBRARIES="-lnvidia-ml" -DCMAKE_CXX_STANDARD_LIBRARIES="-lnvidia-ml"`, then `cmake --build build-smoke --target cudax.cpp17.example.stf.linear_algebra.07-cholesky`, using nvcc from the conda `cuda-env`. The full command is in `deft_comparison_20261101/uranus_deft_smoke.sbatch` lines 50–57. The only non-default flag, `-diag-suppress 1719`, silences a member-initialiser-order diagnostic and changes no code. |
| file mtimes (local, indicative only) | `scheduler.cuh` 2026-02-09 (one week after the commit); `L40S_2048_profile.csv` 2025-12-30 |

Full diffs: `source_identity/scheduler.cuh.vs_071de880.diff` (+1214/−60) and `source_identity/07-cholesky.cu.vs_071de880.diff`.

### Classification of every change that reaches the binary

| change | where | class | affects |
|---|---|---|---|
| P2P peer-access enable loop uncommented, with prints | `07-cholesky.cu` 710–752 | **no-op + logging** | nothing: 281793 prints `P2P access i -> j already enabled` for every pair, because CUDASTF already enabled peer access |
| `#include <set>`; extra `STF_DEBUG` lines; a commented-out block | `scheduler.cuh` | logging / no-op | nothing |
| **throughput cap.** When `avg_dag_parallelism > num_devices`, `effective_slack = min(task_slack, 0.02 × exec_time_at_fmax)`; the feasibility test and penalty use `effective_slack` | `energy_aware_scheduler::schedule_task` 1308–1317, 1533–1546 | **policy: matches paper Eq. (8), κ = 2%** (absent at 071de880) | `energy_aware` only |
| **`avg_dag_parallelism` = number of DAG entry nodes** (new member, computed in `initialize_ranks_from_dot`) | 1913, 2223–2252 | **policy input: differs from the paper**, which uses the instantaneous ready-task count | `energy_aware` only |
| **rank fallback for a task type without a profile: `global_avg` 1 → 0 ms** | 2045 | **policy input: ranks and slack** | `energy_aware` only |
| `markAlive()` on the chosen device after each decision | 1748–1753 | DVFS runtime (idle-parking timer, 6 s threshold) | `energy_aware`. It cannot fire inside a ~3 s window, so no effect is expected here. |
| new `heft_oracle_pertask_scheduler` and `heft_oracle_global_scheduler`, plus factory entries | 2341–3436, 3474–3481 | **the paper's HEFT-PT / HEFT-G controls** (§5); semantics to be checked against the paper before use | `heft_oracle_*` only; absent at 071de880 |
| `heft_scheduler`, `random`, `round_robin`, `post_mortem`, native default placement | — | **unchanged** | — |

**Effect on the observed result (v2).**

- In 281793 the energy_aware runs read the A0-exported DAG: 1804 nodes, **428 entry nodes** (424 `INIT` tasks plus 4 others).
- So `avg_dag_parallelism` = 428 > 4, and the static-trigger cap was active for **every** energy_aware decision.
- With the paper's runtime ready-count trigger, it would be active only while more than 4 tasks are ready. That is likely during most of the factorisation, but not at its tail; this was not measured.
- **Wording.** The all-2520 MHz observation was obtained with a working-tree variant whose static entry-count cap remained active throughout this DAG. Its correspondence to the published DEFT policy is unresolved. No causal attribution: there are no decision logs.
- **Turning it into an attribution** would need a CPU replay of the scheduler's decisions (profile, slack, transition cost) or a decision-logging run. Neither is planned now.

**Classification summary (v2).**

- `heft` and the native default: policy-identical to 071de880; only a no-op and logging differ.
- `energy_aware` (working tree): has the paper's κ = 2% cap with a **different trigger** (static entry count), plus a changed rank fallback.
- `energy_aware` (071de880): has **no** cap.
- `heft_oracle_global` / `heft_oracle_pertask`: the paper's HEFT-G / HEFT-PT controls, present only in the working tree.
- The energy profile `L40S_2048_profile.csv` is untracked in either case.

### Decision rule (v2, per the review)

**The primary comparator is the version the author confirms produced the published results.** Do not fall back to 071de880 merely because it is a clean commit. Do not run both versions formally before the identity is fixed.

1. **The author confirms the working tree:**
   - Run it as the primary *DEFT author-artifact comparison*.
   - Pin source, diff, profile and parameters.
   - State the static-entry-count vs runtime-ready-count discrepancy.
   - Do not modify it and still call it the original artifact.
2. **The author provides another published-experiment version:** use that one, and re-pin build identity and configuration.
3. **The original cannot be confirmed or obtained:** only then consider an adaptation following the paper's definition, clearly labelled with its source and changes. This is not started now.

**Questions for the author / artifact maintainer:**

- Which source, patches, L40S profile and configuration produced the published Cholesky results?
- Did they use the dynamic ready-task count or the static entry count?

The review states that this question is in the Codex handoff; it has not been sent.

**Configuration labelling for the analysis:**

- **"Best feasible DEFT"** ranges over DEFT's native configurations only: the `energy_aware` weight settings.
- HEFT, HEFT-G and HEFT-PT are **declared baselines**. If they are ranked together with DEFT, the result is "best feasible configuration in the declared baseline pool".
- HEFT-PT (`heft_oracle_pertask`) is not in the current `DEFT_CONFIGS`. Adding it is part of re-pinning after the identity decision. It must not be added only because it might do well.

## B. Time axis and energy boundary

### Time (holds, from the source; existing logs cannot confirm it independently)

Source sequence, `07-cholesky.cu` 816–854 and `stream_ctx::fence()` 270–287:

1. `cudaStreamSynchronize(ctx.fence())` (816). `fence()` inserts a context-wide fence that joins every outstanding task's events on all devices onto one stream, and the host waits for it. All `INIT` work on all four GPUs is therefore complete before step 2.
2. Host stamps `KERNEL_START` with `system_clock`, millisecond resolution, truncated (821).
3. `cudaEventRecord(start, ctx.fence())` (824). It is recorded on an idle stream whose prerequisites are already complete, so it fires within microseconds of the record call.
   - **Host-to-event offset:** the true start lies in `[START, START + 1 ms + record latency]`.
   - Bias: under +1 ms of window start, which is under 0.04% of a 3 s window.
4. `PDPOTRF(A)` submits all 816 factorisation tasks. Host-side scheduling time, including DEFT's online scheduling, is inside the event window.
5. `cudaEventRecord(stop, ctx.fence())` (828). The fence again joins the completion events of **every** task in the context on every device, so `stop` completes only after the last factorisation task on any of the four GPUs. Both events are on the same device-0 stream, so `cudaEventElapsedTime` is valid.
6. `KERNEL_END` is stamped right after the asynchronous record, before the GPUs finish. That is why `END` is 23.6–31.5 ms short of `ELAPSED` (281793).

**Conclusion.** `t1 = START + ELAPSED` marks the completion of all factorisation work on all four GPUs. The uncertainty is under +1 ms, from the stamp truncation and record latency.

**What the existing logs cannot show.** With `CHECK_RESULT=1`, as in 281793, the host submits `PDPOTRS`, the residual `PDGEMM` and `PDNRM2` right after `END`. These continue on the GPUs after `t1`: utilisation stays 23–100% in `[t1 + 100, t1 + 300] ms`, per `timeline_check/timeline_281793.csv`. So the traces show no completion edge.

These tasks are submitted ≥ 24 ms before `t1`. Any of them whose inputs are ready can overlap the window's last ~24–31 ms. They are thin N×1 solves, so the overlap is small, but it is not zero and not measured.

### Energy (edges bracketed, no extrapolation; resolution problem found)

**Coverage:**

- Every edge of every GPU-run (12 runs × 4 GPUs × 2 edges) is bracketed by monitor samples.
- The sample gap at `t0` is 14–54 ms; at `t1` it is 14–24 ms.
- Interpolation is linear between the bracketing samples. Nothing is truncated or extrapolated, and the tool exits if an edge is not bracketed.

**Counter resolution (new finding):**

- On these L40S the NVML total-energy counter **changes only every 100 ms** (median 100.0 ms, p95 106–109 ms, all 12 runs: `timeline_check/counter_resolution_281793.csv`).
- The monitor samples at ~15–20 ms, so most samples repeat a stale value.
- Interpolating between raw samples (the current method, A) treats each flat step as zero power and each jump as a burst.
- Interpolating between counter-update points (method B) changes the per-run window energy by **−0.85% to +0.87%**. That is the same size as the spread between DEFT configurations (1430–1443 J, about 0.9%).
- **v2:** this ±0.87% is a **method-sensitivity** figure. It is not a confidence interval and not a proven bound on the total error. Neither method recovers the energy distribution inside one 100 ms counter period, so no "differences above 0.87% are reliable" threshold may be derived from it.
- The `power_w` column integrates 0.4–6.3% lower and is not used.

**This applies to our executor too.**

- Our frozen executor reads the same counter once at each replay edge (`planned_cholesky.cu` 2117/2169). Each read is up to one 100 ms step stale.
- For a ~3 s replay at 2048, a simple model (uniform update phase at each edge) gives a zero-mean per-replay error with a spread of about ±1–1.5% per window. This is a model estimate, not a measurement. The 4096 campaigns, with ~21–26 s windows, are about 7× less affected.
- **Consequence:** at the 2048 scale, single-window energies on either side have a resolution of about ±1%. Any DEFT-vs-planner energy difference under ~2% would not be resolvable with 5 blocks.

**Formal measurement plan (v2, per the review; supersedes the v1 proposal, which batched our side only).**

- **Why v1 was withdrawn.** v1 batched 10 replays on our side only. That improves only our resolution, leaves DEFT's ~3 s windows as they are, and can amortise entry clock switches and process or graph reuse.

1. **Both systems use single-execution windows** with the **same external counter sampling**: `gpu_monitor.py` at 10 ms on all 4 GPUs, around every timed process of either system.
   - Same edge estimator: `tools/common_window_energy.py`, method B primary, A as sensitivity.
   - Same summary rule: per-item median over blocks, paired per block.
   - On the 281793 data the estimator reproduces `counter_resolution_281793.csv` (r1_B2: B 1445.8 J / A 1443.1 J; r3_B4: B 1391.1 J / A 1387.3 J).
2. **5 paired blocks** stay, with a predeclared number of repetitions per item within each block, fixed from the existing 3 h budget.
   - **Cost estimate.** 281793 measured about 2.5 min per DEFT process and 1.2 min per process of ours (process-level, including setup). With the current 8 DEFT and about 6 of our items, one repetition is about 25 min per block, or 2 h for 5 blocks.
   - **So r = 1 per block fits the 3 h budget.** r = 2 would need about 4 h of blocks and exceed it.
   - The configuration set is not enlarged to gain repetitions.
3. **Common batching only if both sides support an equivalent long window natively.** Ours does (`--energy-batch-repetitions`, with in-window restores). DEFT does not; each process is one cold factorisation. So no batching is used, and no DEFT batching system is built for this comparison.
4. **DEFT timed runs use `CHECK_RESULT=0`.** One `CHECK_RESULT=1` correctness run per DEFT configuration runs before the blocks, untimed. The source analysis above settles the time boundary. In the formal run, each DEFT window still checks that the completion stamp and ELAPSED are present and that both edges are bracketed by update points.
5. **Report everything:** single-run times, failures, raw counter traces, A−B sensitivity and the per-item spread. An energy ordering that is not resolved by the paired blocks is reported as unresolved.

**Remaining technical blocker on our side (found while preparing item 1).**

- The frozen executor `392942367a1d…` writes **no wall-clock edge stamps** for its windows. It measures time with `steady_clock` and energy with its own NVML reads at the edges, and `raw_runs.csv` has no epoch columns.
- The external monitor therefore cannot be applied to our windows with the same estimator.
- **Options:**
  - **(a, recommended)** Use the E4 graph-path `--phase-log` build (`../e4_instrumentation/`). Its `window` phase records `system_clock` epoch ns at both edges, around the unchanged legacy window, plus one NVML read per GPU per edge. This needs:
    - the build;
    - a matched overhead control (the same plan with and without `--phase-log`, legacy window compared);
    - a new identity pin.
  - **(b)** Keep the executor's own edge reads for our side and DEFT's external trace for DEFT. This is the same counter but not the same estimator. Report it as a declared asymmetry.
- **Decision needed** together with A. CPU preparation for (a) is ready apart from the build. Its GPU check is a small verification run and needs authorisation.

## Files

| file | content |
|---|---|
| `source_identity/scheduler.cuh.vs_071de880.diff`, `07-cholesky.cu.vs_071de880.diff` | full diffs of the two files that reach the binary |
| `source_identity/tree_vs_commit_stat.txt` | every tracked change and untracked file in the DEFT tree |
| `source_identity/{minerva,local}_tree_manifest.sha256` | sha256 of 2149 / 2187 source files |
| `timeline_check/timeline_evidence.py`, `timeline_281793.csv` | per-GPU stamps, edge gaps, counter step, utilisation and power around `t1` |
| `timeline_check/counter_resolution.py`, `counter_resolution_281793.csv` | energy by methods A, B and C, and the counter update spacing |
| `tools/common_window_energy.py` | v2 shared estimator for both systems (B primary, A sensitivity, no extrapolation) |
