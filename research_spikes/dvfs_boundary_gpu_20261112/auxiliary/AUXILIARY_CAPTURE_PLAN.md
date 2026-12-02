# Bounded auxiliary capture plan for one allocated node (proposal)

Status: **proposal for the coordinator.** It does not change the protocol, the selection rules, the search range,
K ∈ {8, 16, 32}, dense = 2K, slack 5 / 10 % or mu 0 / 0.02. Nothing here selects a frequency by expected gain. All
counts are compositions; no walltime is promised.

## 1. What the current driver already gives

Source: driver 52d89838 / binary 5bd6eaae. Each calibration-stage process (trace on, clocks on, sampling on), read by
`read_auxiliary.py`, gives the following.

| Observation | Granularity per process | Is | Is not |
|---|---|---|---|
| `shared_pull` span | Per GPU × replay, at that GPU's first plan clock | A GPU-event copy span under trace. GPU1–3 copy 277,086,212 B each at the campaign shape; GPU0 performs no copy. | Energy; a makespan term; free of contention with GPU0's concurrent work. |
| NVML request/return | Per transition. A two-phase plan with 16 batches per GPU gives 16 up and 15 down transitions per GPU per replay. | The host duration of the synchronous lock call inside the drain host task. | Energy; the drain wait before the call. |
| First matching clock query | Per transition, same GPU | An upper bound on the time until the target is observed. Its resolution is about the sampler period plus four NVML query times. | Instant application; residency until the next request. |
| Drain brackets | Per transition, traced runs only | Predecessor end → request start, and return → successor start, as host brackets through the GPU's own origin. | Dispatch. |
| Trace occupancy | Per GPU × replay | Span sum, union and gaps in one GPU's event domain. | Incremental dispatch (`GAPS_NOT_DISPATCH`). |
| Whole-replay energy | Per GPU × replay | A whole-card counter delta. | Apportionable to any component. |

**Pull clock.** Pulls occur at the initial clock. One process therefore gives pull observations at no more than one
clock per GPU, and different GPUs may hold different initial clocks in a per-GPU static plan.

**Pairs.** A dynamic plan gives one (fs, fg) pair per GPU.

## 2. What still needs a dedicated observation or an explicit model assumption

| Component (`runner/freeze` field) | Why the current files are insufficient | Options for the coordinator (none implemented here) |
|---|---|---|
| Idle power per GPU × clock | The driver has no idle window. | (a) A dedicated idle probe: lock all four GPUs at f, sleep for a declared window outside any application, read the four NVML counters. One process covers 63 + 1 points × W windows for all GPUs at once. (b) `compatible_bound_archive` with its stated compatibility assumption. |
| Control (switch) energy, all-in | No per-request counter; whole-replay differences between policies are the experimental outcome itself. | (a) Declared assumption: idle power at the source clock (or the target clock) × request duration. State which. (b) A dedicated micro-probe on otherwise idle GPUs: N alternating lock requests per counter window, minus measured idle power × window. This is still a modelled subtraction and must be labelled so. |
| Incremental dispatch (time and energy) | Replay time minus kernel spans mixes submission, token waits, drain callbacks, NVML calls and concurrency. | (a) From static traced runs: per-task inter-span gaps on one GPU (no switches occur in static plans). These are observations under trace. (b) Untraced static replay time minus the profiler per-op host time of the same operator counts at that clock: a model residual, not a measurement. Using (a) and (b) together is a consistency check. Dispatch energy needs a declared power assumption. |
| Pull energy | No component counter. | A declared assumption, for example idle power at the pull clock × pull span, or a probe. |
| Pull at every grid clock | Pull is observed only at initial clocks. Covering 63 points × 4 GPUs needs 63 processes, because each process gives one clock per GPU. | (a) Hypothesis H-pull below, tested at a small declared set and then applied as a scoped assumption. (b) The full 63-process coverage. Choose before looking at gains. |

The old 9.1 ms / 544 mJ whole-driver costs and `energy_scale` are not candidates for any of these entries.

## 3. Reuse across K: hypotheses and how to test them

These invariances are hypotheses about the code path. They are not established facts.

| Hypothesis | Code-path argument | Bounded test that reuses runs needed anyway |
|---|---|---|
| H-pull-K: the pull span is independent of K | The pull prologue is identical and its bytes depend on N, d and F only. | Compare per-GPU pull medians across the three per-K traced 1410 reference diagnostics. |
| H-pull-f: the pull span is independent of the pulling GPU's graphics clock | Peer copy engines and NVLink, not SMs. Not certain: the source GPU0 is simultaneously computing. | Per-GPU static traced runs at a declared small set, for example the lowest supported point, a middle point and 1410, on every GPU. Codex must declare the acceptance criterion before the data. |
| H-req-K: the request/return duration is independent of K and of the pair | The same host task and the same NVML call. | One dynamic traced calibration per K for the same declared pair, or one K plus a declared transfer assumption. |
| H-lag: the first-match lag transfers to other pairs in the same direction | `runner/freeze` already declares this as an assumption. | At least two declared pairs per direction (for example a small and a large step) at one K. |
| H-dispatch-K: the per-task gap is independent of K | The same per-task submission path. | Per-K static traced reference diagnostics. |

**Scope of any transfer:** same driver identity, A100 × 4, N = 2^21, d = 16, F = 256, 64 batches, 2 slots per GPU,
drain mode, the same sampler period. Transfer to another shape, GPU count or driver build is not covered.

**Small K and NOT_OBSERVED.** A short spmm phase (small K) can end before a matching query. More `NOT_OBSERVED` trials
at small K are then expected. They must be reported, not filled.

**No full repetition per K.** Running the complete 63-point calibration three times only to fill JSON fields is not
required. Per-K evidence comes from reference diagnostics that exist anyway. Missing per-frequency coverage remains
`MISSING_EVIDENCE` unless a declared assumption covers it.

## 4. Composition within one allocation

All counts below are processes or replays; per-replay times are unknown until the reference diagnostics run.

| Block | Processes | Replays per process | Purpose |
|---|---|---|---|
| Tiny verification and gates (existing) | As the runner requires | — | Correctness gate; the reader needs a tiny gate per run. |
| Per-K traced 1410 reference diagnostic | 3 | warmup + R | Pull at 1410, occupancy, H-pull-K, H-dispatch-K. |
| Per-K traced unlocked diagnostic | 3, or 1 if H-pull-K is accepted | warmup + R | Pull and occupancy for the unlocked control. |
| Dynamic traced switch calibration | 1–3 per declared pair | warmup + R | Request/return and lag, up and down; H-req-K and H-lag. |
| Per-GPU static traced pull set | Size of the declared H-pull-f set | warmup + R | H-pull-f. |
| Idle probe (new tool, if chosen) | 1 | 64 points × W windows | Idle power. |

**Per-process cost:**

- process start: 4 contexts and 8 GiB of activations plus the CSR and weights per GPU, generators, workspace query,
  NVML;
- per replay: the 100 ms initial clock wait, plus the replay itself;
- the tiny gate per run;
- post-run file I/O.

Trace and a tighter sampler change the instrumentation. Calibration processes may use them. Timing processes keep the
frozen instrumentation, which must match across compared policies.

## 5. Unchanged rules

- Every auxiliary quantity that lacks an independent source stays `MISSING_EVIDENCE`, which blocks
  `CALIBRATED_COMPONENTS`.
- No observation is dropped or reordered by gain.
- Diagnostics from calibration processes are never presented as formal candidate timing.
