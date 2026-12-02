# Propagation/dense phase boundary: prospective GPU preparation

Status: **PRIVATE DRIVER COMPILED / RUNNER CPU PREPARATION / NOT FROZEN / NO GPU EVIDENCE**.
Owner: Codex. Created 2026-11-12 after the author's explicit instruction to pursue this experiment.
Historical inputs remain unchanged in `../dvfs_boundary_20261112/`.

## Question and decision

Can the planner predict when changing clocks between two real operator phases saves allocated-GPU energy relative to
strong static controls under the same application deadline? The experiment must retain both sides of the predicted
boundary: the answer may be dynamic, static, a tie, or unresolved at the available measurement precision.

There is **no minimum predicted saving required to continue this investigation**. In particular, neither the old 1%
boundary marker nor the model's historical energy MAPE is a stop rule or a measurement detection threshold. The author
explicitly considers a possible 3-7% improvement worth investigating. Smaller effects remain reportable as well.
Correctness, implementation feasibility and explicit resource budgets remain necessary constraints; benefit magnitude
alone does not decide which observations are retained.

The old `gain >= 1%` rule labels one sampled CPU boundary; preserve it as history. It is not a universal crossover,
an assertion that smaller gains have no value, or a veto on a hardware test. Do not rewrite old scans or retroactively
declare their pre-existing criteria satisfied.

## Work and mathematical identity

- Controlled propagation/dense mechanism workload, inspired by decoupled GNN dataflow; do not call the deep balanced
  mixes a standard SGC or APPNP application configuration.
- Four A100 GPUs, 64 independent batches, two activation slots per GPU. Batch `b` stays on GPU `b % 4`; its slot is
  `2*(b % 4) + (b // 4) % 2`. The next batch on a slot waits until the previous batch has consumed that slot's data.
- Each batch performs `K` sparse propagations `X <- A X`, followed by `L=2K` dense transforms `X <- X W`.
  Use `L` for the dense depth here to avoid confusing it with the prediction safety margin.
- Three prospectively fixed phase mixes: `(K,L)=(8,16),(16,32),(32,64)`. They come from the completed CPU screen,
  so this is an informed follow-up, not an unseen-workload prediction. Do not add phase lengths after seeing timing.
- A100 campaign shape: `N=2^21`, 16 nonzeros per row, feature width 256. All implementations execute the same real
  SpMM/SGEMM work, with no sleeps, dummy repetitions, skipped operators or overwritten live values.
- Exactly two row-major `N x F` activation buffers per slot, ping-pong after every operator. Read-only CSR and dense
  weights use deterministic bounded nontrivial values. Batch-dependent inputs must remain numerically distinguishable
  through the deepest chain; a zero-output or constant-output verification shortcut is unacceptable.
- Explicit per-GPU lane ordering matches the serial lane in the CPU model. Independent slots do not silently execute
  concurrently in one strategy but serially in another. The same order, placement, slots and region membership apply
  to all clock policies. Independent GPUs can progress concurrently.
- A region is one operator phase of one batch. Consecutive regions requesting the same clock cause no switch.
  Both phases and each intermediate operator still carry their real data dependencies.

### New implementation identity must be profiled

The historical screen's SpMM is row-major, but its SGEMM call interprets the same flat buffer as column-major with
`(m,n,k)=(N,F,F)`. That is an executable operator chain, not `X <- A X; X <- X W` on one consistent `N x F` tensor.
The new driver uses row-major activations throughout, issuing row-major `X W` through cuBLAS operand reversal with
`(m,n,k)=(F,N,F)`, `W` then `X`, and leading dimensions `F`.

This declared implementation change makes the historical 3-7% predictions **motivation only**, not valid frozen
predictions for the new driver. Re-profile/calibrate both actual operator calls, initialisation and shared-data
acquisition before re-scoring or selecting a hardware configuration. Bind tensor layout, numerical initialisers,
cuBLAS math mode, cuSPARSE algorithm, shapes, resource configuration, source and binary identities. A single fmax
correction factor is insufficient to certify all candidate frequencies. Missing per-frequency coverage must stop
real freezing rather than silently substituting the legacy curve.

## Policies, references and fair controls

The primary reference remains the same DAG at requested 1410 MHz on all four GPUs. Unlocked default execution is a
separate mandatory control. Each phase mix has its own reference; no reference or deadline is borrowed across mixes.
The candidate families are:

1. Uniform clocks on the declared 15 MHz grid, subject to actual device support and implementation-matched profiles.
2. Per-GPU static clocks with the same placement/order/cut/slots. Historical coordinate descent is a search heuristic.
   The new component model has a bounded exact solver: enumerate possible global completion times from the finite
   per-GPU static options, then minimize each GPU's active energy plus idle tail independently. This covers every
   static vector on this calibrated grid under this serial component model; it is not an unrestricted or hardware
   optimum. Tiny asymmetric fixtures are checked against full Cartesian enumeration.
3. Two-phase clock policies, including their static fallback. The historical common-pair search can initialise new
   candidates, but corrected costs must be used for both final selection and frozen predictions.
4. Each dynamic candidate's fixed-cut, time-weighted mean-clock control, snapped by one declared deterministic rule.
5. Locked fmax and unlocked references.

No family may change task order or cut merely to improve its own timing. If such alternatives are later permitted,
every family must receive the same options in a separately declared amendment. Export fingerprints must establish
that all matched controls differ only in clocks. Deduplicate physical plans while preserving every logical role.
An unsupported frequency is reported and rejected before selection; do not silently round a request during timing.

Use strict budgets `s in {5%,10%}`. Primary selection uses safety margin `mu=0`; `mu=0.02` is a secondary robust-selection
policy. Both use the same hardware deadline `D=(1+s)*median(T_ref)`. Margin failure is not deadline failure.

For primary empirical dynamic-versus-static comparison, the comparator is the least-energy **timed static control
meeting the same strict hardware deadline**, across both margin policies. A cheaper `mu=0` static plan cannot be
excluded merely because the dynamic plan was selected with `mu=0.02`. Also retain and report the results of each
prospective selection policy on its own. Static controls that are late remain in the report; a late mean-clock
control neither vetoes a feasible dynamic plan nor proves superiority over other static plans.

Claims are limited to the declared calibrated search and measured controls. Do not call coordinate descent a strong
global oracle or a measured pool minimum an optimum over unmeasured hardware frequencies. Before freezing the
timing set, include the calibrated uniform frontier and adjacent supported frequencies around each selected static
point to guard against the coarse-grid artefact observed in earlier screens. The exact resulting set and budget
must be recorded before any formal timing, not chosen after inspecting dynamic gains.

## Control and measurements

- Drain mode only in this experiment. GPU-wide clock changes wait for preceding work on that GPU; subsequent work
  waits for the synchronous NVML request. Count and time every switch. No zero-cost daemon assumption.
  Calibrate both low-to-high and high-to-low requests on this actual path, including request/return timestamps and
  in-load effective-clock observations or an explicitly retained lag/ramp approximation. A successful NVML return
  does not imply an instantaneous new working point. Any intentional in-window settling wait must be prospectively
  declared and costed, never hidden or added to dynamic policies alone.
- Initial frequency establishment and its settling wait occur outside each declared counter window for every policy;
  per-replay last-to-first establishment is not silently free end-to-end work. Record it in the lifecycle ledger.
- Shared-data pulls, input initialisation, all compute, in-window drain/switch work, submission/finalisation and global
  completion belong to each measured execution. Validation, profile collection and context/resource preparation are
  separately accounted for. The same boundary applies to static and dynamic policies.
- NVML uses each allocated GPU's PCI/UUID identity. Collect in-load frequency observations with declared instrumentation;
  an end-of-window clock alone does not establish the actual work point. Report sample counts and matching fractions,
  not a hard-coded claim that clocks held throughout. Instrumentation must match across compared policies.
- Component profiles and reference-only setup diagnostics may precede selection. They cannot be reused as formal
  candidate timing. Do not inspect candidate makespan/energy to select a plan and then present that same observation
  as an independent prediction test.
- The provisional component scorer treats first-observed-target post-return lag as an added idle interval. The driver
  inserts no such wait: this is a conservative completion-time approximation, not measured blocking behavior or an
  energy upper bound. Representative up/down costs transfer to same-direction candidate transitions as an explicit
  assumption. Calibrate the new driver, retain raw samples, and test this approximation before freezing. It cannot
  be used as a benefit-magnitude veto, nor silently replace a missing clock-response observation.
- After validation and complete component costs: re-score -> select -> bind plan/implementation/cost identities ->
  freeze predictions, roles and exact randomised block orders -> formal timing. A changed implementation or cost
  table invalidates the new freeze; preserve old versions.
- Five complete randomised interleaved blocks are the independent paired units. Each plan has the same predeclared
  warm-up and measured-window schedule; any inner repeats average within a window and are not extra independent
  samples. Exact repetition counts and job walltime are set from component/reference diagnostics before freezing.
- Prefer one allocation with gated verification, profiling/calibration, on-node CPU selection/freeze and timing, so
  these stages do not each require a new queue wait. Never skip numerical checks, prospective freezing or paired
  controls to achieve that consolidation. No GPU job is submitted by this draft.

## Correctness and acceptance

Tiny configurations compare **every output** against an independent consistent-layout CPU reference, across all
K/L mixes, slots, GPU counts and both static/dynamic schedules. Verify finite values, nonzero scale, batch identity,
and deterministic replay samples. Use a predeclared scale-aware floating-point comparison; a large fixed absolute
floor that accepts all-zero deep-chain output is not valid. Include a deliberately corrupted/skipped operator or
wrong-batch negative control. Full-size reproducibility is labelled separately from independent numerical accuracy.

Formal analysis first validates source/binary/cost/plan identity, all exit codes, exact raw replay coverage and complete
blocks. Then it reports strict deadline status, signed energy differences, prediction errors and matched-control
effects. Late plans receive no feasible-energy win. A tolerance sensitivity, if retained, appears separately.

Report signed dynamic-vs-static energy differences for every fixed phase mix, including zero and negative effects.
Primary inferential comparisons are dynamic/static pairs fixed before timing (including the strongest static choice
from calibrated selection at `mu=0`). For each fixed pair, use the ratio of median energies and enumerate all `5^5`
paired size-five block bootstrap resamples; the 2.5th/97.5th percentiles give a nominal 95% interval, whose coarse
five-block precision is disclosed. Static and dynamic feasibility use the original ratio-of-medians time criterion.
The lowest-energy strictly feasible measured static comparator is a separate descriptive pool comparison, and has
no interval that treats its retrospectively selected identity as fixed. Do not filter late blocks out of a bootstrap
or treat inner replays as independent. A complete multi-pair/multiplicity plan must accompany the actual frozen
role manifest; exploratory additional pairs remain labelled exploratory. The principal phase-mix contrasts use the
calibrated `mu=0` dynamic/static selections at 5% slack for K=8/16/32; 10% slack and `mu=.02` selections are secondary
sensitivity analyses. Intervals are pointwise and unadjusted; they do not provide a simultaneous confidence claim
for a universal boundary. An interval spanning zero is inconclusive at that precision, not proof of no benefit and not a
reason to delete the observation. Do not add repetitions selectively after seeing a favourable or unfavourable gain;
any follow-up gets a new declared protocol and retains this campaign.

## Current delivery split and remaining gates

- Codex root: scientific protocol, private driver/node builds, strict runner/evidence/cost-draft integration and
  eventual deployment decision. Internal modules have separate subdirectories; no shared-driver edits.
- Claude delivered `profiler/` and stopped writes. Root accepted its operator math and built an isolated preflight
  repair under `profiler_integration_20261113/runtime_v2/`; the original remains preserved. The next independent
  `auxiliary/` evidence-reader task is prepared, with start not yet confirmed. H100 monitoring continues separately.
- The driver and query helper compile on Lille. Current driver source52d89838/binary5bd6eaae includes explicit
  per-task GPU selection; operator math/generators are unchanged. All1088 actual driver dependencies are hash-bound.

Not complete: actual A100 capacity/workspace/clock checks, tiny GPU correctness, replacement operator profiles and
driver-side auxiliary calibration, real calibrated selection/freeze, final all-K runner/analyser integration, resource
budget and formal timing. Selection-draft and synthetic CPU success must not be promoted to those outcomes.
SM2248556 and its immutable inputs are unchanged. No boundary GPU job has been submitted.

The accepted profiler integration provides strict process collection and raw-to-operator-cost adaptation, with CPU
tests only. The complete63-point grid includes a separately measured unlocked point. Canonical costs use raw host
window/operations together with whole-card energy; event time remains diagnostic. Warmup/pilot energy may be zero,
but measured energy must remain positive. Missing actual auxiliary costs block complete model acceptance and freezing.
