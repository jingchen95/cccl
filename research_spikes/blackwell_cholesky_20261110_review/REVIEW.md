# Read-only review of 281793 and 281794

Date: 2026-11-10. No executable, analyser or existing shared record was changed. No GPU experiment was submitted.
The paper currently resides at `/Users/chjing/Documents/RegionPlanner_ICS27_revised`.

## Decisions

1. Continue DEFT source/log analysis without a new GPU run. A new debug run remains a separate decision.
2. Begin the Blackwell Cholesky protocol. The L40S operational gate is met; adverse outcomes do not reverse that decision.
3. Include L40S Cholesky as a main-text test of calibrated selection, including its two strict misses. Do not relegate the
   adverse roles solely to threats to validity or present the 15% success as dynamic-vs-static superiority.

## L40S Cholesky 281794

The local analyser reproduces five blocks x five plans, integrity zero. Reference: HEFT maximum clock,
21573.4 ms / 10626.8 J. The 5% role misses by 0.81% of its deadline in all five blocks; the 10% role misses by 1.15%
in all five; the 15% role is strict in all five and saves 6.5% relative to HEFT (15.8% relative to default).
Runtime/energy MAPE is 1.93%/3.18%. The frozen 18-plan pool is not fully timed.

The reference time error is +3.14%, versus +1.89% and +1.62% for the selected plans. The relative discrepancy exceeds
the 0.41% and 0.34% predicted margins and explains the feasibility flip mathematically. The physical source of those
different errors is not identified by these totals.

The 15% island, static and uniform predictions differ by less than 0.3%; only the island is timed. Request records exist,
but no continuous clock trace establishes the full requested trajectory. A dynamic-DVFS advantage is not established.

### Protocol deviation found in the review

The P2 protocol mentions `copy_source_check` before freezing, but the chain/freezer only import region dependencies.
Metadata export is present; the source comparator was not invoked before this freeze.
Post-hoc, read-only checking of block 1 finds MATCH for the two selected owner plans, owner maximum clock and default.
The HEFT reference has MISMATCH in 115 of 595 regions containing copies, although aggregate copy count (827) and bytes
(about 111 GB) agree. L40S uses one scalar transfer-cost curve, so this finding alone does not establish a timing-cost
change or explain lateness. Record the deviation; do not claim every predeclared source check passed or all sources match.
The measured outcomes remain evidence of this implementation/model's selection failure.

## DEFT 281793: what the existing evidence establishes

The KERNEL-window monitor samples in B1/B2/B3 report 2520 MHz. No per-task SELECTED/request/applied debug records were
captured, so those samples alone do not distinguish maximum-clock selection from an unapplied lower request.
The B4 global-clock path did run predominantly at 2100 MHz, so a blanket statement that the node cannot lower clocks is false.

Source 071de8805a supplies two relevant mechanisms:

- `avg_dag_parallelism` is set from the number of DAG entry nodes. When it exceeds the GPU count, task slack is capped at
  2% of the maximum-clock task time. The returned DOT has 428 entry nodes (424 INIT and four other roots), so the cap
  condition holds for four GPUs. The field is not work divided by critical-path length.
- The `SLACK_TOLERANCE` environment variable is read, but its only use in augmenting task slack is commented out. Changing
  that variable alone does not change this restriction in the reviewed implementation.
- Per-task scoring charges transition latency and idle energy. Under the 2% cap, only the highest four sampled clocks
  remain feasible for the profiled kinds; with previous clock 2520, the local energy and EDP scores favour staying at
  2520. This is a supported explanation, not a substitute for missing selected/request logs from this run.
- The tuner also coalesces queued requests. That path remains another possible contributor until requests are observed.

### Correction: the energy minimum is around 2100 MHz, not 210 MHz

The remote profile used by the job has the same SHA256 as the local paper-tree CSV:
`0c8d40dae89a2d71531d60846b85cf0a12aeb0bf0e42c17ade22eec0d4476e05`.
Computing energy as the profile's time x power gives minima at DGEMM 2100, DPOTRF 2085, DSYRK 2100 and DTRSM 2115 MHz.
This agrees with B4's global selection around 2100 MHz. The previous 210 MHz assertion should be corrected in shared records.
The analyser's Initial Freq output is an initial reading, not a selected frequency.

The DOT was read from Minerva without running work and retained at
`/private/tmp/deft_281793_readonly/cholesky_32768_2048.dot`, SHA256
`03162b7df63aaa31eb5b7a887be43c05973b13a2caa556af2ab01a3605a3bcd7`.
It contains 1344 profiled compute nodes across the whole program, including solve/check work beyond the 816-task
factorisation. `KERNEL_START/END` encloses `PDPOTRF(A)` only; the extra solve/check tasks are outside that timed window.
Do not confuse the full DOT or scheduler task count with the factorisation-window task count. The scheduler nevertheless
uses the full DOT for ranks/slack, so its extra initialisation and check nodes affect that planning input.
The two systems' window definitions already differ; present the current mode results within each system, not as a fair
head-to-head energy ranking.

## Paper placement and wording

- Add the L40S campaign to the application/returned-selection results, with all three roles and strict classifications.
- Add its protocol and 1.93/3.18% errors to setup and prediction-fidelity reporting.
- In the model/decision discussion distinguish mathematical relative-error attribution from physical root-cause diagnosis.
- In threats, the current sentence at `sections/5-evaluation.tex:371` bounds misses of the existing figure by 0.12%.
  That bound must be updated when this campaign enters the figure: new misses are 0.81% and 1.15%, systematically in 5/5
  blocks. They cannot be dismissed as isolated counter noise.
- Preserve the no-margin selection rule; do not replace the recorded selections with a safer counterfactual after timing.

Suggested result paragraph:

> On four L40S GPUs, the calibrated Cholesky chain completes five measurement blocks but its returned configurations meet
> only one of the three strict performance budgets. The 5% and 10% choices exceed their deadlines by 0.81% and 1.15%,
> respectively, in every block; the 15% choice meets its deadline and saves 6.5% energy relative to maximum-clock HEFT.
> Although runtime MAPE is only 1.93%, the reference is over-predicted by 3.14%, compared with 1.6--1.9% for the selected
> plans. This difference exceeds the two choices' predicted margins and reverses their feasibility classifications.
> The result limits reliable selection near the deadline; it does not identify the physical cause of the model error or
> establish an island-scheduling advantage over the unmeasured static alternatives.
