# Blackwell Cholesky: protocol prepared before new GPU data

Date: 2026-11-10. Status: CPU protocol preparation only; no new executable, frozen prediction, or submitted job.
The previously declared operational prerequisite is met: L40S chain 281794 completed five blocks with integrity zero.
Its two missed deadlines remain results; successful energy outcomes were never a prerequisite for this campaign.

## Question and scope

Can the calibrated planner select an executable, energy-saving Cholesky configuration under a fixed reference-relative
deadline on a two-GPU Blackwell node using host-staged transfers? Outcomes include no saving and missed deadlines.
This is a new platform validation, not a claim that every knob helps, dynamic DVFS wins, or the unrestricted optimum is found.

## Fixed problem

| Item | Declaration |
|---|---|
| Node family | Nancy granite, RTX PRO 6000 Blackwell Server Edition |
| Input | `cost_calibration/inputs/dft_16x16_tile4096`: 16 x 16 tiles, tile width 4096, FP64, 816 factorisation tasks |
| Candidate GPU counts | `{1, 2}` only |
| Reference | HEFT, two GPUs, requested maximum clock 2430 MHz; retain this identity throughout the campaign |
| Budgets | 5%, 10%, 15% relative to that reference, common to every family and GPU count |
| Primary rule | Lowest calibrated predicted energy among materialised, predicted-feasible candidates; margin M=0 |
| Empty feasible set | Return the declared reference and report no predicted saving |
| Transport | `staged`, summary `STAGED_D2H_H2D`; never substitute L40S `direct_src` |
| Capture / publication / controller | Inline / none (completion waits) / drain |
| Replay accounting | Device-resident input; restoration outside the timed window; one replay per window |
| Power settings | Retain node power limit; record its actual value; no SM-partition family |

The reference is a declared two-GPU performance baseline, not an assertion that it is the fastest hardware configuration.
Include one-GPU maximum-clock execution as a GPU-count control even if its predicted energy is lower but it misses the
two-GPU reference's deadlines. Do not silently change the reference to admit that configuration.

## Existing costs and candidate construction

- Use the existing granite 4096 profiles from `profiles_granite_tile4096_full_6981528`; no 8192 expansion in this campaign.
- Profiled clocks are `{180, 427, 682, 930, 1177, 1432, 1680, 1927, 2182, 2430}` MHz.
  Use the same declared measured grid for uniform, per-GPU static, and island searches. Snap a mean-clock control to the
  closest point on that grid, breaking a tie toward the higher clock; record the actual exported clock vector.
- Use measured granite staged transfers (6981700), approximately 28.95 GB/s, 0.052 ms and 7.32 J/GB.
- Generate fresh default, HEFT and owner-balanced plans in a new private directory, with explicit `k in {1,2}`.
  Do not reuse GCN CSVs or an old, unrecorded Cholesky prediction table.
- Reuse the existing legal builders and supported uniform / per-GPU static / island / mean-clock families. Record the
  cut, priority order, grid, dwell rule, search cost and generated plan hashes before materialisation.
- Capacity admission uses the node's actual memory totals in bytes, not its marketed GB class; retain the declared
  estimator and 2 GiB reserve. Record estimated memory and exclusions for each plan before numerical replay.

## Execution identities and migration work still required

Create a private source/binary/script snapshot, compile for `sm_120`, and bind full binary and input hashes.
The old Nancy QR verification establishes that staged transport can work; it does not verify this Cholesky binary.
Keep existing campaign sources and frozen artefacts unchanged.

The migration must change the transport identity end to end. Current shared `freeze_qr.py` and `analyze_qr.py` still
hard-code direct-source transport. A private version must require `staged` in the environment and
`STAGED_D2H_H2D` in summaries, then bind that choice in the freeze. Merely changing the runner is insufficient.
Retain the fixed Cholesky handling of `qr_buffers=n/a` and per-family timing ownership/deduplication from 281794.
Check platform, GPU count, tile shape, binary, capture, input residency, restoration, controller and publication fields.

## One complete gated job

1. Record device identities, topology, actual memory and power settings. Verify the fixed reference; stop on an OOM,
   numerical failure or mismatched execution configuration.
2. Verify a singleton HEFT calibration plan, then run one warm-up and two measurement replays with verification kernels
   disabled. Apply each kind's measured/profile ratio to time and energy at all clocks as a declared approximation.
3. Verify and materialise the admitted candidate portfolio. Save each plan's own `region_edges.csv` and
   `peer_copies.csv`. Compare the actual copy count, endpoints and bytes with the model before freezing.
   A mismatch stops freezing pending an explicit explanation/correction; never claim that metadata export alone is a check.
4. Re-score using calibrated costs and each plan's own dependencies. Re-select from that common pool for all budgets.
   Record predicted reference time, selected time, energy, feasibility, margin, runner-up and all file identities.
5. Freeze both returned roles and the timing set before reading formal timings. Run five complete interleaved blocks,
   one warm-up plus one measured replay per physical configuration per block, batch one. Each plan is measured once
   per block, from its frozen family ownership; aliases share one physical measurement.
6. Check all identities and all five blocks before analysing any result. Primary feasibility uses
   `T(plan) <= (1+s) * median measured T(reference)` in the same job. Report the separate 1% tolerance and per-block
   pairing; do not give feasible-energy regret to a late returned plan.

Choose production-queue resources and walltime from the final frozen workload estimate; do not submit from this
protocol document alone. Build, capacity figures, plan manifest and staged-aware tools are still preparation tasks.

## Required controls in the timing set

Even if a control is not selected, retain its measurement identity before formal timing:

- fixed HEFT two-GPU reference;
- admitted default two-GPU and owner-balanced two-GPU maximum-clock plans;
- one-GPU maximum-clock plan;
- model-selected uniform and per-GPU static controls for each budget on the selected placement/cut;
- if an island is returned, its fixed-cut mean-clock static control as well.

Deduplicate identical physical plans with their roles preserved. This prevents the 281794 limitation in which island,
static and uniform predictions were nearly tied but only the island was timed. A finite control set still does not
constitute a complete frequency frontier or unrestricted oracle; label the comparator space precisely.

## Predeclared readings

- Keep M=0 for the primary rule. Record margins; do not introduce a margin after seeing which roles miss.
- Compare reference and selected-plan errors separately: their relative error, not just average MAPE, determines the
  deadline classification. This explains a decision flip without identifying the physical source of model error.
- Report every returned role, including no-saving and late roles. Do not substitute another measured plan after timing.
- A dynamic advantage requires a measured matched static comparison. Request logs alone do not verify the complete
  frequency trajectory; state that limitation unless an explicit trace already belongs to the protocol.
- Outcome size and missed deadlines never invalidate a complete measurement batch or trigger a replacement run.
  Predeclared technical/integrity failures are diagnostic records; any successor batch preserves identities or explicitly
  starts a revised protocol before its data is read.
- The DEFT 2048 smoke campaign has a different workload and window. It is not a head-to-head baseline for this 4096 campaign.

## Source anchors

- Successful chain and adverse selections: `cholesky_l40s_chain_20261102/results/chain_281794/`.
- Platform costs: `region_scheduler_sim/platforms.py::blackwell` and granite 6981528 / 6981700 profiles.
- Common selection/reporting rule: `PROTOCOL_NEXT_ROUND_20261101.md` and its dated amendments.
- Exact source hashes and review limitations: `REVIEW.md` and `sources.json` in this directory.
