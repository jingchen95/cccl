# Phase-boundary GPU follow-up

The author explicitly reopened this experiment on 2026-11-12: a possible 3-7% energy improvement is worth investigating.
There is no expected-gain percentage or model-MAPE cutoff for research continuation. The old CPU `>=1%` boundary
marker remains historical provenance only. Correctness, actual resource feasibility and a declared budget still matter.

This directory is a new private implementation block. It does not modify Claude's historical CPU screen, shared GCN
drivers, running SM inputs, or the independent Blackwell v2 work. All current content is preparation; no formal GPU
result or real calibrated freeze exists here.

| Component | Purpose | Current evidence boundary |
|---|---|---|
| `PROTOCOL_DRAFT.md` | K8/16/32 follow-up, fair static controls, strict deadlines and paired inference | Prospective draft; not frozen |
| `executor/` | Two-buffer, consistent row-major propagation/dense chain; independent tiny reference | Source/CPU checks; compile/GPU gates tracked in its handoff |
| `model/` | Import historical choices, export matched plan CSVs and identify missing costs | Nominal old-curve preparation, deliberately cannot freeze |
| `analysis/` | Fixed-pair bootstrap and descriptive strict-feasible static-pool comparison | Statistics-only helper, not runtime identity validation |

The workload uses real sparse propagation and dense transforms, but its deep balanced mixes are controlled mechanism
probes, not a standard SGC application configuration. Three phase lengths cover the old predicted static and dynamic
sides. Every policy executes identical work, placement, order, slots and cuts. Short, zero and negative effects remain
in the report; there is no requirement to manufacture a dynamic winner.

The new driver fixes a layout mismatch inherited by the old screen: both SpMM and `X W` now operate on one row-major
`N x F` tensor. Its SGEMM call `(F,N,F)` differs from the old curve's `(N,F,F)` call. Therefore the previous 3-7% is a
reason to test, not a prediction for the new implementation. New matching operator profiles, init/pull costs and both
switch directions must be measured before re-score/select/freeze. Numerical values are bounded and nontrivial to
preserve deep-chain and batch identity; full tiny outputs and altered-work negative controls are required.

Prediction margins 0/.02 are selection policies, not different hardware deadlines. Primary empirical comparisons
include all timed strict-feasible static controls, even those rejected by the 2% margin. Fixed dynamic/static pairs
are chosen before timing for inference; the post-timing static-pool minimum is descriptive only. Five blocks are the
paired units. Formal identity, numerical and complete-block validation must precede use of the statistics helper.

The next real resource step must combine as many gated stages as practical within one allocation: tiny numerical
verification, implementation-matched component profiling, CPU re-scoring/selection/freeze and paired timing. The exact
timing pool, replication and walltime remain to be bound after implementation/reference diagnostics; the old nominal
replay budget is not a promise for the changed GEMM. This preparation does not submit a GPU job.
